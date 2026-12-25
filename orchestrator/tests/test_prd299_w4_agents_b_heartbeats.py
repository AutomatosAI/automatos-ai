"""PRD-299 wave 4 (agents): a server key reads the heartbeats and asks a person to run one now.

Through POST /api/v1/mcp with real keys, the real handlers and the real database; the heartbeat service is a
stand-in that records each run it is asked for (no model is called):

- agents:read: platform_get_agent_heartbeat_history lists an agent's runs, a failed check's stored words read as
  one fixed sentence and the tokens and cost only with analytics:read; platform_list_agent_heartbeats lists every
  agent of the workspace that has a heartbeat, a last run's tokens only with analytics:read; another workspace's
  agent and runs are never read; off a key's turn both answer whole;
- agents:write: platform_run_agent_heartbeat waits for a person: one approval whose card names the agent and
  says how often its heartbeat runs and whether it acts, and nothing is run. The key's rule refuses, before
  anybody is asked, an agent with no heartbeat, Auto, another workspace's agent and an id out of shape;
- the granted run, entered on a key's turn, holds the rule again, runs the tick as the workspace's own (no key
  mark), and answers what it found with a failed check's words as the fixed sentence and no tokens without
  analytics:read;
- a run that was skipped or failed answers that it did not succeed, and why, to a key only in words it may read;
- every caller's run is refused while that agent's tick is running, once the workspace has used its Run now
  allowance, and when that allowance cannot be checked; off a key's turn the answer is whole;
- a key reads a check's detail only where the agent wrote it, and a failed run's words (any check, its reason,
  what its actions carried) as the fixed sentence; the listing of heartbeats counts every one and says when
  it was cut; a run whose stored findings are not JSON reads as stored;
- a key without the scope is refused each, in the gate's words.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_agents import NOT_FOUND_REFUSAL, PROTECTED_REFUSAL
from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.agent_read_args import AGENT_ID_REQUIRED, NOT_AN_ID, NOT_FOUND
from modules.tools.discovery.handlers_heartbeats import ALREADY_RUNNING, NO_REASON
from modules.tools.discovery.heartbeat_key_view import COST_FIELDS, RUN_FIELDS
from modules.tools.discovery.heartbeat_key_writes import NO_HEARTBEAT
from modules.tools.discovery.report_key_text import FAILED_TEXT
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_agents import add_agent, count
from tests.helpers_prd299_w3_catalogue_writes import grant_reasons, grants, quiet

HISTORY = "platform_get_agent_heartbeat_history"
LIST = "platform_list_agent_heartbeats"
RUN = "platform_run_agent_heartbeat"
READ = ("mcp:connect", "agents:read")
READ_COSTS = READ + ("analytics:read",)
WRITE = ("mcp:connect", "agents:write")
OTHER = ("mcp:connect", "analytics:read")
TABLES = ("tool_execution_logs", "approval_grants", "heartbeat_results", "agents", "sdk_api_keys")
STORED_ERROR = "the host at 10.0.0.9 refused the call"
HEARTBEAT = {"enabled": True, "interval_minutes": 30, "prompt": "Check the proofing room.", "auto_act": True}
A_KEY = "sdk:00000000-0000-4000-8000-000000000404"
RUNS = "SELECT count(*) FROM heartbeat_results WHERE workspace_id = CAST(:w AS uuid)"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _run_row(s, ws, agent, status, checks, at, tokens=0):
    s.execute(text(
        "INSERT INTO heartbeat_results (source_type, source_id, workspace_id, status, findings, actions_taken, "
        "tokens_used, cost, created_at) VALUES ('agent', :sid, CAST(:w AS uuid), :st, CAST(:f AS jsonb), "
        "CAST('[]' AS jsonb), :t, :c, :at)"),
        {"sid": str(agent), "w": ws, "st": status, "f": json.dumps(checks), "t": tokens, "c": tokens / 1000,
         "at": at})


def _seed(new_session, ws, other):
    s = new_session()
    ids = {"baker": add_agent(s, ws, "Baker", configuration={"heartbeat": dict(HEARTBEAT)}),
           "writer": add_agent(s, ws, "Writer"),
           "auto": add_agent(s, ws, "Auto", system=True, agent_type="system",
                             configuration={"heartbeat": dict(HEARTBEAT)}),
           "elsewhere": add_agent(s, other, "Elsewhere", configuration={"heartbeat": dict(HEARTBEAT)})}
    now = datetime.utcnow()
    _run_row(s, ws, ids["baker"], "success", [{"check": "llm_analysis", "detail": "The proofing room is warm."}],
             now - timedelta(hours=2), tokens=50)
    _run_row(s, ws, ids["baker"], "error", [{"check": "exec_error", "detail": STORED_ERROR},
                                            {"check": "error", "detail": STORED_ERROR}], now - timedelta(hours=1))
    _run_row(s, other, ids["elsewhere"], "success", [{"check": "llm_analysis", "detail": "Elsewhere is fine."}], now)
    s.commit()
    s.close()
    return ids


class _Service:
    """The heartbeat service as the handler reads it: the ticks running now, and a run that records the turn it
    was asked on."""

    _scheduler = None

    def __init__(self):
        self._running_ticks = {}
        self.ran = []
        self.answers = {"status": "error", "findings": [{"check": "exec_error", "detail": STORED_ERROR}],
                        "actions_taken": [{"action": "notify"}], "tokens_used": 77}

    async def run_agent_heartbeat(self, agent_id):
        from core.security.surface import server_key_turn

        self.ran.append((agent_id, server_key_turn()))
        return {**self.answers, "_run_started_at": datetime.utcnow()}


class _Allowance:
    """The Run now store: allowed or not, or unreachable (``down``), when the caller's own answer is given as the
    real store gives it, else the run is let through."""

    def __init__(self, allowed=True):
        self.allowed = allowed
        self.down = False

    def check(self, key, limit, window, label=None, when_unavailable=None):
        if self.down:
            return when_unavailable() if when_unavailable is not None else (True, limit, limit - 1, window)
        return self.allowed, limit, 0, 120


@pytest.fixture
def bakery(new_session, monkeypatch):
    import modules.tools.discovery.handlers_heartbeats as handlers
    import services.heartbeat_service as heartbeat_service

    quiet(monkeypatch)
    service, allowance = _Service(), _Allowance()
    monkeypatch.setattr(heartbeat_service, "get_heartbeat_service", lambda: service)
    monkeypatch.setattr(handlers, "run_now_store", lambda: allowance)
    ws, other = make_workspace(new_session, "prd299-w4-heartbeats"), make_workspace(new_session, "prd299-w4-hb-other")
    ids = _seed(new_session, ws, other)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (READ, READ_COSTS, WRITE, OTHER)}
    yield NS(ws=ws, other=other, ids=ids, keys=keys, service=service, allowance=allowance,
             client=route_client(monkeypatch), new_session=new_session)
    for each in (ws, other):
        drop_workspace(new_session, each, TABLES)


def _reply(bakery, scopes, action, params=None):
    return call_tool(bakery.client, bakery.keys[scopes], "run_action", {"action": action, "params": params or {}})


def _done(bakery, scopes, action, params=None):
    reply = _reply(bakery, scopes, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(bakery, scopes, action, params=None):
    reply = _reply(bakery, scopes, action, params)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _handler(bakery, handler, params, scopes=None):
    """``handler`` on a session of its own: on a key's turn (as the granted run enters it) when ``scopes``."""
    from core.security.surface import SERVER_KEY, turn_surface

    s = bakery.new_session()
    try:
        if scopes is None:
            return asyncio.run(handler(s, UUID(bakery.ws), params))
        with turn_surface(SERVER_KEY, scopes, key=A_KEY):
            return asyncio.run(handler(s, UUID(bakery.ws), params))
    finally:
        s.close()


# ── platform_get_agent_heartbeat_history ──────────────────────────────────────


def test_a_key_reads_an_agents_runs_with_a_failed_checks_words_as_one_sentence(bakery):
    answer = _done(bakery, READ, HISTORY, {"agent_id": bakery.ids["baker"]})
    assert (answer["agent_name"], answer["count"]) == ("Baker", 2)
    failed, done = answer["runs"]
    assert set(failed) <= set(RUN_FIELDS) and not set(COST_FIELDS) & set(failed)
    assert failed["status"] == "error" and failed["error_message"] == FAILED_TEXT
    assert [check["detail"] for check in failed["findings"]] == [FAILED_TEXT, FAILED_TEXT]
    assert done["findings"][0]["detail"] == "The proofing room is warm." and done["error_message"] is None
    assert STORED_ERROR not in json.dumps(answer)


def test_a_key_reads_the_runs_tokens_and_cost_only_with_analytics_read(bakery):
    runs = _done(bakery, READ_COSTS, HISTORY, {"agent_id": bakery.ids["baker"]})["runs"]
    assert (runs[1]["tokens_used"], runs[1]["cost"]) == (50, 0.05)


def test_another_workspaces_runs_are_never_read_and_an_id_out_of_shape_is_refused(bakery):
    assert _refused(bakery, READ, HISTORY, {"agent_id": bakery.ids["elsewhere"]}) == NOT_FOUND
    assert _refused(bakery, READ, HISTORY, {"agent_id": "baker"}) == NOT_AN_ID.format(said="baker")


def test_a_run_whose_stored_findings_are_not_json_reads_as_stored_and_fails_nothing(bakery):
    from modules.tools.discovery.handlers_heartbeats import get_agent_heartbeat_history

    writer = bakery.ids["writer"]
    s = bakery.new_session()
    _run_row(s, bakery.ws, writer, "success", "not json {", datetime.utcnow())
    s.commit()
    s.close()
    (run,) = _handler(bakery, get_agent_heartbeat_history, {"agent_id": writer})["runs"]
    assert (run["findings"], run["findings_count"], run["error_message"]) == ("not json {", 0, None)
    (seen,) = _done(bakery, READ, HISTORY, {"agent_id": writer})["runs"]
    assert seen["findings"] == []


def test_off_a_keys_turn_the_history_answers_whole(bakery):
    from modules.tools.discovery.handlers_heartbeats import get_agent_heartbeat_history

    answer = _handler(bakery, get_agent_heartbeat_history, {"agent_id": bakery.ids["baker"], "limit": 1})
    (run,) = answer["runs"]
    assert run["error_message"] == STORED_ERROR and run["tokens_used"] == 0 and "started_at" in run


# ── platform_list_agent_heartbeats ────────────────────────────────────────────


def test_a_key_lists_the_workspaces_heartbeats_and_a_last_runs_tokens_only_with_analytics_read(bakery):
    answer = _done(bakery, READ, LIST)
    by_agent = {row["agent_id"]: row for row in answer["heartbeats"]}
    assert set(by_agent) == {bakery.ids["baker"], bakery.ids["auto"]}
    assert (answer["count"], answer["total"], answer["more"]) == (2, 2, False)
    baker = by_agent[bakery.ids["baker"]]
    assert (baker["interval_minutes"], baker["auto_act"], baker["last_run"]["status"]) == (30, True, "error")
    assert "tokens_used" not in baker["last_run"]
    costs = _done(bakery, READ_COSTS, LIST)["heartbeats"]
    assert all("tokens_used" in row["last_run"] for row in costs if row["last_run"])
    assert "Elsewhere" not in json.dumps(answer)


def test_a_cut_listing_counts_every_heartbeat_and_says_more_exist(bakery):
    answer = _done(bakery, READ, LIST, {"limit": 1})
    assert [row["agent_id"] for row in answer["heartbeats"]] == [min(bakery.ids["baker"], bakery.ids["auto"])]
    assert (answer["count"], answer["total"], answer["more"]) == (1, 2, True)


# ── what a key reads of a run's checks, reason and actions ───────────────────


def test_a_key_reads_a_checks_detail_only_where_the_agent_wrote_it_and_never_a_failed_runs_words():
    from modules.tools.discovery.heartbeat_key_view import run_seen

    failed = run_seen({"id": 1, "status": "error", "actions_taken": [
        {"tool": "send_message", "params": {"error": STORED_ERROR}}, {"action": "notify"}, STORED_ERROR],
        "findings": [{"check": "timeout", "detail": STORED_ERROR}, {"check": "llm_analysis", "detail": "Warm."},
                     {"check": "paused", "detail": STORED_ERROR, "trace": STORED_ERROR}]}, False)
    assert failed["findings"] == [{"check": "timeout", "detail": FAILED_TEXT},
                                  {"check": "llm_analysis", "detail": "Warm."},
                                  {"check": "paused", "detail": FAILED_TEXT}]
    assert failed["actions_taken"] == [{"tool": "send_message", "detail": FAILED_TEXT}, {"action": "notify"},
                                       FAILED_TEXT]
    assert STORED_ERROR not in json.dumps(failed)
    fine = run_seen({"id": 2, "status": "success", "actions_taken": [{"tool": "send_message", "params": {"to": "a"}}],
                     "findings": [{"check": "cli_ticket", "detail": STORED_ERROR}, "loose words"]}, False)
    assert fine["findings"] == [{"check": "cli_ticket"}]
    assert fine["actions_taken"] == [{"tool": "send_message", "params": {"to": "a"}}]


def test_a_failed_runs_reason_reads_as_the_fixed_sentence_on_a_keys_turn():
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.heartbeat_key_view import run_answer_as_a_key_reads

    answer = {"success": True, "agent_id": 1, "status": "error", "reason": STORED_ERROR, "findings": [],
              "actions_taken": []}
    with turn_surface(SERVER_KEY, WRITE, key=A_KEY):
        assert run_answer_as_a_key_reads(answer)["reason"] == FAILED_TEXT
        skipped = run_answer_as_a_key_reads({**answer, "status": "skipped", "reason": "outside_active_hours"})
    assert skipped["reason"] == "outside_active_hours"


# ── platform_run_agent_heartbeat: the key's call waits for a person ───────────


def test_a_keys_run_waits_for_a_person_and_runs_nothing(bakery):
    baker = bakery.ids["baker"]
    answer = _done(bakery, WRITE, RUN, {"agent_id": baker})
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, RUN)
    assert grants(bakery.new_session, bakery.ws) == 1 and bakery.service.ran == []
    (reason,) = grant_reasons(bakery.new_session, bakery.ws)
    assert f"'Baker' (agent #{baker})" in reason
    assert "its heartbeat runs every 30 minutes and acts on what it finds" in reason


def test_a_run_the_rule_refuses_is_answered_in_its_sentence_and_nobody_is_asked(bakery):
    ids = bakery.ids
    cases = ((NO_HEARTBEAT.format(id=ids["writer"]), {"agent_id": ids["writer"]}),
             (PROTECTED_REFUSAL, {"agent_id": ids["auto"]}),
             (NOT_FOUND_REFUSAL, {"agent_id": ids["elsewhere"]}),
             (NOT_AN_ID.format(said=f"{ids['baker']}.0"), {"agent_id": f"{ids['baker']}.0"}),
             (AGENT_ID_REQUIRED, {"agent_id": None}))
    for sentence, params in cases:
        assert _refused(bakery, WRITE, RUN, params) == sentence, params
    assert grants(bakery.new_session, bakery.ws) == 0 and bakery.service.ran == []


# ── platform_run_agent_heartbeat: the granted run, on the key's turn ─────────


def test_the_granted_run_runs_as_the_workspaces_own_and_reads_as_a_key_reads_it(bakery):
    from modules.tools.discovery.handlers_heartbeats import run_agent_heartbeat

    baker = bakery.ids["baker"]
    answer = _handler(bakery, run_agent_heartbeat, {"agent_id": baker}, scopes=WRITE)
    assert bakery.service.ran == [(baker, False)]
    assert (answer["success"], answer["agent_id"], answer["status"]) == (False, baker, "error")
    assert answer["error"] == FAILED_TEXT
    assert answer["findings"] == [{"check": "exec_error", "detail": FAILED_TEXT}]
    assert answer["findings_count"] == 1 and "tokens_used" not in answer
    assert STORED_ERROR not in json.dumps(answer)


def test_the_granted_run_holds_the_rule_again(bakery):
    from modules.tools.discovery.handlers_heartbeats import run_agent_heartbeat

    for agent, sentence in (("writer", NO_HEARTBEAT.format(id=bakery.ids["writer"])), ("auto", PROTECTED_REFUSAL)):
        answer = _handler(bakery, run_agent_heartbeat, {"agent_id": bakery.ids[agent]}, scopes=WRITE)
        assert answer == {"success": False, "error": sentence}, agent
    assert bakery.service.ran == []


# ── platform_run_agent_heartbeat: every caller ───────────────────────────────


def test_off_a_keys_turn_the_run_answers_whole_and_json_safe(bakery):
    from modules.tools.discovery.handlers_heartbeats import run_agent_heartbeat

    answer = _handler(bakery, run_agent_heartbeat, {"agent_id": bakery.ids["auto"]})
    assert bakery.service.ran == [(bakery.ids["auto"], False)]
    assert (answer["tokens_used"], answer["findings"][0]["detail"]) == (77, STORED_ERROR)
    assert (answer["success"], answer["error"]) == (False, STORED_ERROR)
    assert "_run_started_at" not in answer and json.dumps(answer)


PAUSED = "This agent is paused: its module is off."
CALM = {"check": "llm_analysis", "detail": "The proofing room is warm."}


@pytest.mark.parametrize("answers, why, why_to_a_key", [
    ({"status": "skipped", "findings": [{"check": "paused", "detail": PAUSED}]}, PAUSED, NO_REASON),
    ({"status": "skipped", "reason": "spending_limit", "detail": "The limit is reached."}, "The limit is reached.",
     "spending_limit"),
    ({"status": "skipped", "reason": "already_running"}, "already_running", "already_running"),
    ({"status": "error", "findings": [CALM, {"check": "error", "detail": STORED_ERROR}]}, STORED_ERROR, FAILED_TEXT),
    ({"status": "error"}, NO_REASON, NO_REASON),
])
def test_a_run_that_was_skipped_or_failed_is_no_success_and_says_why(bakery, answers, why, why_to_a_key):
    from modules.tools.discovery.handlers_heartbeats import run_agent_heartbeat

    bakery.service.answers = answers
    for scopes, said in ((None, why), (WRITE, why_to_a_key)):
        answer = _handler(bakery, run_agent_heartbeat, {"agent_id": bakery.ids["baker"]}, scopes=scopes)
        assert (answer["success"], answer["status"], answer["error"]) == (False, answers["status"], said), scopes


def test_a_run_that_went_through_is_a_success(bakery):
    from modules.tools.discovery.handlers_heartbeats import run_agent_heartbeat

    bakery.service.answers = {"status": "success", "findings": [CALM], "actions_taken": [], "tokens_used": 5}
    for scopes in (None, WRITE):
        answer = _handler(bakery, run_agent_heartbeat, {"agent_id": bakery.ids["baker"]}, scopes=scopes)
        assert answer["success"] is True and "error" not in answer and answer["findings"] == [CALM]


def test_a_run_is_refused_while_that_agents_tick_runs_and_once_the_allowance_is_used(bakery):
    from modules.tools.discovery.handlers_heartbeats import run_agent_heartbeat

    baker = bakery.ids["baker"]
    bakery.service._running_ticks[f"agent_{baker}"] = True
    assert _handler(bakery, run_agent_heartbeat, {"agent_id": baker}) == {
        "success": False, "error": ALREADY_RUNNING.format(id=baker)}
    bakery.service._running_ticks.clear()
    bakery.allowance.allowed = False
    refused = _handler(bakery, run_agent_heartbeat, {"agent_id": baker})
    assert refused["success"] is False and "Try again in 120 seconds" in refused["error"]
    assert bakery.service.ran == [] and count(bakery.new_session, RUNS, w=bakery.ws) == 2


def test_where_the_allowance_cannot_be_checked_the_action_runs_nothing(bakery):
    from modules.tools.discovery.handlers_heartbeats import run_agent_heartbeat
    from services.heartbeat_history import RUN_NOW_UNCHECKED

    bakery.allowance.down = True
    for scopes in (None, WRITE):
        answer = _handler(bakery, run_agent_heartbeat, {"agent_id": bakery.ids["baker"]}, scopes=scopes)
        assert answer == {"success": False, "error": RUN_NOW_UNCHECKED}, scopes
    assert bakery.service.ran == []


def test_an_agent_with_no_heartbeat_is_refused_on_every_turn(bakery):
    from modules.tools.discovery.handlers_heartbeats import run_agent_heartbeat

    answer = _handler(bakery, run_agent_heartbeat, {"agent_id": bakery.ids["writer"]})
    assert answer == {"success": False, "error": NO_HEARTBEAT.format(id=bakery.ids["writer"])}
    assert bakery.service.ran == []


# ── scopes ───────────────────────────────────────────────────────────────────


def test_a_key_without_the_scope_is_refused_each_action(bakery):
    baker = bakery.ids["baker"]
    for action, params in ((HISTORY, {"agent_id": baker}), (LIST, {}), (RUN, {"agent_id": baker})):
        assert _refused(bakery, OTHER, action, params) == SERVER_KEY_REFUSAL, action
    assert _refused(bakery, READ, RUN, {"agent_id": baker}) == SERVER_KEY_REFUSAL
    assert grants(bakery.new_session, bakery.ws) == 0 and bakery.service.ran == []
