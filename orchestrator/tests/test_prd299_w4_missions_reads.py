"""PRD-299 wave 4 (missions-a): a server key holding missions:read reads its workspace's Mission numbers, one
Mission's events, and a Mission's cost.

Through POST /api/v1/mcp, with real keys:

- platform_get_mission_stats counts over the key's workspace only; its top agents are named by id alone unless
  the key also holds agents:read;
- platform_list_mission_events gives one Mission's events newest first, one type or every type, a page at a
  time; a person's actor id and what a cancel said are not given to a key (one fixed sentence instead), an
  agent's and the coordinator's ids are; another workspace's Mission is not found;
- platform_get_mission with include_cost gains the Mission's cost (each step's tokens and their total), and
  without it gains nothing;
- a key without missions:read is refused each, and a public widget's turn reads no numbers, no events and no
  cost.

Off a key's turn the events are read as written.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from core.services.ticket_reasons import WAITING_FOR_YOUR_CHECK
from modules.tools.discovery.handlers_mission_reads import MISSION_NOT_FOUND, NOT_FOR_A_VISITOR, TYPE_NOT_KNOWN
from modules.tools.discovery.mission_reads_key_view import STOPPED, WAITS_FOR_A_CHECK
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_missions import OWNER, READS, TABLES, seed_mission, step_ids

STATS, EVENTS, GET = "platform_get_mission_stats", "platform_list_mission_events", "platform_get_mission"
ALL_TABLES = (*TABLES, "agents")
NO_SCOPE = ("mcp:connect", "agents:read")
DONE_STEPS = (("Draft the offer", "verified", None), ("Agree the salary", "verified", None))
CHAT_SAID = "Cancelled by the owner: the budget is spent on the launch"
CHECKED = f"{WAITING_FOR_YOUR_CHECK}Draft the offer"
AGENT_NAME = "Cook 0"
STEP_TOKENS = (30, 50)


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def desk(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-w4-mission-reads"), make_workspace(new_session, "prd299-w4-o")
    key = mint_server_key(new_session, ws, READS)
    yield NS(ws=ws, other=other, key=key["key"], client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, ALL_TABLES)
    drop_workspace(new_session, other, ALL_TABLES)


def _run_sql(desk, sql, params):
    s = desk.new_session()
    try:
        out = s.execute(text(sql), params)
        value = out.scalar() if out.returns_rows else None
        s.commit()
        return value
    finally:
        s.close()


def _agent(desk, ws=None):
    return _run_sql(desk, "INSERT INTO agents (name, agent_type, workspace_id, status) "
                          "VALUES (:n, 'custom', CAST(:w AS uuid), 'active') RETURNING id",
                    {"n": AGENT_NAME, "w": ws or desk.ws})


def _worked(desk, ws=None, card_seq=101):
    """A completed Mission of ``ws`` whose two verified steps were done by one agent: (its id, the agent's)."""
    run = seed_mission(desk.new_session, ws or desk.ws, "completed", steps=DONE_STEPS, card_seq=card_seq)
    agent = _agent(desk, ws)
    for step, tokens in zip(step_ids(desk.new_session, run), STEP_TOKENS):
        _run_sql(desk, "UPDATE orchestration_tasks SET assigned_agent_id = :a, tokens_used = :t "
                       "WHERE id = CAST(:s AS uuid)", {"a": agent, "t": tokens, "s": step})
    return run, agent


def _event(desk, run, event_type, actor_type, actor_id, seconds_ago, payload=None):
    _run_sql(desk, "INSERT INTO orchestration_events (run_id, event_type, actor_type, actor_id, payload, created_at) "
                   "VALUES (CAST(:r AS uuid), :e, :t, :a, CAST(:p AS jsonb), now() - make_interval(secs => :s))",
             {"r": run, "e": event_type, "t": actor_type, "a": actor_id, "p": json.dumps(payload), "s": seconds_ago})


def _with_events(desk, ws=None):
    """A Mission of ``ws`` with four events, oldest first: made, a step waits for a check, paused, cancelled."""
    run = seed_mission(desk.new_session, ws or desk.ws, "cancelled", steps=DONE_STEPS)
    _event(desk, run, "run_created", "coordinator", "coordinator", 40)
    _event(desk, run, "task_human_review_requested", "agent", "7", 30, {"stop_detail": CHECKED})
    _event(desk, run, "run_paused", "user", OWNER, 20)
    _event(desk, run, "run_cancelled", "user", OWNER, 10, {"stop_detail": CHAT_SAID})
    return run


def _call(desk, name, arguments, key=None):
    return call_tool(desk.client, key or desk.key, name, arguments)


def _read(desk, name, arguments, key=None):
    reply = _call(desk, name, arguments, key)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(desk, name, arguments):
    reply = _call(desk, name, arguments)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _handler_on(desk, handler, params, surface=None):
    from core.security.surface import turn_surface

    s = desk.new_session()
    try:
        with turn_surface(surface, ()):
            return asyncio.run(handler(s, UUID(desk.ws), params))
    finally:
        s.close()


# ── platform_get_mission_stats ───────────────────────────────────────────────────────────────────────────────


def test_the_numbers_count_over_the_keys_workspace_only_and_name_agents_by_id(desk):
    _, agent = _worked(desk)
    seed_mission(desk.new_session, desk.ws, "failed", card_seq=102)
    _worked(desk, ws=desk.other)
    stats = _read(desk, STATS, {})
    assert (stats["total_missions"], stats["success_rate"], stats["avg_tasks_per_mission"]) == (2, 0.5, 1.0)
    assert stats["top_agents"] == [{"agent_id": agent, "tasks_completed": 2, "avg_tokens_per_task": 40.0}]
    assert stats["period"] == "30d"


def test_a_key_that_also_holds_agents_read_reads_the_agents_name(desk):
    _, agent = _worked(desk)
    key = mint_server_key(desk.new_session, desk.ws, (*READS, "agents:read"))["key"]
    stats = _read(desk, STATS, {"period": "all"}, key=key)
    assert [(row["agent_id"], row["agent_name"]) for row in stats["top_agents"]] == [(agent, AGENT_NAME)]
    assert stats["period"] == "all"


# ── platform_list_mission_events ─────────────────────────────────────────────────────────────────────────────


def test_a_key_reads_the_events_newest_first_without_a_persons_id_or_words(desk):
    run = _with_events(desk)
    answer = _read(desk, EVENTS, {"mission_id": run})
    events = answer["events"]
    assert [event["event_type"] for event in events] == ["run_cancelled", "run_paused", "task_human_review_requested",
                                                         "run_created"]
    assert [event["actor_id"] for event in events] == [None, None, "7", "coordinator"]
    assert [event["stop_detail"] for event in events] == [STOPPED, None, WAITS_FOR_A_CHECK, None]
    assert answer["total"] == 4 and all("payload" not in event for event in events)
    flat = json.dumps(answer)
    assert OWNER not in flat and CHAT_SAID not in flat


def test_paging_and_the_type_filter(desk):
    run = _with_events(desk)
    page = _read(desk, EVENTS, {"mission_id": run, "limit": 2, "offset": 1})
    assert [event["event_type"] for event in page["events"]] == ["run_paused", "task_human_review_requested"]
    assert (page["total"], page["limit"], page["offset"]) == (4, 2, 1)
    one_type = _read(desk, EVENTS, {"mission_id": run, "event_type": "run_cancelled"})
    assert [event["event_type"] for event in one_type["events"]] == ["run_cancelled"] and one_type["total"] == 1
    said = _refused(desk, EVENTS, {"mission_id": run, "event_type": "nope"})
    assert said.startswith("Invalid event_type: 'nope'") and said == TYPE_NOT_KNOWN.format(event_type="nope")


def test_another_workspaces_mission_and_a_malformed_id_are_not_found(desk):
    theirs = _with_events(desk, ws=desk.other)
    assert _refused(desk, EVENTS, {"mission_id": theirs}) == MISSION_NOT_FOUND.format(mission_id=theirs)
    assert _refused(desk, EVENTS, {"mission_id": "not-an-id"}) == MISSION_NOT_FOUND.format(mission_id="not-an-id")


def test_off_a_keys_turn_the_events_are_read_as_written(desk):
    from modules.tools.discovery.handlers_mission_reads import list_mission_events

    run = _with_events(desk)
    out = _handler_on(desk, list_mission_events, {"mission_id": run})
    assert out["success"] is True
    assert [event["actor_id"] for event in out["events"]] == [OWNER, OWNER, "7", "coordinator"]
    assert out["events"][0]["stop_detail"] == CHAT_SAID and out["events"][2]["stop_detail"] == CHECKED


# ── platform_get_mission with include_cost ───────────────────────────────────────────────────────────────────


def test_include_cost_adds_the_missions_cost_and_without_it_nothing(desk):
    run, _ = _worked(desk)
    mission = _read(desk, GET, {"mission_id": run, "include_cost": True})["mission"]
    cost = mission["cost"]
    assert cost["total_tokens"] == sum(STEP_TOKENS) and "mission_id" not in cost
    assert [task["tokens_used"] for task in cost["tasks"]] == list(STEP_TOKENS)
    assert cost["estimated_cost"] >= 0 and cost["cost_per_1k_tokens"] > 0
    assert "cost" not in _read(desk, GET, {"mission_id": run})["mission"]


# ── who reads them ───────────────────────────────────────────────────────────────────────────────────────────


def test_a_key_without_missions_read_is_refused_each(desk):
    key = mint_server_key(desk.new_session, desk.ws, NO_SCOPE)["key"]
    run = _with_events(desk)
    for name, params in ((STATS, {}), (EVENTS, {"mission_id": run}), (GET, {"mission_id": run, "include_cost": True})):
        reply = _call(desk, "run_action", {"action": name, "params": params}, key=key)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name


def test_a_public_widgets_turn_reads_no_numbers_no_events_and_no_cost(desk):
    from core.security.surface import WIDGET
    from modules.tools.discovery.handlers_mission_reads import get_mission_stats, list_mission_events
    from modules.tools.discovery.handlers_missions import get_mission

    run, _ = _worked(desk)
    refused = {"success": False, "error": NOT_FOR_A_VISITOR}
    assert _handler_on(desk, get_mission_stats, {}, surface=WIDGET) == refused
    assert _handler_on(desk, list_mission_events, {"mission_id": run}, surface=WIDGET) == refused
    out = _handler_on(desk, get_mission, {"mission_id": run, "include_cost": True}, surface=WIDGET)
    assert out["success"] is True and "cost" not in out["mission"]
