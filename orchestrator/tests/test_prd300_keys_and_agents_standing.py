"""PRD-300 §5.9 (the owner's decision of 15 Dec 2026): who a dashboard tool's call is made by, read from the server.

* A server key is a maker on its own turn. An agent is one only on the workspace's own work: a board ticket (the API
  runtime's mark or a session's), a schedule, a Mission or a Playbook, each read from a mark only the server writes.
* A person in the context, a widget visitor's turn, a room's turn, a channel's or a webhook's message and a check-in
  are none of them a maker's; nor is an agent whose id the server's context does not name.
* What a caller writes itself (``_dashboard_maker``, ``_agent_id``) is taken away before the handler.
* A save, a change of title or audience and an older version brought back are live on a key's call, the same list a
  key's approval rules read, and never on an agent's (23 Dec 2026); a delete is not, whatever the autonomy dial says.
* A schedule's and a Playbook's mark reaches the dashboard tools alone: every other tool's context is as it was.
* A session's dashboard tools are the actions, with the actions' own fields, and carry the ticket that marks the run.
* What a key or an agent reads of a feed holds no value.

No database, model or network.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.security.room_turn import RoomTurn, room_turn
from core.security.server_key_route_actions import LIVE_ON_A_KEYS_CALL
from core.security.surface import SERVER_KEY, WIDGET, turn_surface
from modules.tools.discovery import dashboard_run_asker as asker
from modules.tools.discovery import dashboard_standing as standing
from modules.tools.discovery.platform_executor import ASKS_EVEN_UNDER_FULL_AUTONOMY
from modules.tools.discovery.record_tool_agent import CALLING_AGENT_KEY, agent_of_the_call, with_calling_agent
from modules.tools.execution.held_context import acts_for_its_run
from services import session_dashboard_tools as session
from services import session_tools as st
from services.mission_key_record import keys_behind_plan, with_the_keys_plan
from services.dashboards.figureless import NOT_RUN, feed_said, trial_said, without_counts

AGENT = 41
WS = uuid.uuid4()
KEY = "sdk:00000000-0000-4000-8000-000000000300"
AN_AGENT = {"kind": "agent", "id": str(AGENT)}
A_KEY = {"kind": "api_key", "id": KEY}
NAMED = {CALLING_AGENT_KEY: AGENT}
ON_A_TICKET = {"board_task_id": 9, **NAMED}
A_FORGED_MAKER = {standing.MAKER_PARAM: {"kind": "api_key", "id": "sdk:someone"}}


@pytest.mark.parametrize("mark, run", [
    ({"board_task_id": 9}, "ticket"),
    ({"session_task_id": 9}, "ticket"),
    ({"playbook_execution_id": "run-1"}, "playbook"),
    ({"field_context": {"run_id": "m-1", "field_id": "f"}}, "mission"),
    (dict(standing.SCHEDULED_RUN), "schedule"),
])
def test_an_agent_on_the_workspaces_own_work_is_a_maker(mark, run):
    assert standing.unattended_run(mark) == run
    assert standing.maker_behind({**mark, **NAMED}) == AN_AGENT
    assert standing.maker_behind(mark) is None  # the server's context names no agent


@pytest.mark.parametrize("context", [
    None, {}, dict(NAMED), {"source": "scheduled_task", **NAMED}, {"unattended_run": "chat", **NAMED},
    {"field_context": {"field_id": "f"}, **NAMED}, {"check_in_agent_id": AGENT}, {"channel": "slack", **NAMED},
    {**ON_A_TICKET, "user_id": "user_1"}, {**ON_A_TICKET, "driving_user_id": 7},
    {**ON_A_TICKET, "conversation_id": "c-1"}, {**ON_A_TICKET, "system_role": "super_admin"},
])
def test_a_call_with_no_run_or_with_a_person_is_no_makers(context):
    assert standing.maker_behind(context) is None


def test_a_server_key_is_the_maker_on_its_own_turn_whatever_the_context_says():
    with turn_surface(SERVER_KEY, ("dashboards:write",), key=KEY):
        assert standing.maker_behind(None) == A_KEY and standing.maker_behind(ON_A_TICKET) == A_KEY
    with turn_surface(SERVER_KEY, ("dashboards:write",)):
        assert standing.maker_behind(ON_A_TICKET) is None  # a key's turn that names no key is nobody's


def test_a_visitors_turn_and_a_rooms_turn_are_never_a_makers():
    with turn_surface(WIDGET, ("dashboards:write",)):
        assert standing.maker_behind(ON_A_TICKET) is None
    with room_turn(RoomTurn(room_id="r", workspace_id="w", asker_id=7, later=True)):
        assert standing.maker_behind(ON_A_TICKET) is None


@pytest.mark.parametrize("action", sorted(standing.MAKER_ACTIONS))
def test_a_callers_own_maker_is_replaced_by_the_servers(action):
    params = {"dashboard_id": "x", **A_FORGED_MAKER}
    assert standing.MAKER_PARAM not in standing.maker_for_the_call(action, params, {})
    assert standing.maker_for_the_call(action, params, ON_A_TICKET)[standing.MAKER_PARAM] == AN_AGENT
    assert params[standing.MAKER_PARAM] == {"kind": "api_key", "id": "sdk:someone"}  # the caller's dict is not changed


def test_another_action_is_given_no_maker_and_keeps_no_forged_one():
    assert standing.maker_for_the_call("platform_create_task", dict(A_FORGED_MAKER), ON_A_TICKET) == {}


@pytest.mark.parametrize("action", sorted(standing.MAKER_ACTIONS))
def test_the_agent_is_the_contexts_and_never_the_calls(action):
    forged = {"dashboard_id": "x", "_agent_id": 1, "_agent_name": "Someone else"}
    assert agent_of_the_call(action, forged, ON_A_TICKET) == {"dashboard_id": "x", "_agent_id": AGENT}
    assert agent_of_the_call(action, forged, {}) == {"dashboard_id": "x"}


# ── what runs on the call ───────────────────────────────────────────────────

def _live(action, context):
    return standing.live_on_the_call(MagicMock(), WS, action, context)


@pytest.fixture
def asked_by(monkeypatch):
    """Says whether the work an agent is on was a manager's to ask for."""
    return lambda answer: monkeypatch.setattr(standing, "asked_by_a_manager", lambda db, ws, context: answer)


def test_what_is_live_on_a_keys_call_is_one_list_and_an_agents_never_is(asked_by):
    # Since 23 Dec 2026 an agent's save waits for a card on a manager's work too
    # (tests/test_prd300_an_agents_save_waits_for_a_card.py).
    asked_by(True)
    assert standing.LIVE_ON_THE_CALL == LIVE_ON_A_KEYS_CALL == {
        "platform_save_dashboard", "platform_update_dashboard", "platform_restore_dashboard_version"}
    for action in standing.LIVE_ON_THE_CALL | {standing.CHANGE}:
        assert _live(action, ON_A_TICKET) is False
        assert _live(action, {"conversation_id": "c", "user_id": "user_1"}) is False
        with turn_surface(SERVER_KEY, ("dashboards:write",), key=KEY):
            assert _live(action, None) is True


@pytest.mark.parametrize("action", sorted(standing.LIVE_ON_THE_CALL | {standing.CHANGE}))
def test_an_agent_on_work_a_manager_did_not_ask_for_is_never_live_and_a_key_still_is(asked_by, action):
    asked_by(False)
    assert _live(action, ON_A_TICKET) is False
    with turn_surface(SERVER_KEY, ("dashboards:write",), key=KEY):
        assert _live(action, None) is True


def test_only_an_agents_saves_and_small_changes_ask():
    for action in standing.LIVE_ON_THE_CALL | {standing.CHANGE}:
        assert standing.an_agents_save_asks(action, ON_A_TICKET) is True
        assert standing.an_agents_save_asks(action, {"conversation_id": "c", "user_id": "user_1"}) is False
        with turn_surface(SERVER_KEY, ("dashboards:write",), key=KEY):
            assert standing.an_agents_save_asks(action, None) is False
    assert standing.an_agents_save_asks("platform_draft_dashboard", ON_A_TICKET) is False


def test_a_run_whose_asker_cannot_be_read_is_nobodys():
    broken = MagicMock()
    broken.begin_nested.side_effect = RuntimeError("no database")
    assert asker.asked_by_a_manager(broken, WS, ON_A_TICKET) is False
    assert asker.asked_by_a_manager(MagicMock(), WS, {standing.RUN_KEY: "ticket"}) is False  # a mark with no row


def test_a_missions_plan_names_every_key_that_changed_it():
    once = with_the_keys_plan({}, KEY, "plan_updated")
    assert keys_behind_plan({}) == frozenset() and keys_behind_plan(once) == {KEY}
    twice = with_the_keys_plan(once, "sdk:another", "replanned")
    assert keys_behind_plan(twice) == {KEY, "sdk:another"}
    assert keys_behind_plan(with_the_keys_plan(twice, KEY, "plan_updated")) == {KEY, "sdk:another"}


def test_a_delete_is_never_live_on_the_call(asked_by):
    asked_by(True)
    assert _live(standing.DELETE, ON_A_TICKET) is False
    with turn_surface(SERVER_KEY, ("dashboards:write",), key=KEY):
        assert _live(standing.DELETE, None) is False
    assert standing.DELETE in ASKS_EVEN_UNDER_FULL_AUTONOMY


@pytest.mark.parametrize("action", sorted(standing.ASKS_A_PERSON))
def test_a_person_who_could_not_make_the_change_is_refused_before_anybody_is_asked(monkeypatch, action):
    monkeypatch.setattr(standing, "driver_is_workspace_admin", lambda db, ws, context: context == {"user_id": "owner"})
    ws = uuid.uuid4()
    refused = standing.refused_before_a_card(MagicMock(), ws, action, {"user_id": "editor"})
    assert refused["success"] is False and refused["permission_denied"] is True
    assert standing.refused_before_a_card(MagicMock(), ws, action, {})["success"] is False  # made for nobody
    assert standing.refused_before_a_card(MagicMock(), ws, action, {"user_id": "owner"}) is None
    assert standing.refused_before_a_card(MagicMock(), ws, action, ON_A_TICKET) is None
    assert standing.refused_before_a_card(MagicMock(), ws, "platform_create_task", {"user_id": "editor"}) is None


# ── a run's mark reaches the dashboard tools alone ──────────────────────────

def _during(wrap, tool, context=None):
    async def step(**_kwargs):
        return with_calling_agent(context, tool, AGENT)

    return asyncio.run(wrap(step)(agent=AGENT))


def test_a_schedules_run_marks_the_dashboard_tools_and_no_other():
    assert standing.maker_behind(_during(standing.for_its_schedule, standing.SAVE)) == AN_AGENT
    held = _during(lambda step: standing.for_its_schedule(step, 12), standing.SAVE)
    assert held[asker.SCHEDULED_TASK] == 12  # the row that says who set the schedule
    assert _during(standing.for_its_schedule, "platform_create_agent") is None  # its context is still nobody's
    assert with_calling_agent(None, standing.SAVE, AGENT) is None  # after the run, the mark is gone


def test_a_playbooks_step_marks_the_dashboard_tools_and_the_calls_own_values_win():
    wrap = acts_for_its_run(lambda **_call: {"playbook_execution_id": "run-1", "source": "playbook"})
    assert standing.maker_behind(_during(wrap, standing.SAVE)) == AN_AGENT
    made = _during(wrap, standing.SAVE, {"source": "the call's", "driving_user_id": 7})
    assert made["source"] == "the call's" and standing.maker_behind(made) is None  # a person drives it


# ── a Claude Code session's tools ───────────────────────────────────────────

def test_a_sessions_tools_are_the_actions_with_their_own_fields():
    from modules.tools.discovery import get_action_registry

    assert {session.ACTION_PREFIX + name for name in session.DASHBOARD_TOOLS} == set(standing.MAKER_ACTIONS)
    for name in session.DASHBOARD_TOOLS:
        tool, action = st.get_tool(name), get_action_registry().get(session.ACTION_PREFIX + name)
        assert tool.action == action.name and tool.reads_only == (action.permission_level == "read"), name
        assert set(tool.input_schema["properties"]) == set(action.parameters["properties"]), name
        assert tool.input_schema["required"] == action.parameters["required"], name
        assert session.ACTION_PREFIX not in json.dumps([tool.description, tool.input_schema]), name
        assert name in st.CARD_ATTRIBUTED_TOOLS, name  # its call carries the ticket, the mark of its run


def test_a_sessions_call_drops_a_forged_maker_and_names_what_is_missing():
    ctx = SimpleNamespace(task_id=9, agent_id=AGENT, workspace_id="w")
    tool = st.get_tool("change_dashboard")
    sent = {"dashboard_id": "x", "tile": "t", "remove": False, "workspace_id": "another", **A_FORGED_MAKER}
    assert st.resolve_parameters(tool, sent, ctx) == {"dashboard_id": "x", "tile": "t", "remove": False}
    with pytest.raises(st.SessionToolRefused, match="dashboard_id and tile"):
        st.resolve_parameters(tool, {"label": "Orders"}, ctx)


def test_an_answers_own_sentences_name_the_sessions_tools_and_its_document_is_untouched():
    document = {"text": "call platform_save_dashboard"}
    said = session.project_dashboard_answer({"success": True, "message": "call platform_save_dashboard with it",
                                             "document_data": document})
    assert said["message"] == "call save_dashboard with it" and said["document_data"] == document


# ── no figure ───────────────────────────────────────────────────────────────

DEFINITION = {"source": {"kind": "tool", "app": "shop", "action": "SHOP_LIST"}, "shape": {"kind": "count", "rows": "/o"}}


def test_a_feed_is_said_with_its_outline_and_never_its_value():
    state = {"status": "ok", "error": None, "data": {"value": 48210}, "fetched_at": "now", "alert_status": "firing"}
    said = feed_said(state, DEFINITION)
    assert "48210" not in json.dumps(said) and "data" not in said and "alert_status" not in said
    assert said["status"] == "ok" and said["data_outline"] is not None
    tried = trial_said({"status": "ok", "data": {"value": 48210}, "outline": {}}, DEFINITION)
    assert "48210" not in json.dumps(tried) and "data" not in tried and tried["data_outline"] is not None


def test_no_count_of_an_answer_is_said_to_a_key_or_an_agent():
    raw = {"orders": {"list": 4821, "first": {"id": "number", "…": "37 more keys"}}, "by": {"map": 913, "each": "text"}}
    assert without_counts(raw) == {"orders": {"list": "…", "first": {"id": "number", "…": "…"}},
                                   "by": {"map": "…", "each": "text"}}
    assert raw["orders"]["list"] == 4821  # a new value: the answer's own outline is not changed
    table = {"source": DEFINITION["source"], "shape": {
        "kind": "table", "rows": "/o", "columns": [{"key": "name", "field": "/n", "type": "text"}]}}
    some = trial_said({"status": "ok", "data": {"rows": [{"name": "a"}] * 3, "total": 3}, "outline": raw}, table)
    none = trial_said({"status": "ok", "data": {"rows": [], "total": 0}, "outline": raw}, table)
    assert some == none  # whether any row passed the caller's "where" cannot be read off the answer


def test_cores_own_read_is_said_as_not_run():
    board = {"source": {"kind": "automatos", "read": "board.stats", "params": {}}, "shape": {"kind": "value"}}
    assert feed_said({"status": "ok", "data": None}, board)["note"] == NOT_RUN
