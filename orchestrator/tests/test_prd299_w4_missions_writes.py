"""PRD-299 wave 4 (missions-a): a server key holding missions:write deletes a finished Mission and makes one from a
plan it already has.

Through POST /api/v1/mcp, with real keys:

- platform_delete_mission waits for a person on every call: a finished Mission's delete makes one approval and
  removes nothing, and its card names the Mission's goal, its state and how many board cards go with it; a running
  Mission, another workspace's and a malformed id are refused with nobody asked;
- platform_import_mission_plan makes a Mission that keeps the plan's steps and order, waits for a person's approval
  (not approved by the policy, the dial or the countdown, and never by an agent with no person behind it), and is
  the key's on record (created_by, started_by, plan_by_a_key, its events); what a key never sets is refused by
  name and nothing is made; a second waiting copy of the key's own is refused;
- a key holding missions:read alone is refused both.

The delete's handler entered on a key's turn, as the granted run enters it, removes the run and its linked cards
and holds the rule again. Off a key's turn the delete takes a Mission's card number, and the import keeps the plan
as the person's, holding what platform_create_mission holds for the same caller: the owner's approval policy on
auto_approve, at most 20 steps, and nothing the planner sets on a new Mission (a step's tools, the plan's token
estimate and how many steps run at once).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.mission_import_key_writes import NOT_A_STEP_KEY
from modules.tools.discovery.mission_key_deletes import NOT_FOUND
from modules.tools.discovery.mission_key_writes import A_PERSON_APPROVES, HELD, LIMITS, TOO_MANY, TOOLS, WHY_HELD
from services.mission_delete import NOT_FINISHED
from services.mission_key_record import PLAN_BY_A_KEY, STARTED_BY
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_missions import (
    OWNER,
    READS,
    TABLES,
    WRITES,
    events_of,
    mission_row,
    missions_in,
    principal_of,
    seed_mission,
    set_workspace_settings,
    stand_in_for_the_coordinator,
    step_ids,
    step_contexts,
    steps_of,
)

DELETE, IMPORT = "platform_delete_mission", "platform_import_mission_plan"
ALL_TABLES = ("approval_grants", *TABLES)
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
REASON = "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
CARDS = "SELECT count(*) FROM board_tasks WHERE workspace_id = CAST(:w AS uuid)"
GOAL = "Open the new bakery in Cascais"
PLAN = {"tasks": [{"temp_id": "t1", "title": "Find the premises", "agent_role": "researcher", "sequence_number": 1},
                  {"temp_id": "t2", "title": "Hire the bakers", "description": "Two bakers and a manager.",
                   "dependencies": ["t1"], "sequence_number": 2}],
        "dependencies": [{"from": "t1", "to": "t2"}]}
DONE_STEPS = (("Draft the offer", "verified", None), ("Agree the salary", "verified", None))


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def desk(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    stand_in_for_the_coordinator(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-mission-writes"), make_workspace(new_session, "prd299-w4-o")
    key = mint_server_key(new_session, ws, WRITES)
    yield NS(ws=ws, other=other, key=key["key"], principal=principal_of(key), client=route_client(monkeypatch),
             new_session=new_session)
    drop_workspace(new_session, ws, ALL_TABLES)
    drop_workspace(new_session, other, ALL_TABLES)


def _one(desk, sql, ws=None):
    s = desk.new_session()
    try:
        return s.execute(text(sql), {"w": ws or desk.ws}).scalar()
    finally:
        s.close()


def _finished(desk, ws=None, state="completed"):
    """A Mission of ``ws`` in ``state``, with its card and one step's card: its id."""
    run = seed_mission(desk.new_session, ws or desk.ws, state, steps=DONE_STEPS)
    s = desk.new_session()
    s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, source_type, orchestration_task_id, "
        "workspace_seq, created_by_type, created_by_id) VALUES (CAST(:w AS uuid), 'Draft the offer', 'done', "
        "'medium', 'orchestration_task', CAST(:t AS uuid), 9101, 'user', :o)"),
        {"w": ws or desk.ws, "t": step_ids(desk.new_session, run)[0], "o": OWNER})
    s.commit()
    s.close()
    return run


def _call(desk, name, arguments, key=None):
    return call_tool(desk.client, key or desk.key, name, arguments)


def _refused(desk, name, arguments):
    reply = _call(desk, name, arguments)
    assert reply["isError"] is True, tool_text(reply)
    assert _one(desk, GRANTS) == 0
    return tool_text(reply)


def _on_the_keys_turn(desk, handler, params, ws=None):
    from core.security.surface import SERVER_KEY, turn_surface

    s = desk.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITES, key=desk.principal):
            return asyncio.run(handler(s, UUID(ws or desk.ws), params))
    finally:
        s.close()


def _off_a_keys_turn(desk, handler, params):
    s = desk.new_session()
    try:
        return asyncio.run(handler(s, UUID(desk.ws), params))
    finally:
        s.close()


# ── platform_delete_mission ──────────────────────────────────────────────────────────────────────────────────


def test_a_keys_delete_waits_for_a_person_and_its_card_names_the_mission(desk):
    run = _finished(desk)
    reply = _call(desk, DELETE, {"mission_id": run})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", DELETE)
    assert _one(desk, GRANTS) == 1 and mission_row(desk.new_session, run) is not None
    reason = _one(desk, REASON)
    assert "Hire the new head chef 101" in reason and f"Mission {run} (completed), with its 2 board cards" in reason


def test_granted_the_delete_removes_the_mission_and_its_cards(desk):
    from modules.tools.discovery.handlers_mission_writes import delete_mission

    run = _finished(desk)
    out = _on_the_keys_turn(desk, delete_mission, {"mission_id": run})
    assert (out["success"], out["mission_id"], out["cards_deleted"]) == (True, run, 2), out
    assert mission_row(desk.new_session, run) is None and _one(desk, CARDS) == 0
    assert steps_of(desk.new_session, run) == []


@pytest.mark.parametrize("state", ["running", "paused", "awaiting_approval"])
def test_an_unfinished_mission_is_refused_and_nobody_is_asked(desk, state):
    run = seed_mission(desk.new_session, desk.ws, state, steps=DONE_STEPS)
    assert _refused(desk, DELETE, {"mission_id": run}) == NOT_FINISHED.format(state=state)
    assert mission_row(desk.new_session, run).state == state


def test_another_workspaces_mission_and_a_malformed_id_are_not_found_and_nobody_is_asked(desk):
    theirs = _finished(desk, ws=desk.other)
    assert _refused(desk, DELETE, {"mission_id": theirs}) == NOT_FOUND.format(mission_id=theirs)
    assert _refused(desk, DELETE, {"mission_id": "#0101"}) == NOT_FOUND.format(mission_id="#0101")
    assert mission_row(desk.new_session, theirs) is not None


def test_granted_the_rule_holds_again(desk):
    from modules.tools.discovery.handlers_mission_writes import delete_mission

    theirs = _finished(desk, ws=desk.other)
    out = _on_the_keys_turn(desk, delete_mission, {"mission_id": theirs})
    assert out == {"success": False, "error": NOT_FOUND.format(mission_id=theirs)}
    running = seed_mission(desk.new_session, desk.ws, "running", steps=DONE_STEPS)
    out = _on_the_keys_turn(desk, delete_mission, {"mission_id": running})
    assert out == {"success": False, "error": NOT_FINISHED.format(state="running")}
    assert mission_row(desk.new_session, theirs) is not None and mission_row(desk.new_session, running) is not None


def test_off_a_keys_turn_a_finished_mission_is_deleted_by_its_cards_number(desk):
    from modules.tools.discovery.handlers_mission_writes import delete_mission

    run = _finished(desk)
    out = _off_a_keys_turn(desk, delete_mission, {"mission_id": "#0101"})
    assert out["success"] is True and out["mission_id"] == run, out
    assert mission_row(desk.new_session, run) is None


# ── platform_import_mission_plan ─────────────────────────────────────────────────────────────────────────────


def _imported(desk, **over):
    reply = _call(desk, IMPORT, {"goal": GOAL, "plan": PLAN, **over})
    assert reply["isError"] is False, tool_text(reply)
    [mission] = missions_in(desk.new_session, desk.ws)
    return tool_json(reply), mission


def test_an_imported_plan_keeps_its_steps_waits_for_a_person_and_is_the_keys(desk):
    answer, mission = _imported(desk)
    assert answer["state"] == mission.state == "awaiting_approval"
    assert answer["message"] == A_PERSON_APPROVES and set(answer["mission"]["plan"]) <= {"tasks", "dependencies"}
    assert [title for title, _ in steps_of(desk.new_session, mission.id)] == ["Find the premises", "Hire the bakers"]
    assert mission.created_by == desk.principal
    assert mission.config[STARTED_BY] == {"kind": "api_key", "id": desk.principal}
    assert mission.config[PLAN_BY_A_KEY]["id"] == desk.principal and mission.config["imported_plan"] is True
    events = events_of(desk.new_session, mission.id)
    assert ("run_created", "api_key", desk.principal) in events
    assert not [event for event in events if event[1:] == ("human", desk.principal)]


def test_an_imported_plan_waits_whatever_the_policy_the_dial_or_the_countdown(desk):
    from services.coordinator_service import CoordinatorService

    set_workspace_settings(desk.new_session, desk.ws, {"approval_policy": {"policy": "full_auto"},
                                                       "autonomy": {"level": "full"}})
    _, mission = _imported(desk)
    service = CoordinatorService()
    service._queue_initial_tasks = lambda *a, **k: 0
    s = desk.new_session()
    try:
        service.check_approval_countdowns(s, UUID(desk.ws))
        s.commit()
    finally:
        s.close()
    assert mission_row(desk.new_session, mission.id).state == "awaiting_approval"


def test_an_agent_with_no_person_behind_it_cannot_approve_an_imported_plan(desk):
    from modules.tools.discovery.handlers_missions import approve_mission

    _, mission = _imported(desk)
    out = _off_a_keys_turn(desk, approve_mission, {"mission_id": str(mission.id)})
    assert out == {"success": False, "error": A_PERSON_APPROVES}


def _plan_with(**step):
    return {**PLAN, "tasks": [{**PLAN["tasks"][0], **step}, PLAN["tasks"][1]]}


@pytest.mark.parametrize(("arguments", "said"), [
    ({"plan": _plan_with(required_tools=["web_search"])}, HELD.format(field="required_tools", why=TOOLS)),
    ({"plan": {**PLAN, "token_estimate": 10}}, HELD.format(field="token_estimate", why=LIMITS)),
    ({"config": {"auto_approve": True}}, HELD.format(field="auto_approve", why=WHY_HELD["auto_approve"])),
    ({"plan": {"tasks": [{"title": f"Step {n}"} for n in range(21)]}}, TOO_MANY.format(field="plan.tasks",
                                                                                      limit=20)),
    ({"plan": _plan_with(id="t9")}, NOT_A_STEP_KEY.format(field="id")),
], ids=["required-tools", "token-estimate", "auto-approve", "21-steps", "another-step-key"])
def test_what_a_key_never_sends_is_refused_by_name_and_nothing_is_made(desk, arguments, said):
    assert _refused(desk, IMPORT, {"goal": GOAL, "plan": PLAN, **arguments}) == said
    assert missions_in(desk.new_session, desk.ws) == []


def test_a_second_waiting_copy_of_the_keys_own_is_refused(desk):
    _, first = _imported(desk)
    said = _refused(desk, IMPORT, {"goal": GOAL, "plan": PLAN})
    assert str(first.id) in said and "waiting for a person's approval" in said
    assert len(missions_in(desk.new_session, desk.ws)) == 1


def test_off_a_keys_turn_the_import_is_the_persons(desk):
    from modules.tools.discovery.handlers_mission_writes import import_mission_plan

    out = _off_a_keys_turn(desk, import_mission_plan, {"goal": GOAL, "plan": PLAN, "_created_by": OWNER})
    assert out["success"] is True and out["state"] == "awaiting_approval", out
    assert [task["title"] for task in out["tasks"]] == ["Find the premises", "Hire the bakers"]
    [mission] = missions_in(desk.new_session, desk.ws)
    assert mission.created_by == OWNER and STARTED_BY not in mission.config and PLAN_BY_A_KEY not in mission.config


RUN_LIMITS = ("SELECT token_budget_estimate, max_concurrent FROM orchestration_runs "
              "WHERE workspace_id = CAST(:w AS uuid)")


def test_off_a_keys_turn_the_import_holds_what_a_new_mission_holds(desk):
    from modules.tools.discovery.handlers_missions import AUTO_APPROVE_HELD_NOTE
    from modules.tools.discovery.handlers_mission_writes import import_mission_plan

    plan = {**_plan_with(required_tools=["web_search"]), "token_estimate": 999_999, "max_concurrent": 9}
    out = _off_a_keys_turn(desk, import_mission_plan, {"goal": GOAL, "plan": plan, "_created_by": OWNER,
                                                       "config": {"auto_approve": True, "keep": "yes"}})
    assert out["success"] is True and out["state"] == "awaiting_approval", out
    assert out["message"].endswith(AUTO_APPROVE_HELD_NOTE)
    [mission] = missions_in(desk.new_session, desk.ws)
    assert "auto_approve" not in mission.config and mission.config["keep"] == "yes"
    assert [title for title, _ in steps_of(desk.new_session, mission.id)] == ["Find the premises", "Hire the bakers"]
    assert all("required_tools" not in context for context in step_contexts(desk.new_session, mission.id))
    s = desk.new_session()
    try:
        tokens, at_once = s.execute(text(RUN_LIMITS), {"w": desk.ws}).one()
    finally:
        s.close()
    assert tokens != 999_999 and at_once == 1


def test_off_a_keys_turn_a_plan_past_twenty_steps_is_refused(desk):
    from modules.tools.discovery.handlers_mission_writes import TOO_MANY_STEPS, import_mission_plan

    plan = {"tasks": [{"title": f"Step {n}"} for n in range(21)]}
    out = _off_a_keys_turn(desk, import_mission_plan, {"goal": GOAL, "plan": plan, "_created_by": OWNER})
    assert out == {"success": False, "error": TOO_MANY_STEPS.format(most=20)}
    assert missions_in(desk.new_session, desk.ws) == []


def test_on_a_persons_chat_the_import_is_owner_only_and_its_card_says_the_plan(desk):
    from modules.tools.discovery import owner_only
    from modules.tools.discovery.card_question import READERS

    assert owner_only.is_owner_only(IMPORT, {"goal": GOAL, "plan": PLAN})
    assert owner_only.VERBS[IMPORT] == "start a mission from a plan"
    lines = READERS[IMPORT](None, UUID(desk.ws), IMPORT, {"goal": GOAL, "plan": PLAN})
    assert lines == [f"- goal: {GOAL}", "- steps:", "  1. Find the premises", "  2. Hire the bakers",
                     "- plan: waits for approval like any new Mission"]


def test_a_key_holding_missions_read_alone_is_refused_both(desk):
    key = mint_server_key(desk.new_session, desk.ws, READS)["key"]
    run = _finished(desk)
    for name, params in ((DELETE, {"mission_id": run}), (IMPORT, {"goal": GOAL, "plan": PLAN})):
        reply = _call(desk, "run_action", {"action": name, "params": params}, key=key)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name
    assert _one(desk, GRANTS) == 0 and mission_row(desk.new_session, run) is not None
    assert len(missions_in(desk.new_session, desk.ws)) == 1
