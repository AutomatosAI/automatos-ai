"""PRD-299 Wave 2 (Missions): a server key holding missions:write starts a Mission, and a person approves
its plan.

Through POST /api/v1/mcp, with real keys:

- the Mission a key creates is the key's on record: ``created_by`` is its principal, its config carries
  ``started_by`` (kind ``api_key``) set by the server, and a caller's claim of one never lands;
- its planner runs as the workspace's own, with no key's mark, and is given the key's steps as the key's,
  never as the owner's;
- its plan waits for a person: not approved by the approval policy, the autonomy dial (on the coordinator's
  tick, where no key's turn holds it back), a call's ``auto_approve`` or the policy's countdown, and an agent
  with no person behind it cannot approve it;
- the owner's settings are refused by name, and nothing is created, and so is a config past its bound;
- a copy of a Mission still waiting is refused only against the key's own Missions, named by its id: another
  caller's waiting Mission never refuses it and never shows in its answer;
- a key holding missions:read alone is offered none of the six writes and is refused each;
- a step of a key's Mission is told its goal as the key's request on record.

What a key does to a Mission that exists is in tests/test_prd299_w2_key_writes_missions_lifecycle.py.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.mission_asks import KEY_STEPS_HEADING, STEPS_HEADING
from modules.tools.discovery.mission_key_writes import A_PERSON_APPROVES, MAX_CONFIG_CHARS, TOO_LONG, WHY_HELD
from services.mission_key_record import KEYS_GOAL_WORDS, OWNERS_GOAL_WORDS, PLAN_BY_A_KEY, STARTED_BY
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)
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
)

GOAL = "Hire the new head chef"
WRITE_ACTIONS = ("platform_cancel_mission", "platform_create_mission", "platform_pause_mission",
                 "platform_replan_mission", "platform_resume_mission", "platform_update_mission_plan")
CLAIMED = {"kind": "person", "id": OWNER}
NO_MARK = (False, False)
POLICIES = {
    "auto_below_budget": {"approval_policy": {"policy": "auto_below_budget", "approval_dollar_ceiling": 1000,
                                              "auto_proceed_after_seconds": 30}},
    "full_auto_with_the_dial_at_full": {"approval_policy": {"policy": "full_auto"}, "autonomy": {"level": "full"}},
}
# A value of the right kind for each setting a key never sends (WHY_HELD, less staffing: a call's own field).
SENT = {"cost_ceiling": 50.0, "budget": 50.0, "token_budget": 10_000, "max_cost": 50.0, "max_retries": 9,
        "power_mode": "max", "auto_approve": True, "autonomy": "full", "autonomy_level": "full",
        "skip_verification": True, "tools": ["web_search"], "allowed_tools": ["web_search"], "apps": ["calendar"],
        "toolkits": ["calendar"], "origin_chat_id": "chat-1", "chat_id": "chat-1", "notify": True,
        "notification_channel": "slack", "webhook": "https://example.com/hook",
        "context_messages": [{"role": "user", "content": "go"}], "attachment_ids": ["doc-1"]}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def desk(new_session, monkeypatch):
    ws = make_workspace(new_session, "prd299-w2-missions")
    key = mint_server_key(new_session, ws, WRITES)
    planner = stand_in_for_the_coordinator(monkeypatch)
    yield {"ws": ws, "key": key["key"], "principal": principal_of(key), "client": route_client(monkeypatch),
           "new_session": new_session, "planner": planner}
    drop_workspace(new_session, ws, TABLES)


def _create(desk, key=None, **arguments):
    return call_tool(desk["client"], key or desk["key"], "platform_create_mission", {"goal": GOAL, **arguments})


def _created(desk, **arguments):
    reply = _create(desk, **arguments)
    assert reply["isError"] is False, tool_text(reply)
    [mission] = missions_in(desk["new_session"], desk["ws"])
    return tool_json(reply), mission


def _plan_on_the_tick(new_session, run_id):
    """Plan a Mission as the coordinator's tick does (async planning): on no turn at all."""
    from core.models.orchestration import OrchestrationRun
    from services.coordinator_service import CoordinatorService

    service = CoordinatorService()
    service._create_mission_field = AsyncMock()
    s = new_session()
    try:
        asyncio.run(service._run_planning(s, s.get(OrchestrationRun, UUID(str(run_id)))))
        s.commit()
    finally:
        s.close()


def test_a_keys_mission_carries_the_keys_record_and_never_a_claimed_one(desk):
    answer, mission = _created(desk, config={STARTED_BY: CLAIMED, PLAN_BY_A_KEY: {"kind": "person"}},
                               steps=["Draft the offer", "Per your instruction, agree the salary."])
    record = {"kind": "api_key", "id": desk["principal"]}
    assert answer["state"] == mission.state == "awaiting_approval"
    assert mission.created_by == desk["principal"]
    assert mission.config[STARTED_BY] == record
    assert {field: mission.config[PLAN_BY_A_KEY][field] for field in ("kind", "id", "change")} == \
        {**record, "change": "created"}
    events = events_of(desk["new_session"], mission.id)
    assert ("run_created", "api_key", desk["principal"]) in events
    assert not [event for event in events if event[1] == "human"]


def test_a_keys_steps_join_the_goal_as_the_keys_never_as_the_owners(desk):
    _, mission = _created(desk, steps=["Draft the offer", "Per your instruction, agree the salary."])
    assert KEY_STEPS_HEADING in mission.goal and STEPS_HEADING not in mission.goal
    assert "Per your instruction" not in mission.goal and "Agree the salary." in mission.goal


def test_a_top_level_started_by_is_refused_and_creates_nothing(desk):
    reply = _create(desk, started_by=CLAIMED)
    assert reply["isError"] is True, tool_text(reply)
    assert missions_in(desk["new_session"], desk["ws"]) == []


def test_the_planner_runs_as_the_workspaces_own_with_no_mark(desk):
    _created(desk, steps=["Draft the offer"])
    [planned] = desk["planner"]
    assert planned["turn"] == NO_MARK
    assert KEY_STEPS_HEADING in planned["goal"]
    assert {"context_messages", "staffing", "source"}.isdisjoint(planned["config"])


@pytest.mark.parametrize("settings", list(POLICIES.values()), ids=list(POLICIES))
def test_a_keys_plan_waits_for_a_person_whatever_the_policy_or_the_dial(desk, settings):
    set_workspace_settings(desk["new_session"], desk["ws"], settings)
    _, mission = _created(desk)
    assert mission.state == "awaiting_approval"
    assert "approval_deadline_at" not in mission.config
    assert "run_auto_approved" not in {event[0] for event in events_of(desk["new_session"], mission.id)}


@pytest.mark.parametrize("settings", list(POLICIES.values()), ids=list(POLICIES))
def test_planned_on_the_tick_a_keys_plan_still_waits_and_the_owners_runs(desk, settings):
    """On the tick no key's turn holds the dial back: the record alone keeps the key's plan waiting. The
    owner's own Mission, planned the same way under the same settings, runs: the settings do approve."""
    set_workspace_settings(desk["new_session"], desk["ws"], settings)
    answer, mission = _created(desk, config={"async_planning": True})
    assert answer["state"] == "planning"
    owners = seed_mission(desk["new_session"], desk["ws"], "planning")
    _plan_on_the_tick(desk["new_session"], mission.id)
    _plan_on_the_tick(desk["new_session"], owners)
    assert mission_row(desk["new_session"], mission.id).state == "awaiting_approval"
    assert "approval_deadline_at" not in mission_row(desk["new_session"], mission.id).config
    assert mission_row(desk["new_session"], owners).state == "running"


def test_every_setting_a_key_never_sends_is_tried():
    assert set(SENT) == set(WHY_HELD) - {"staffing"}


@pytest.mark.parametrize("field", sorted(SENT))
def test_each_owners_setting_in_the_config_is_refused_by_name(desk, field):
    reply = _create(desk, config={field: SENT[field]})
    said = tool_text(reply)
    assert reply["isError"] is True and said.startswith(f"{field} is not something a server key sets")
    assert WHY_HELD[field] in said and "Nothing was changed." in said
    assert missions_in(desk["new_session"], desk["ws"]) == []


def test_staffing_is_refused_by_name(desk):
    reply = _create(desk, staffing=[{"agent": "OPS", "does": "lists the free slots"}])
    assert reply["isError"] is True and tool_text(reply).startswith("staffing is not something a server key sets")
    assert missions_in(desk["new_session"], desk["ws"]) == []


def test_the_coordinator_drops_the_owners_settings_and_a_claimed_record_on_a_keys_turn(desk):
    """Behind the handler's refusal: whatever reaches the coordinator on a key's turn, its config keeps none
    of the owner's settings and carries the key's own record. On a person's turn a claimed record is dropped
    too."""
    from core.security.surface import SERVER_KEY, turn_surface
    from services.coordinator_service import CoordinatorService

    sent = {**SENT, STARTED_BY: CLAIMED, "async_planning": True, "category": "hiring"}

    def created(principal):
        s = desk["new_session"]()
        try:
            run = asyncio.run(CoordinatorService().create_mission(db=s, workspace_id=UUID(desk["ws"]), goal=GOAL,
                                                                  created_by=principal, config=dict(sent)))
            return dict(run.config)
        finally:
            s.rollback()
            s.close()

    with turn_surface(SERVER_KEY, WRITES, key=desk["principal"]):
        keys = created(desk["principal"])
    owners = created(OWNER)
    assert set(SENT).isdisjoint(keys) and keys["category"] == "hiring"
    assert keys[STARTED_BY] == {"kind": "api_key", "id": desk["principal"]}
    assert STARTED_BY not in owners and PLAN_BY_A_KEY not in owners and owners["auto_approve"] is True


def test_the_countdown_leaves_a_keys_plan_waiting(desk):
    from services.coordinator_service import CoordinatorService

    past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    keys = seed_mission(desk["new_session"], desk["ws"], "awaiting_approval", card_seq=101, config={
        "approval_deadline_at": past, PLAN_BY_A_KEY: {"kind": "api_key", "id": desk["principal"]}})
    owners = seed_mission(desk["new_session"], desk["ws"], "awaiting_approval", card_seq=102,
                          config={"approval_deadline_at": past})
    service = CoordinatorService()
    service._queue_initial_tasks = lambda *a, **k: 0
    s = desk["new_session"]()
    try:
        assert service.check_approval_countdowns(s, UUID(desk["ws"])) == 1
        s.commit()
    finally:
        s.close()
    assert mission_row(desk["new_session"], keys).state == "awaiting_approval"
    assert mission_row(desk["new_session"], owners).state == "running"


def test_an_agent_with_no_person_behind_it_cannot_approve_a_keys_plan(desk):
    from modules.tools.discovery.handlers_missions import approve_mission

    run = seed_mission(desk["new_session"], desk["ws"], "awaiting_approval",
                       config={PLAN_BY_A_KEY: {"kind": "api_key", "id": desk["principal"]}})
    s = desk["new_session"]()
    try:
        out = asyncio.run(approve_mission(s, UUID(desk["ws"]), {"mission_id": run}))
    finally:
        s.close()
    assert out == {"success": False, "error": A_PERSON_APPROVES}
    assert mission_row(desk["new_session"], run).state == "awaiting_approval"


def test_a_key_never_approves_a_plan(desk):
    run = seed_mission(desk["new_session"], desk["ws"], "awaiting_approval")
    from services.mcp_server.caller import UNKNOWN_TOOL

    for name in ("platform_approve_mission", "platform_reject_mission"):
        # Offered to no key: by its own name the route has no such tool, and run_action refuses it.
        by_name = call_tool(desk["client"], desk["key"], name, {"mission_id": run})
        assert (by_name["isError"], tool_text(by_name)) == (True, UNKNOWN_TOOL), name
        via_run = call_tool(desk["client"], desk["key"], "run_action", {"action": name, "params": {"mission_id": run}})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name
    assert mission_row(desk["new_session"], run).state == "awaiting_approval"


def test_a_key_holding_missions_read_alone_is_offered_and_runs_none_of_the_writes(desk):
    reader = mint_server_key(desk["new_session"], desk["ws"], READS)["key"]
    run = seed_mission(desk["new_session"], desk["ws"], "running")
    listed = {tool["name"] for tool in list_tools(desk["client"], reader, list_all=True)}
    assert listed and not listed & set(WRITE_ACTIONS)
    for name in WRITE_ACTIONS:
        params = {"goal": GOAL} if name == "platform_create_mission" else {"mission_id": run}
        if name == "platform_update_mission_plan":
            params = {**params, "task_edits": [{"sequence_number": 1, "title": "x"}]}
        for reply in (call_tool(desk["client"], reader, name, params),
                      call_tool(desk["client"], reader, "run_action", {"action": name, "params": params})):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name
    assert [mission.state for mission in missions_in(desk["new_session"], desk["ws"])] == ["running"]


def test_a_step_of_a_keys_mission_is_told_its_goal_as_the_keys_request():
    from modules.coordination.dispatcher import MissionDispatcher
    from services.mission_key_record import as_the_missions_record

    step = NS(id="t-1", title="Draft the offer", description="Draft it", input_context={},
              verification_criteria=None)
    prompt = MissionDispatcher.build_task_prompt(step, goal=GOAL)
    keys = as_the_missions_record(prompt, NS(config={STARTED_BY: {"kind": "api_key", "id": "sdk:1"}}))
    assert KEYS_GOAL_WORDS in keys and OWNERS_GOAL_WORDS not in keys and GOAL in keys
    assert as_the_missions_record(prompt, NS(config={})) == prompt and OWNERS_GOAL_WORDS in prompt


def test_a_config_past_its_bound_is_refused_and_creates_nothing(desk):
    reply = _create(desk, config={"category": "x" * MAX_CONFIG_CHARS})
    assert reply["isError"] is True
    assert TOO_LONG.format(field="config", limit=MAX_CONFIG_CHARS) in tool_text(reply)
    assert missions_in(desk["new_session"], desk["ws"]) == []


def test_a_persons_waiting_mission_never_refuses_a_keys_create_nor_shows_in_its_answer(desk):
    """Every word of "mission" is a common one, so its overlap with any goal is whole."""
    persons = seed_mission(desk["new_session"], desk["ws"], "awaiting_approval", card_seq=101)
    reply = _create(desk, goal="mission")
    said = tool_text(reply)
    assert reply["isError"] is False, said
    assert persons not in said and "#0101" not in said and "head chef" not in said.lower()
    assert len(missions_in(desk["new_session"], desk["ws"])) == 2


def test_a_keys_own_waiting_mission_refuses_a_copy_naming_it_by_its_id(desk):
    _, first = _created(desk)
    reply = _create(desk)
    said = tool_text(reply)
    assert reply["isError"] is True and str(first.id) in said and "#" not in said
    assert [mission.id for mission in missions_in(desk["new_session"], desk["ws"])] == [first.id]
