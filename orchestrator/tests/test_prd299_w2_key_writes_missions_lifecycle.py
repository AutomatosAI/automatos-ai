"""PRD-299 Wave 2 (Missions): what a server key holding missions:write does to a Mission that exists.

Through POST /api/v1/mcp, with real keys:

- a key pauses and cancels a Mission of its workspace, and resumes one it may: each change is recorded as
  the key's (``actor_type`` ``api_key``, its principal), never as a person's;
- a key resumes only a paused Mission, and never past what waits for a person: the plan's approval, a step's
  question, a budget only the owner raises;
- a plan a key changes, or has replanned, waits for a person's approval again, even one a person approved
  and that runs; the replan's planner runs as the workspace's own, and the key's notes are its own;
- a step edit holds only the keys a key's edit may hold (a pin of an agent never), and whatever the handler
  changes in the plan makes it the key's;
- a plan edit or a replan never takes a paused Mission out of its wait for a person;
- what the workspace's memory keeps of a key's Mission says a key asked for it;
- a key is told a plain sentence when a Mission tool fails, never what failed;
- staffing is never a key's to set on a replan;
- another workspace's Mission answers as not found and is never changed;
- a widget's turn keeps every refusal it had.

How a key starts a Mission is in tests/test_prd299_w2_key_writes_missions.py.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from core.services.ticket_reasons import WAITING_FOR_YOUR_CHECK
from modules.coordination.owner_checks import WAITING_KEY
from modules.tools.discovery.mission_key_writes import (
    BUDGET_WAITS,
    NOT_AN_EDIT_KEY,
    NOT_NOW,
    ONLY_PAUSED,
    PLAN_WAITS,
    QUESTION_WAITS,
    STEP_WAITS,
    WAITS_AGAIN,
)
from modules.tools.discovery.plan_edits import NOTHING_TO_CHANGE
from services.mission_key_record import KEYS_MISSION_MEMORY, PLAN_BY_A_KEY, STARTED_BY
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_text
from tests.helpers_prd299_w2_missions import (
    TABLES,
    WRITES,
    events_of,
    mission_row,
    principal_of,
    seed_mission,
    stand_in_for_the_coordinator,
    step_contexts,
    step_ids,
    steps_of,
)

NO_MARK = (False, False)
DONE_AND_NEXT = (("Draft the offer", "verified", None), ("Agree the salary", "pending", None))
RUNNING_AND_NEXT = (("Draft the offer", "running", None), ("Agree the salary", "pending", None))
FAILED_AT_TWO = (("Draft the offer", "verified", None), ("Agree the salary", "failed", None))
ASKED = (("Draft the offer", "verified", None),
         ("Agree the salary", "stalled", {"clarification_pending": {"ask_id": 7, "question": "Is it 51k?"}}))
NEW_TITLE = "Agree the salary and the start date"
NOTES = "Per your instruction, try again with a lower offer."
PENDING_TWO = (("Draft the offer", "pending", None), ("Agree the salary", "pending", None))
COUNTDOWN = {"approval_deadline_at": "2026-12-11T09:00:00+00:00", "approval_countdown_seconds": 30}
CHECKED = (("Draft the offer", "verifying", {WAITING_KEY: True}), ("Agree the salary", "pending", None))
# What a paused Mission waits on a person for: its steps, its columns, and the sentence a key is told.
WAITS_ON_A_PERSON = {
    "a_steps_check": (CHECKED, {"stop_detail": f"{WAITING_FOR_YOUR_CHECK}#0101.1"}, STEP_WAITS),
    "a_question": (ASKED, {}, QUESTION_WAITS),
    "its_budget": (DONE_AND_NEXT, {"config": {"cost_ceiling": 1.0}, "tokens_used": 1_000_000}, BUDGET_WAITS),
}
DETAIL = "the store said no at row 42"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def desk(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-w2-missions"), make_workspace(new_session, "prd299-w2-other")
    key = mint_server_key(new_session, ws, WRITES)
    planner = stand_in_for_the_coordinator(monkeypatch)
    yield {"ws": ws, "other": other, "key": key["key"], "principal": principal_of(key),
           "client": route_client(monkeypatch), "new_session": new_session, "planner": planner}
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(desk, name, run, **arguments):
    return call_tool(desk["client"], desk["key"], name, {"mission_id": run, **arguments})


def _done(desk, name, run, **arguments):
    reply = _call(desk, name, run, **arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_text(reply)


def _the_keys_alone(desk, run):
    """Every event the call wrote as the key's, and none as a person's."""
    events = events_of(desk["new_session"], run)
    assert not [event for event in events if event[2] == desk["principal"] and event[1] != "api_key"]
    return {event[0] for event in events if event[1:] == ("api_key", desk["principal"])}


def _seed(desk, state, steps=(), ws=None, **columns):
    return seed_mission(desk["new_session"], ws or desk["ws"], state, steps=steps, **columns)


def test_a_key_pauses_a_running_mission_as_its_own_change(desk):
    run = _seed(desk, "running", DONE_AND_NEXT)
    _done(desk, "platform_pause_mission", run)
    assert mission_row(desk["new_session"], run).state == "paused"
    assert "run_paused" in _the_keys_alone(desk, run)


def test_a_key_cancels_a_mission_and_its_open_steps_as_its_own_change(desk):
    run = _seed(desk, "running", DONE_AND_NEXT)
    _done(desk, "platform_cancel_mission", run)
    assert mission_row(desk["new_session"], run).state == "cancelled"
    assert steps_of(desk["new_session"], run) == [("Draft the offer", "verified"), ("Agree the salary", "skipped")]
    assert "run_cancelled" in _the_keys_alone(desk, run)


def test_a_key_resumes_a_paused_mission_as_its_own_change(desk):
    run = _seed(desk, "paused", DONE_AND_NEXT)
    _done(desk, "platform_resume_mission", run)
    assert mission_row(desk["new_session"], run).state == "running"
    assert "run_resumed" in _the_keys_alone(desk, run)


@pytest.mark.parametrize("state,steps,columns,said", [
    ("awaiting_approval", DONE_AND_NEXT, {}, PLAN_WAITS),
    ("failed", FAILED_AT_TWO, {}, ONLY_PAUSED.format(state="failed")),
    ("paused", ASKED, {}, QUESTION_WAITS),
    ("paused", DONE_AND_NEXT, {"config": {"cost_ceiling": 1.0}, "tokens_used": 1_000_000}, BUDGET_WAITS),
], ids=["plan_waits", "not_paused", "question_waits", "budget_waits"])
def test_a_key_never_resumes_past_what_waits_for_a_person(desk, state, steps, columns, said):
    run = _seed(desk, state, steps, **columns)
    reply = _call(desk, "platform_resume_mission", run)
    assert reply["isError"] is True and said in tool_text(reply)
    assert mission_row(desk["new_session"], run).state == state


def test_a_key_changing_a_waiting_plan_takes_the_countdown_off(desk):
    run = _seed(desk, "awaiting_approval", (("Draft the offer", "pending", None), ("Agree the salary", "pending", None)),
                config={"approval_deadline_at": "2026-12-11T09:00:00+00:00", "approval_countdown_seconds": 30})
    edit = {"task_id": step_ids(desk["new_session"], run)[1], "title": NEW_TITLE}
    said = _done(desk, "platform_update_mission_plan", run, task_edits=[edit])
    mission = mission_row(desk["new_session"], run)
    assert mission.state == "awaiting_approval" and WAITS_AGAIN.strip() in said
    assert (mission.config[PLAN_BY_A_KEY]["kind"], mission.config[PLAN_BY_A_KEY]["change"]) == \
        ("api_key", "plan_updated")
    assert {"approval_deadline_at", "approval_countdown_seconds"}.isdisjoint(mission.config)
    assert steps_of(desk["new_session"], run)[1][0] == NEW_TITLE


def test_a_key_changing_an_approved_running_plan_sends_it_back_to_a_person(desk):
    run = _seed(desk, "running", RUNNING_AND_NEXT)
    edit = {"task_id": step_ids(desk["new_session"], run)[1], "title": NEW_TITLE}
    said = _done(desk, "platform_update_mission_plan", run, task_edits=[edit])
    mission = mission_row(desk["new_session"], run)
    assert mission.state == "awaiting_approval" and WAITS_AGAIN.strip() in said
    assert mission.config[PLAN_BY_A_KEY]["change"] == "plan_updated"
    assert steps_of(desk["new_session"], run)[1][0] == NEW_TITLE
    assert "run_plan_ready" in _the_keys_alone(desk, run)
    resumed = _call(desk, "platform_resume_mission", run)
    assert resumed["isError"] is True and PLAN_WAITS in tool_text(resumed)


def test_a_key_changes_no_plan_of_a_finished_mission(desk):
    run = _seed(desk, "completed", (("Draft the offer", "verified", None),))
    edit = {"task_id": step_ids(desk["new_session"], run)[0], "title": NEW_TITLE}
    reply = _call(desk, "platform_update_mission_plan", run, task_edits=[edit])
    assert reply["isError"] is True and NOT_NOW.format(state="completed") in tool_text(reply)
    assert steps_of(desk["new_session"], run) == [("Draft the offer", "verified")]


def test_a_keys_replan_waits_for_a_person_and_its_planner_has_no_mark(desk):
    run = _seed(desk, "failed", FAILED_AT_TWO)
    said = _done(desk, "platform_replan_mission", run, notes=NOTES)
    mission = mission_row(desk["new_session"], run)
    assert mission.state == "awaiting_approval" and WAITS_AGAIN.strip() in said
    assert mission.config[PLAN_BY_A_KEY]["change"] == "replanned"
    [replan] = desk["planner"]
    assert (replan["call"], replan["turn"]) == ("replan", NO_MARK)
    notes = mission.plan["replan_1"]["user_notes"]
    assert notes == replan["user_notes"]
    assert notes.startswith("Notes a server key sent with this replan") and "Per your instruction" not in notes
    assert "run_replanned" in _the_keys_alone(desk, run)


@pytest.mark.parametrize("staffing", [[{"agent": "OPS", "does": "lists the free slots"}], []])
def test_a_key_never_sets_staffing_on_a_replan(desk, staffing):
    run = _seed(desk, "failed", FAILED_AT_TWO)
    reply = _call(desk, "platform_replan_mission", run, staffing=staffing)
    assert reply["isError"] is True and tool_text(reply).startswith("staffing is not something a server key sets")
    assert mission_row(desk["new_session"], run).state == "failed" and desk["planner"] == []


@pytest.mark.parametrize("name,state,steps", [
    ("platform_pause_mission", "running", DONE_AND_NEXT),
    ("platform_cancel_mission", "running", DONE_AND_NEXT),
    ("platform_resume_mission", "paused", DONE_AND_NEXT),
    ("platform_replan_mission", "failed", FAILED_AT_TWO),
    ("platform_update_mission_plan", "awaiting_approval", DONE_AND_NEXT),
])
def test_another_workspaces_mission_is_not_found_and_never_changed(desk, name, state, steps):
    elsewhere = _seed(desk, state, steps, ws=desk["other"])
    edit = {"task_id": step_ids(desk["new_session"], elsewhere)[1], "title": NEW_TITLE}
    reply = _call(desk, name, elsewhere, task_edits=[edit]) if name == "platform_update_mission_plan" else \
        _call(desk, name, elsewhere)
    assert reply["isError"] is True and "not found" in tool_text(reply)
    assert mission_row(desk["new_session"], elsewhere).state == state
    assert steps_of(desk["new_session"], elsewhere) == [(title, step_state) for title, step_state, _ in steps]
    assert events_of(desk["new_session"], elsewhere) == []


def test_a_widget_turn_keeps_every_refusal(desk):
    """Stays as it was: a widget's turn changes no Mission."""
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery import handlers_missions as missions

    runs = {name: _seed(desk, state, steps, card_seq=seq) for seq, (name, state, steps) in enumerate((
        ("pause_mission", "running", DONE_AND_NEXT), ("cancel_mission", "running", DONE_AND_NEXT),
        ("resume_mission", "paused", DONE_AND_NEXT), ("replan_mission", "failed", FAILED_AT_TWO),
        ("update_mission_plan", "awaiting_approval", DONE_AND_NEXT)), start=101)}
    s = desk["new_session"]()
    try:
        with turn_surface(WIDGET, ("chat", "missions:write")):
            for name, run in runs.items():
                params = {"mission_id": run, "task_edits": [{"task_index": 1, "title": NEW_TITLE}]}
                out = asyncio.run(getattr(missions, name)(s, UUID(desk["ws"]), params))
                assert out == {"success": False, "error": missions.WIDGET_CANNOT_CHANGE}, name
    finally:
        s.close()
    states = {name: mission_row(desk["new_session"], run).state for name, run in runs.items()}
    assert states == {"pause_mission": "running", "cancel_mission": "running", "resume_mission": "paused",
                      "replan_mission": "failed", "update_mission_plan": "awaiting_approval"}


@pytest.mark.parametrize("extra,named", [
    ({"pinned_agent_id": 5}, "pinned_agent_id"),
    ({"task_index": 0, "title": NEW_TITLE, "pinned_agent_id": 5}, "task_index"),
], ids=["a_pin_alone", "a_pin_beside_an_index_and_a_title"])
def test_a_step_edit_holding_any_other_key_is_refused_and_changes_nothing(desk, extra, named):
    run = _seed(desk, "awaiting_approval", PENDING_TWO, config=dict(COUNTDOWN))
    edit = {"task_id": step_ids(desk["new_session"], run)[0], **extra}
    reply = _call(desk, "platform_update_mission_plan", run, task_edits=[edit])
    assert reply["isError"] is True and NOT_AN_EDIT_KEY.format(field=named) in tool_text(reply)
    mission = mission_row(desk["new_session"], run)
    assert mission.state == "awaiting_approval" and PLAN_BY_A_KEY not in mission.config
    assert {key: mission.config.get(key) for key in COUNTDOWN} == COUNTDOWN
    assert step_contexts(desk["new_session"], run) == [{}, {}]
    assert steps_of(desk["new_session"], run) == [("Draft the offer", "pending"), ("Agree the salary", "pending")]


def test_an_edit_that_changes_no_field_is_refused_and_the_plan_stays_as_it_was(desk):
    """A title sent empty is no field of a step: the edit is refused before the handler runs (``plan_edits``),
    so no step is written, the plan is not the key's and its countdown stays."""
    run = _seed(desk, "awaiting_approval", PENDING_TWO, config=dict(COUNTDOWN))
    before = steps_of(desk["new_session"], run)
    edit = {"task_id": step_ids(desk["new_session"], run)[1], "title": ""}
    reply = _call(desk, "platform_update_mission_plan", run, task_edits=[edit])
    assert reply["isError"] is True and NOTHING_TO_CHANGE in tool_text(reply)
    mission = mission_row(desk["new_session"], run)
    assert steps_of(desk["new_session"], run) == before
    assert mission.state == "awaiting_approval" and PLAN_BY_A_KEY not in mission.config
    assert {key: mission.config.get(key) for key in COUNTDOWN} == COUNTDOWN


@pytest.mark.parametrize("name", ["platform_update_mission_plan", "platform_replan_mission"])
@pytest.mark.parametrize("reason", list(WAITS_ON_A_PERSON))
def test_a_key_never_takes_a_paused_mission_out_of_its_wait_for_a_person(desk, name, reason):
    steps, columns, said = WAITS_ON_A_PERSON[reason]
    run = _seed(desk, "paused", steps, **columns)
    edits = [{"task_id": step_ids(desk["new_session"], run)[1], "title": NEW_TITLE}]
    reply = _call(desk, name, run, **({"task_edits": edits} if name == "platform_update_mission_plan" else {}))
    assert reply["isError"] is True and said in tool_text(reply)
    mission = mission_row(desk["new_session"], run)
    assert mission.state == "paused" and PLAN_BY_A_KEY not in mission.config
    assert steps_of(desk["new_session"], run) == [(title, state) for title, state, _ in steps]
    assert desk["planner"] == []


def _memory_stand_in(monkeypatch):
    """The workspace's memory store, which CI does not have: what the Mission memory service hands it."""
    import core.services.mission_memory_service as memory

    store = NS(store_long_term_messages=AsyncMock(return_value={}), store_short_term=AsyncMock(return_value="l2"))
    monkeypatch.setattr(memory, "get_unified_memory_service", lambda: store)
    return store


def test_a_keys_mission_is_remembered_as_a_keys_request_and_a_persons_as_before(desk, monkeypatch):
    from services.coordinator_service import _store_mission_memory_safe

    store = _memory_stand_in(monkeypatch)
    keys = _seed(desk, "completed", DONE_AND_NEXT, card_seq=101,
                 config={STARTED_BY: {"kind": "api_key", "id": desk["principal"]}})
    persons = _seed(desk, "completed", DONE_AND_NEXT, card_seq=102)
    s = desk["new_session"]()
    try:
        for run in (keys, persons):  # as a Mission's completion stores it
            asyncio.run(_store_mission_memory_safe(s, UUID(run), outcome="completed"))
    finally:
        s.close()
    keys_l3, persons_l3 = [call.kwargs for call in store.store_long_term_messages.call_args_list]
    keys_l2, persons_l2 = [call.kwargs for call in store.store_short_term.call_args_list]
    assert keys_l3["metadata"]["written_by"] == keys_l2["metadata"]["written_by"] == desk["principal"]
    assert keys_l3["messages"][0]["content"].startswith(f"{KEYS_MISSION_MEMORY}Mission: Hire the new head chef")
    assert keys_l2["content"].startswith(f"{KEYS_MISSION_MEMORY}Mission completed: ")
    assert "written_by" not in persons_l3["metadata"] and "written_by" not in persons_l2["metadata"]
    assert persons_l3["messages"][0]["content"].startswith("Mission: Hire the new head chef")
    assert persons_l2["content"].startswith("Mission completed: ")


def test_a_failed_or_retried_step_of_a_keys_mission_is_remembered_as_a_keys_request(desk, monkeypatch):
    from core.models.orchestration import OrchestrationTask
    from core.services.mission_memory_service import MissionMemoryService

    store = _memory_stand_in(monkeypatch)
    run = _seed(desk, "failed", FAILED_AT_TWO, config={STARTED_BY: {"kind": "api_key", "id": desk["principal"]}})
    s = desk["new_session"]()
    try:
        step = s.query(OrchestrationTask).filter(OrchestrationTask.run_id == UUID(run),
                                                 OrchestrationTask.state == "failed").one()
        step.attempt_number = 1
        asyncio.run(MissionMemoryService(db=s).store_task_failure(task=step))
        asyncio.run(MissionMemoryService(db=s).store_retry_recovery(task=step))
    finally:
        s.rollback()
        s.close()
    long_term = store.store_long_term_messages.call_args.kwargs
    short_term = [call.kwargs for call in store.store_short_term.call_args_list]
    assert long_term["metadata"]["written_by"] == desk["principal"]
    assert long_term["messages"][0]["content"].startswith(f"{KEYS_MISSION_MEMORY}Task failed: ")
    assert len(short_term) == 2
    assert all(kept["metadata"]["written_by"] == desk["principal"] and kept["content"].startswith(KEYS_MISSION_MEMORY)
               for kept in short_term)


PAUSE_FAILED = "Failed to pause mission."


def test_a_key_is_told_a_plain_sentence_when_a_mission_tool_fails(desk, monkeypatch):
    """The handler's own fixed sentence, as a person's call (here no turn at all) is answered it."""
    from modules.tools.discovery.handlers_missions import pause_mission
    from services.coordinator_service import CoordinatorService

    def _fails(*args, **kwargs):
        raise RuntimeError(DETAIL)

    monkeypatch.setattr(CoordinatorService, "pause_mission", _fails)
    run = _seed(desk, "running", DONE_AND_NEXT)
    reply = _call(desk, "platform_pause_mission", run)
    assert reply["isError"] is True and PAUSE_FAILED in tool_text(reply) and DETAIL not in tool_text(reply)
    s = desk["new_session"]()
    try:
        out = asyncio.run(pause_mission(s, UUID(desk["ws"]), {"mission_id": run}))
    finally:
        s.close()
    assert out == {"success": False, "error": PAUSE_FAILED}
    assert mission_row(desk["new_session"], run).state == "running"
