"""A mission plan edit lands on the step it names, or says why nothing changed.

``plan_edits.reads_the_plan_edits`` read a step by its card's number, its place, its id or its
title, and:
- a step named by the temp_id the plan gave it was "No step t2", though the coordinator reads it;
- an edit by the plan's own task_index went on as it is, and the coordinator never read
  task_index: "plan updated", with no step changed. One past the plan's steps went on too;
- an edit with a task_index beside a task_id the mission doesn't have went on unchecked;
- a call whose edits named a step and changed no field answered as the handler did;
- a pinned_agent_id was handed to the coordinator, which stored it with no check;
- "each step waits for my check" was switched on before the edits ran, and stayed on when
  they were refused.

An edit that only clears a step's pin (pinned_agent_id sent as null) is a change: the coordinator
clears the pin on a plan awaiting approval, and a started mission's step keeps its agent, saying so.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.models.orchestration_enums import RunState
from tests.test_f245_cancel_stops_a_mission import _mission

UNKNOWN_STEP = "4b6110f2-e25f-4638-a28a-77e8006d9a93"


@pytest.fixture
def plan(db_session, seed_workspace):
    from services.ticket_numbers import ticket_number

    ws = UUID(seed_workspace())
    run, _card, steps = _mission(db_session, ws, state=RunState.AWAITING_APPROVAL)
    ordered = sorted(steps.values(), key=lambda pair: pair[0].sequence_number)
    run.plan = {"tasks": [{"temp_id": f"t{task.sequence_number}", "sequence_number": task.sequence_number,
                           "title": task.title} for task, _ in ordered]}
    db_session.flush()
    return NS(db=db_session, ws=ws, run=run, steps=[task for task, _ in ordered],
              numbers=[ticket_number(db_session, step_card) for _, step_card in ordered])


def _edit(plan, answer=None, **params):
    """The decorator over a handler that records what reached it and answers ``answer``."""
    from modules.tools.discovery.plan_edits import reads_the_plan_edits

    reached = []

    async def handler(db, workspace_id, params):
        reached.append(params)
        return answer or {"success": True, "mission_id": params["mission_id"], "message": "plan updated"}

    out = asyncio.run(reads_the_plan_edits(handler)(plan.db, plan.ws, {"mission_id": str(plan.run.id), **params}))
    return out, reached


def test_a_step_named_by_its_temp_id_is_that_step(plan):
    out, reached = _edit(plan, task_edits=[{"temp_id": "t2", "title": "Email the cafés"}])

    assert out["success"] is True
    assert reached[0]["task_edits"] == [{"task_id": str(plan.steps[1].id), "title": "Email the cafés"}]


def test_an_index_past_the_plans_steps_is_refused(plan):
    out, reached = _edit(plan, task_edits=[{"task_index": 9, "title": "Email the cafés"}])

    assert out["success"] is False and "task_index 9" in out["error"] and reached == []


def test_an_index_beside_a_step_id_the_mission_lacks_is_refused(plan):
    out, reached = _edit(plan, task_edits=[{"task_index": 0, "task_id": UNKNOWN_STEP, "title": "Email the cafés"}])

    assert out["success"] is False and "No step" in out["error"] and reached == []


def test_a_call_whose_edits_change_no_field_is_refused(plan):
    from modules.tools.discovery.plan_edits import NOTHING_TO_CHANGE

    out, reached = _edit(plan, task_edits=[{"task_id": plan.numbers[0]}])

    assert out == {"success": False, "error": NOTHING_TO_CHANGE} and reached == []


def test_a_pinned_agent_id_is_read_as_the_agent_id_the_coordinator_checks(plan):
    from services.coordinator_service import _pin_the_named_agent

    out, reached = _edit(plan, task_edits=[{"task_index": 0, "pinned_agent_id": 99999}])

    assert out["success"] is True and reached[0]["task_edits"] == [{"task_index": 0, "agent_id": 99999}]
    with pytest.raises(ValueError, match="No active agent with id 99999"):
        _pin_the_named_agent(reached[0]["task_edits"][0], [])


def test_a_refused_edit_leaves_each_steps_check_off(plan):
    refused = {"success": False, "error": "Mission is in 'running' state, expected 'awaiting_approval'"}

    out, _ = _edit(plan, answer=refused, task_edits=[{"task_id": plan.numbers[0], "title": "Draft it",
                                                      "add_approval_gate": True}])

    plan.db.refresh(plan.run)
    assert out == refused and "check_each_step" not in (plan.run.config or {})


def test_the_coordinator_reads_an_edit_by_the_plans_task_index():
    from services.coordinator_service import apply_plan_task_edits

    rows = [NS(id=f"id-{n}", sequence_number=n, agent_role="generalist", title="t", description="d") for n in (1, 2)]
    plan = {"tasks": [{"temp_id": f"t{row.sequence_number}", "sequence_number": row.sequence_number, "title": "t"}
                      for row in rows]}

    new_plan, changed = apply_plan_task_edits(rows, plan, [{"task_index": 1, "title": "Email the cafés"}])

    assert changed == 1 and rows[1].title == "Email the cafés" and new_plan["tasks"][1]["title"] == "Email the cafés"


def test_an_edit_that_only_clears_a_pin_reaches_the_coordinator(plan):
    out, reached = _edit(plan, task_edits=[{"task_id": plan.numbers[0], "pinned_agent_id": None},
                                           {"task_index": 1, "pinned_agent_id": None}])

    assert out["success"] is True
    assert reached[0]["task_edits"] == [{"task_id": str(plan.steps[0].id), "pinned_agent_id": None},
                                        {"task_index": 1, "pinned_agent_id": None}]


def test_the_coordinator_clears_a_pin_an_edit_sends_as_null():
    from services.coordinator_service import apply_plan_task_edits

    row = NS(id="id-1", sequence_number=1, agent_role="Writer", title="t", description="d",
             input_context={"pinned_agent_id": 7})

    _plan, changed = apply_plan_task_edits([row], {"tasks": [{"temp_id": "t1", "sequence_number": 1, "title": "t"}]},
                                           [{"task_index": 0, "pinned_agent_id": None}])

    assert changed == 1 and row.input_context == {}


def test_a_started_missions_step_keeps_its_pin_and_says_so(db_session, seed_workspace):
    from modules.tools.discovery.step_brief_edits import AGENT_KEPT
    from services.ticket_numbers import ticket_number

    ws = UUID(seed_workspace())
    run, _card, steps = _mission(db_session, ws, state=RunState.RUNNING)    # step 1 pending, step 2 queued
    _step, step_card = sorted(steps.values(), key=lambda pair: pair[0].sequence_number)[1]
    started = NS(db=db_session, ws=ws, run=run)

    out, reached = _edit(started, task_edits=[{"task_id": ticket_number(db_session, step_card),
                                               "pinned_agent_id": None}])

    assert out["success"] is False and reached == []
    assert AGENT_KEPT.format(label="Step 2").removeprefix("Step 2") in out["error"]
