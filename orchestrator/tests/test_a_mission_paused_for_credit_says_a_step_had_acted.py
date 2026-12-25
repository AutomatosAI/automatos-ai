"""A Mission paused because the AI credit ran out says when Resume would repeat what a step had already done.

Its card said that nothing is lost and that Resume carries on. A step that had already made changes runs from its
beginning, so the card now says so, whichever of the Mission's steps stopped first. A Mission its spending limit
had paused, to resume by itself, waits for a person once such a step stops too.
"""
from __future__ import annotations

import asyncio

import pytest

from core.models.orchestration_enums import RunState, TaskState
from modules.coordination.credit_pause import PAUSED_TEXT, REPEATS_ON_RESUME
from modules.coordination.dispatcher import MissionDispatcher
from modules.coordination.limit_pause import resume_after_limit
from services.budgets.errors import BUDGET_EXCEEDED_CODE
from services.budgets.stopped_work import CALLS_KEY
from tests import helpers_prd307 as limits
from tests.test_f247_a_mission_out_of_credit_pauses_and_resumes import OPENROUTER_402, mission  # noqa: F401 -- a fixture

REPEATS = f"{PAUSED_TEXT} {REPEATS_ON_RESUME}"
AT_THE_LIMIT = {"status": "error", "error": "This workspace's daily spending limit of $1.00 is reached.",
                "error_code": BUDGET_EXCEEDED_CODE, CALLS_KEY: []}


@pytest.fixture(autouse=True)
def _nothing_known_of_limits():
    limits.start_again()
    yield
    limits.start_again()


def _out_of_credit(mission, step, acted):  # noqa: F811
    MissionDispatcher.record_task_completion(
        mission.db, step, {"status": "error", "error": OPENROUTER_402, "stopped_part_way": acted})
    mission.db.flush()


@pytest.mark.parametrize("acted, says", [(True, REPEATS), (False, PAUSED_TEXT)])
def test_the_pause_says_resume_repeats_a_step_that_had_acted(mission, acted, says):  # noqa: F811
    step = mission.steps[0]
    _out_of_credit(mission, step, acted)

    assert (step.state, step.attempt_number) == (TaskState.QUEUED.value, 0)
    assert (mission.run.state, mission.run.stop_reason) == (RunState.PAUSED.value, "out_of_credit")
    assert (mission.run.stop_detail, mission.card.blocked_reason) == (says, says)


@pytest.mark.parametrize("first_acted, second_acted", [(False, True), (True, False)])
def test_the_pause_says_it_whichever_step_stopped_first(mission, first_acted, second_acted):  # noqa: F811
    first, second = mission.steps
    _out_of_credit(mission, first, first_acted)
    _out_of_credit(mission, second, second_acted)

    assert (first.state, second.state) == (TaskState.QUEUED.value, TaskState.QUEUED.value)
    assert (mission.run.stop_detail, mission.card.blocked_reason) == (REPEATS, REPEATS)


@pytest.mark.parametrize("acted, state, reason, detail", [
    (True, RunState.PAUSED.value, "out_of_credit", REPEATS),
    (False, RunState.RUNNING.value, None, None),   # nothing would be repeated: it still resumes by itself
])
def test_a_mission_the_limit_paused_first_waits_for_a_person_when_a_step_had_acted(
        mission, acted, state, reason, detail):  # noqa: F811
    first, second = mission.steps
    MissionDispatcher.record_task_completion(mission.db, first, AT_THE_LIMIT)
    mission.db.flush()
    assert (mission.run.state, mission.run.stop_reason) == (RunState.PAUSED.value, "spending_limit")

    _out_of_credit(mission, second, acted)
    if acted:
        assert mission.card.blocked_reason == REPEATS
    limits.limit_on(mission.db, mission.run.workspace_id, daily=5)
    asyncio.run(resume_after_limit(mission.db))   # the limit allows work again

    assert (mission.run.state, mission.run.stop_reason, mission.run.stop_detail) == (state, reason, detail)
