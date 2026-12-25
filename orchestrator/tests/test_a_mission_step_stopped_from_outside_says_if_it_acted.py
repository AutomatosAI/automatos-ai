"""A Mission step that hits its time limit after it changed something is not run again from its beginning.

A run that its time limit stops, or that ends with an error the agent factory lets through, gives no result of its own,
so nothing said what it had already done: the step went back to the queue and could send the same email twice. What it
had called is now read from the calls it made, the one still under way included.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from core.llm.credit import OUT_OF_CREDIT_TEXT
from core.models.orchestration_enums import TaskState
from modules.coordination.dispatcher import MissionDispatcher
from services.budgets.errors import BUDGET_EXCEEDED_CODE
from services.budgets.stopped_work import OUTCOME_UNKNOWN, noted, noting_calls
from services.coordinator_service import CoordinatorService
from services.mission_step_acted import says_if_it_acted
from tests.test_a_mission_step_that_acted_is_not_run_again import step  # noqa: F401 -- a fixture

CREATE, LIST = "platform_create_task", "platform_list_agents"
TIME_LIMIT = 0.2
LONGER = 30
SENTENCE = "This workspace's daily spending limit of $1.00 is reached."


def _run(run):
    """The step's result, through the coordinator, with ``run`` in place of the agent's own run."""
    async def _execute(**_kwargs):
        with noting_calls():   # as the agent factory does around every run
            return await run()

    prepared = {"factory": NS(execute_with_prompt=_execute), "agent_id": 7, "prompt": "Order the beans.",
                "task": NS(id=uuid4(), run_id=None), "attachment_ids": [],
                "mode_caps": {"max_tool_iterations": 5, "timeout_seconds": TIME_LIMIT}}
    return asyncio.run(CoordinatorService()._task_io(prepared))


async def _calls(action, answer):
    async def _tool(_name, _args):
        return answer

    await noted(_tool)("platform_execute", {"action": action})


def _then_outlasts_the_limit(action, answer):
    async def _work():
        await _calls(action, answer)
        await asyncio.sleep(LONGER)

    return _work


@pytest.mark.parametrize("action, answer, acted", [
    (CREATE, {"success": True}, True),
    (CREATE, {}, True),                    # it did not say whether it worked: it may have
    (CREATE, {"success": False}, False),   # refused: nothing changed
    (CREATE, {"success": False, OUTCOME_UNKNOWN: True}, True),   # it failed, perhaps after some of its work
    (LIST, {"success": True}, False),
])
def test_a_step_that_hits_its_time_limit_says_whether_it_had_acted(action, answer, acted):
    result = _run(_then_outlasts_the_limit(action, answer))

    assert (result["status"], result["stopped_part_way"]) == ("error", acted)
    assert f"Execution timed out after {TIME_LIMIT}s" in result["error"]
    assert (CREATE in result["error"]) is acted   # the person reads what was already done


def test_a_call_still_under_way_at_the_time_limit_counts_as_done():
    async def _slow(_name, _args):
        await asyncio.sleep(LONGER)

    result = _run(lambda: noted(_slow)("platform_execute", {"action": CREATE}))
    assert (result["status"], result["stopped_part_way"]) == ("error", True)


@pytest.mark.parametrize("action, acted", [(CREATE, True), (LIST, False)])
def test_a_step_that_ends_with_an_error_says_whether_it_had_acted(action, acted):
    async def _work():
        await _calls(action, {"success": True})
        raise RuntimeError("the connection was lost")

    result = _run(_work)
    assert (result["status"], result["stopped_part_way"]) == ("error", acted)
    assert result["error"].endswith("the connection was lost")


@pytest.mark.parametrize("given", [
    {"status": "success", "result": "Two bags ordered."},
    {"status": "cancelled", "error": "The mission was cancelled while this step ran."},
    {"status": "error", "error": "no answer", "stopped_part_way": False},   # the run said so itself
])
def test_any_other_result_is_passed_on_as_it_is(given):
    async def _work():
        await _calls(CREATE, {"success": True})
        return given

    assert asyncio.run(says_if_it_acted(_work())) == given


@pytest.mark.parametrize("given", [
    {"status": "error", "error": SENTENCE, "error_code": BUDGET_EXCEEDED_CODE},
    {"status": "error", "error": OUT_OF_CREDIT_TEXT},
])
def test_a_run_that_money_stopped_is_marked_and_keeps_its_sentence(given):
    async def _work():
        await _calls(CREATE, {"success": True})
        return given

    assert asyncio.run(says_if_it_acted(_work())) == {**given, "stopped_part_way": True}


@pytest.mark.parametrize("action, state", [(CREATE, TaskState.FAILED.value), (LIST, TaskState.QUEUED.value)])
def test_only_a_step_that_had_changed_nothing_is_queued_again(db_session, step, action, state):  # noqa: F811
    MissionDispatcher.record_task_completion(
        db_session, step, _run(_then_outlasts_the_limit(action, {"success": True})))
    db_session.flush()

    assert (step.state, step.attempt_number) == (state, 1)
