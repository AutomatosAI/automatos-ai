"""PRD-307 Wave 1 (§10.3 item 8): a Mission's check that the spending limit refuses is not a verdict.

* A step whose check was refused is never verified: it goes back to waiting for its check, the Mission pauses with the
  reason, and once the limit allows it the check runs, and only the check: the step's work is not done again.
* A finished Mission whose last check (its steps against each other) was refused is not complete. It pauses, and the
  check runs before it completes.
* A check that fails for any other reason still never blocks a Mission.

Through the real reconciler, coordinator and verifier on the real schema, with only the model stood in for.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from config import Config
from core.models.orchestration_enums import RunState, StopReason, TaskState
from modules.coordination import limit_pause, verification
from modules.coordination.reconciler import MissionReconciler
from services.budgets.errors import BudgetExceededError
from tests import helpers_prd307 as h
from tests.test_f247_a_mission_out_of_credit_pauses_and_resumes import mission  # noqa: F401 — a fixture

SENTENCE = "This workspace's daily spending limit of $1.00 is reached."
WORK = ("The unpaid invoices add up to 1,240 euros across six customers. The largest is 480 euros, due on 3 October. "
        "Two are more than thirty days late, and the other four are due this month.")
GOOD = json.dumps({"relevance": 1.0, "completeness": 1.0, "accuracy": 1.0, "format_compliance": 1.0,
                   "confidence": 1.0, "reasoning": "It answers the brief.", "passed": True, "score": 1.0,
                   "issues": []})


@pytest.fixture
def judge(monkeypatch):
    """The checking model: it raises ``stop`` while there is one, and otherwise says the work is good."""
    asked = NS(stop=None, calls=0)

    class _Judge:
        async def generate_response(self, _messages):
            asked.calls += 1
            if asked.stop is not None:
                raise asked.stop
            return NS(content=GOOD, usage={"total_tokens": 10})

    monkeypatch.setattr(verification, "create_llm_manager", lambda **_kwargs: _Judge())
    h.start_again()
    yield asked
    h.start_again()


def _finished(mission, *states):  # noqa: F811 — a fixture's value
    for step, state in zip(mission.steps, states):
        step.state, step.output = state.value, WORK
    mission.db.flush()


def _reconcile(mission):  # noqa: F811
    return asyncio.run(MissionReconciler.reconcile(mission.db, mission.run))


def _stands(run):
    return run.state, run.stop_reason, run.stop_detail


HELD = (RunState.PAUSED.value, StopReason.SPENDING_LIMIT.value, SENTENCE)


def test_a_refused_check_verifies_nothing_and_runs_again_without_the_steps_work(mission, judge):  # noqa: F811
    _finished(mission, TaskState.COMPLETED, TaskState.VERIFIED)
    step, judge.stop = mission.steps[0], BudgetExceededError(SENTENCE)

    result = _reconcile(mission)

    assert (result.tasks_verified, result.error, judge.calls) == (0, None, 1), "asked once, never retried"
    assert (step.state, step.output, step.attempt_number) == (TaskState.COMPLETED.value, WORK, 0)
    assert "review_feedback" not in (step.output_metadata or {})
    assert _stands(mission.run) == HELD

    judge.stop = None
    asyncio.run(limit_pause.resume_after_limit(mission.db))
    assert mission.run.state == RunState.RUNNING.value
    result = _reconcile(mission)
    assert (result.tasks_verified, judge.calls) == (1, 2)
    assert (step.state, step.output, step.attempt_number) == (TaskState.VERIFIED.value, WORK, 0)
    assert mission.run.state == RunState.VERIFYING.value


def test_the_steps_after_a_refused_check_wait_too(mission, judge):  # noqa: F811
    _finished(mission, TaskState.COMPLETED, TaskState.COMPLETED)
    judge.stop = BudgetExceededError(SENTENCE)
    _reconcile(mission)
    assert judge.calls == 1 and {step.state for step in mission.steps} == {TaskState.COMPLETED.value}


def test_a_check_that_fails_for_another_reason_still_blocks_nothing(mission, judge):  # noqa: F811
    _finished(mission, TaskState.COMPLETED, TaskState.VERIFIED)
    judge.stop = RuntimeError("upstream connect error")
    _reconcile(mission)
    assert mission.steps[0].state == TaskState.VERIFIED.value


def test_a_mission_is_not_complete_until_its_last_check_ran(mission, judge, monkeypatch):  # noqa: F811
    import services.coordinator_service as coordinator

    async def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(coordinator, "_dispatch_mission_event", nothing)
    monkeypatch.setattr(coordinator, "_store_mission_memory_safe", nothing)
    monkeypatch.setattr(Config, "COORDINATOR_CONSISTENCY_CHECK", True)
    _finished(mission, TaskState.VERIFIED, TaskState.VERIFIED)
    mission.run.state, judge.stop = RunState.VERIFYING.value, BudgetExceededError(SENTENCE)
    mission.db.flush()
    service = coordinator.CoordinatorService()

    asyncio.run(service._complete_verified_run(mission.db, mission.run))
    assert _stands(mission.run) == HELD and judge.calls == 1

    judge.stop = None
    asyncio.run(limit_pause.resume_after_limit(mission.db))
    _reconcile(mission)
    assert mission.run.state == RunState.VERIFYING.value
    asyncio.run(service._complete_verified_run(mission.db, mission.run))
    assert mission.run.state == RunState.COMPLETED.value and judge.calls == 2
    assert mission.run.output_summary["consistency"]["passed"] is True
