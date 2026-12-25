"""A mission's step never sticks for good.

* A step that stalled with its attempts spent could not be failed (the state change was not allowed), so it stayed
  ``stalled`` and its mission said "running" for ever. It fails now, and its mission with it.
* A step left in ``stalled``, or in ``verifying`` by an API that stopped in the middle of its check, was never looked
  at again. Both are picked up, also the ones that are in a database from before.
* A verdict that comes back after a person moved the step on does not undo what the person did.

Through the real reconciler on the real schema, with only the model stood in for.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest

from config import Config
from core.models.orchestration_enums import ALLOWED_TASK_TRANSITIONS, ActorType, RunState, TaskState
from modules.coordination import reconciler
from modules.coordination.interrupted_checks import CUT_OFF_KEY
from modules.coordination.owner_checks import WAITING_KEY
from modules.coordination.reconciler import MissionReconciler
from services.orchestration_state import transition_task
from tests.test_f247_a_mission_out_of_credit_pauses_and_resumes import mission  # noqa: F401 — a fixture
from tests.test_prd307_w1_checks_wait_realdb import _finished, _reconcile, judge  # noqa: F401 — a fixture

LONG_AGO = timedelta(hours=2)


@pytest.fixture(autouse=True)
def told(monkeypatch):
    """The owner's "mission failed" notices; memory is left out of it."""
    notices = []

    async def notify(_db, run):
        notices.append(run.id)

    async def nothing(*_args):
        return None

    monkeypatch.setattr(MissionReconciler, "_notify_run_failed", staticmethod(notify))
    monkeypatch.setattr(reconciler, "_store_task_failure_safe", nothing)
    return notices


def _left(mission, step, state, *, since=LONG_AGO, **fields):  # noqa: F811 — a fixture's value
    """``step`` as an API that stopped ``since`` ago left it."""
    step.state = state.value
    for name, value in fields.items():
        setattr(step, name, value)
    step.updated_at = datetime.now(timezone.utc) - since
    mission.db.flush()


def test_a_stalled_step_may_fail():
    assert TaskState.FAILED in ALLOWED_TASK_TRANSITIONS[TaskState.STALLED]


@pytest.mark.parametrize("left_in", [TaskState.RUNNING, TaskState.STALLED])
def test_a_stalled_step_with_its_attempts_spent_fails_and_ends_its_mission(mission, told, left_in):  # noqa: F811
    step, other = mission.steps
    other.state = TaskState.VERIFIED.value
    _left(mission, step, left_in, attempt_number=3)

    result = _reconcile(mission)

    assert result.error is None
    assert (step.state, step.failure_reason_code) == (TaskState.FAILED.value, "max_retries_exhausted")
    assert mission.run.state == RunState.FAILED.value
    assert told == [mission.run.id]


def test_a_step_left_stalled_runs_again_without_waiting(mission):  # noqa: F811
    step, other = mission.steps
    other.state = TaskState.VERIFIED.value
    _left(mission, step, TaskState.STALLED, since=timedelta(0), attempt_number=1)

    _reconcile(mission)

    assert (step.state, step.attempt_number, step.assigned_agent_id) == (TaskState.QUEUED.value, 2, None)
    assert mission.run.state == RunState.RUNNING.value


def test_a_step_whose_check_was_cut_off_is_checked_again(mission, judge):  # noqa: F811
    _finished(mission, TaskState.VERIFYING, TaskState.VERIFIED)
    _left(mission, mission.steps[0], TaskState.VERIFYING)

    _reconcile(mission)

    assert judge.calls == 1
    assert mission.steps[0].state == TaskState.VERIFIED.value
    assert mission.run.state == RunState.VERIFYING.value


def test_a_check_another_process_may_still_run_is_not_paid_for_twice(mission, judge):  # noqa: F811
    _finished(mission, TaskState.VERIFYING, TaskState.VERIFIED)
    _left(mission, mission.steps[0], TaskState.VERIFYING, since=timedelta(seconds=10))

    _reconcile(mission)

    assert judge.calls == 0 and mission.steps[0].state == TaskState.VERIFYING.value


def test_a_step_that_waits_for_its_owner_is_left_waiting(mission, judge):  # noqa: F811
    _finished(mission, TaskState.VERIFYING, TaskState.VERIFIED)
    _left(mission, mission.steps[0], TaskState.VERIFYING, input_context={WAITING_KEY: True})

    _reconcile(mission)

    assert judge.calls == 0 and mission.steps[0].state == TaskState.VERIFYING.value


def test_a_check_that_is_always_cut_off_ends_the_mission_saying_so(mission, judge, told):  # noqa: F811
    _finished(mission, TaskState.VERIFYING, TaskState.VERIFIED)
    step = mission.steps[0]
    _left(mission, step, TaskState.VERIFYING, input_context={CUT_OFF_KEY: Config.COORDINATOR_MAX_TASK_RETRIES})

    _reconcile(mission)

    assert judge.calls == 0, "no more money is spent on it"
    assert step.state == TaskState.FAILED.value and "was cut off" in step.failure_detail
    assert mission.run.state == RunState.FAILED.value and told == [mission.run.id]


def test_a_step_that_finished_anew_starts_with_no_cut_offs(mission, judge):  # noqa: F811
    _finished(mission, TaskState.COMPLETED, TaskState.VERIFIED)
    mission.steps[0].input_context = {CUT_OFF_KEY: 2, "field_id": "f"}
    mission.db.flush()

    _reconcile(mission)

    assert mission.steps[0].input_context == {"field_id": "f"}


def test_a_verdict_does_not_undo_what_a_person_did_during_the_check(mission, judge, monkeypatch):  # noqa: F811
    """The person sends the step back while the judge, who finds it good, is still reading."""
    from modules.coordination import verification

    _finished(mission, TaskState.COMPLETED, TaskState.VERIFIED)
    step, ask_the_judge = mission.steps[0], verification.create_llm_manager()

    class _SlowJudge:
        async def generate_response(self, messages):
            transition_task(db=mission.db, task=step, new_state=TaskState.RETRYING, actor_type=ActorType.HUMAN,
                            actor_id="user_test", reason="Redo it")
            mission.db.commit()
            return await ask_the_judge.generate_response(messages)

    monkeypatch.setattr(verification, "create_llm_manager", lambda **_kwargs: _SlowJudge())

    result = _reconcile(mission)

    assert (result.error, result.tasks_verified) == (None, 0)
    assert step.state == TaskState.RETRYING.value
    assert mission.run.tokens_used, "the check was paid for all the same"


def test_one_steps_trouble_does_not_cost_another_its_verdict(mission, judge, monkeypatch):  # noqa: F811
    _finished(mission, TaskState.COMPLETED, TaskState.COMPLETED)
    first, second = mission.steps
    saved, starts_check, commit = [], MissionReconciler._starts_check, mission.db.commit

    def commits():
        commit()
        saved.append(first.state)

    def breaks_on_the_second(db, task):
        if task is second:
            raise RuntimeError("the second check could not start")
        return starts_check(db, task)

    monkeypatch.setattr(mission.db, "commit", commits)
    monkeypatch.setattr(MissionReconciler, "_starts_check", staticmethod(breaks_on_the_second))

    assert _reconcile(mission).error == "reconciliation_error"
    assert saved[-1] == TaskState.VERIFIED.value, "the first verdict was saved before the second check began"


def test_a_skipped_verification_also_frees_a_cut_off_step(mission, judge):  # noqa: F811
    mission.run.config = {"skip_verification": True}
    _finished(mission, TaskState.VERIFYING, TaskState.COMPLETED)
    _left(mission, mission.steps[0], TaskState.VERIFYING)

    _reconcile(mission)

    assert judge.calls == 0
    assert {step.state for step in mission.steps} == {TaskState.VERIFIED.value}


def test_a_step_without_a_date_is_never_called_cut_off():
    from modules.coordination.interrupted_checks import was_cut_off

    assert was_cut_off(NS(state="verifying", input_context=None, updated_at=None, created_at=None)) is False
