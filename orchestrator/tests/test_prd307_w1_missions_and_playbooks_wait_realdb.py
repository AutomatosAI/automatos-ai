"""PRD-307 Wave 1 (§10.3 item 8): a Mission, a Playbook run and a heartbeat at the workspace's spending limit.

* A Mission's step goes back to the queue with its attempt unspent and the Mission pauses with the reason. It carries
  on by itself once the limit allows it, unless the step may have changed something or was stopped before: then a
  person resumes it. One being planned waits, and one a person paused is left alone.
* A Playbook run ends at the step the limit stopped, whatever that step does about errors. Its card waits and the
  Playbook runs again on the same card; a run that already changed something asks its owner first; a visitor's fails.
* A heartbeat is skipped with the reason, and one stopped part-way is an error, never a check that ran.

On the real schema, in a transaction the test rolls back.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

import services.budgets.playbook_holds as playbook_holds
from core.models.approval_grants import ApprovalGrant
from core.models.core import BoardTask, RecipeExecution
from core.models.orchestration_enums import RunState, StopReason, TaskState
from core.security.surface import WIDGET, turn_surface
from core.services.ticket_reasons import PLAYBOOK_SPEND_HOLD_KEY
from modules.coordination import limit_pause
from services.budgets.errors import BUDGET_EXCEEDED_CODE, BudgetExceededError
from services.budgets.stopped_work import CALLS_KEY, CANNOT_TELL, LIMIT_STOPS_KEY, STOPPED_BEFORE
from services.watch_service import WatchService
from tests import helpers_playbook_run as playbook_runs
from tests import helpers_prd307 as h
from tests import test_heartbeat_failed_checks_store_fixed_words as heartbeats
from tests.test_f140_the_answer_runs_the_playbook_again import (  # noqa: F401 — fixtures
    _playbook, _run, bells, cancelled_by_somebody_else, committed_workspace, said,
)
from tests.test_f247_a_mission_out_of_credit_pauses_and_resumes import mission  # noqa: F401 — a fixture

SENTENCE = "This workspace's daily spending limit of $1.00 is reached."
REACHED = "daily spending limit of $1.00 is reached: $1.00 is spent today"


@pytest.fixture(autouse=True)
def _nothing_known():
    h.start_again()
    yield
    h.start_again()


# ── Missions ────────────────────────────────────────────────────────────────

READ = {"action": "platform_list_tasks", "success": True}
SENT = {"action": "SLACK_SEND_MESSAGE", "success": True}


def _the_step_stops(mission, step, calls=(READ,)):  # noqa: F811 — a fixture's value
    from modules.coordination.dispatcher import MissionDispatcher

    result = {"status": "error", "error": SENTENCE, "error_code": BUDGET_EXCEEDED_CODE}
    MissionDispatcher.record_task_completion(
        mission.db, step, result if calls is None else {**result, CALLS_KEY: list(calls)})
    mission.db.flush()


def _limit_raised(mission):  # noqa: F811
    h.limit_on(mission.db, mission.run.workspace_id, daily=5)
    asyncio.run(limit_pause.resume_after_limit(mission.db))


def _stands(run):
    return run.state, run.stop_reason, run.stop_detail


def test_a_step_the_limit_stopped_is_queued_unspent_and_its_mission_pauses_with_the_reason(mission):  # noqa: F811
    first, second = mission.steps
    _the_step_stops(mission, first)
    assert (first.state, first.attempt_number, first.failure_detail) == (TaskState.QUEUED.value, 0, SENTENCE)
    assert _stands(mission.run) == (RunState.PAUSED.value, StopReason.SPENDING_LIMIT.value, SENTENCE)
    assert (mission.card.status, mission.card.blocked_reason) == ("blocked", SENTENCE)
    _the_step_stops(mission, second)
    assert second.state == TaskState.QUEUED.value and mission.run.state == RunState.PAUSED.value


def test_the_mission_carries_on_by_itself_once_the_limit_is_raised_and_not_before(mission):  # noqa: F811
    h.at_the_limit_on(mission.db, mission.run.workspace_id)
    _the_step_stops(mission, mission.steps[0])

    asyncio.run(limit_pause.resume_after_limit(mission.db))
    assert mission.run.state == RunState.PAUSED.value

    h.limit_on(mission.db, mission.run.workspace_id, daily=5)
    asyncio.run(limit_pause.resume_after_limit(mission.db))
    assert _stands(mission.run) == (RunState.RUNNING.value, None, None)
    assert mission.steps[0].state == TaskState.QUEUED.value


@pytest.mark.parametrize("calls, said", [((READ, SENT), "SLACK_SEND_MESSAGE"),
                                         (({**SENT, "success": None},), "SLACK_SEND_MESSAGE"),
                                         (None, CANNOT_TELL)])
def test_a_step_that_may_repeat_work_waits_for_a_person_to_resume(mission, calls, said):  # noqa: F811
    from services.needs_you import STUCK_LIMIT_ASKS, stuck_tickets

    first, _second = mission.steps
    _the_step_stops(mission, first, calls)
    assert (first.state, first.attempt_number) == (TaskState.QUEUED.value, 0)
    assert mission.run.stop_reason == StopReason.SPENDING_LIMIT_ASKS.value
    assert SENTENCE in mission.run.stop_detail and said in mission.run.stop_detail
    assert "Press Resume" in mission.run.stop_detail

    _limit_raised(mission)
    assert mission.run.state == RunState.PAUSED.value, "it never resumes by itself"
    _count, stuck = stuck_tickets(mission.db, mission.run.workspace_id, limit=10)
    assert [(row.id, row.why) for row in stuck] == [(mission.card.id, STUCK_LIMIT_ASKS)]


def test_a_second_step_that_may_repeat_work_makes_a_waiting_mission_a_persons(mission):  # noqa: F811
    first, second = mission.steps
    _the_step_stops(mission, first)
    _the_step_stops(mission, second, (SENT,))
    assert mission.run.stop_reason == StopReason.SPENDING_LIMIT_ASKS.value
    assert "SLACK_SEND_MESSAGE" in mission.card.blocked_reason
    _limit_raised(mission)
    assert mission.run.state == RunState.PAUSED.value


def test_a_step_the_limit_stops_twice_waits_for_a_person(mission):  # noqa: F811
    step = mission.steps[0]
    _the_step_stops(mission, step)
    _limit_raised(mission)
    assert mission.run.state == RunState.RUNNING.value
    step.state = TaskState.RUNNING.value
    mission.db.flush()

    _the_step_stops(mission, step)

    assert mission.run.stop_reason == StopReason.SPENDING_LIMIT_ASKS.value
    assert STOPPED_BEFORE in mission.run.stop_detail


def test_a_mission_a_person_paused_stays_paused(mission):  # noqa: F811
    mission.run.state, mission.run.stop_reason = RunState.PAUSED.value, None
    mission.db.flush()
    asyncio.run(limit_pause.resume_after_limit(mission.db))
    assert mission.run.state == RunState.PAUSED.value


@pytest.mark.parametrize("at_limit", [True, False])
def test_a_running_mission_pauses_before_it_starts_more_work(mission, at_limit):  # noqa: F811
    worked = []

    @limit_pause.pauses_at_the_spending_limit
    async def process(_self, _db, run):
        worked.append(run.id)

    if at_limit:
        h.at_the_limit_on(mission.db, mission.run.workspace_id)
    asyncio.run(process(None, mission.db, mission.run))
    assert worked == ([] if at_limit else [mission.run.id])
    if at_limit:
        assert _stands(mission.run)[:2] == (RunState.PAUSED.value, StopReason.SPENDING_LIMIT.value)
        assert REACHED in mission.run.stop_detail


def test_a_mission_the_limit_stops_while_it_is_planned_is_planned_later(mission):  # noqa: F811
    run, ws = mission.run, mission.run.workspace_id
    run.state = RunState.PLANNING.value
    mission.db.flush()

    async def plan(_db, _run):
        raise BudgetExceededError(SENTENCE)

    assert asyncio.run(limit_pause.plan_or_wait(plan, mission.db, run)) is run
    assert _stands(run) == (RunState.PLANNING.value, StopReason.SPENDING_LIMIT.value, SENTENCE)
    assert run.config["async_planning"] is True

    h.at_the_limit_on(mission.db, ws)
    assert limit_pause.waits_to_be_planned(mission.db, run) is True
    h.limit_on(mission.db, ws, daily=5)
    assert limit_pause.waits_to_be_planned(mission.db, run) is False
    assert (run.stop_reason, run.stop_detail) == (None, None)


@pytest.mark.parametrize("was, after", [(RunState.FAILED, RunState.FAILED), (RunState.RUNNING, RunState.PAUSED)])
def test_a_re_plan_the_limit_stopped_leaves_the_mission_as_it_was(mission, was, after):  # noqa: F811
    mission.run.state = RunState.REPLANNING.value
    mission.db.flush()
    limit_pause.replan_stopped(mission.db, mission.run, was, BudgetExceededError(SENTENCE))
    assert mission.run.state == after.value
    if after == RunState.PAUSED:
        assert mission.run.stop_detail == SENTENCE


# ── a Playbook run ──────────────────────────────────────────────────────────

def test_a_stopped_step_is_never_skipped_or_retried_and_no_later_step_runs(monkeypatch):
    held, sent = [], []

    async def hold_run(_db, **kwargs):
        held.append(kwargs)

    def stop(_step):
        raise BudgetExceededError(SENTENCE)

    monkeypatch.setattr(playbook_holds, "hold_run", hold_run)
    steps = [{**step, "max_retries": 2} for step in playbook_runs.MONDAY_DISPATCH]  # step 1 skips its errors
    playbook_runs.run_playbook(monkeypatch, outcomes=[], step_seconds=1, exec_config={}, steps=steps, calls=sent,
                               on_step=stop)
    assert len(sent) == 1
    (hold,) = held
    assert hold["reason"] == SENTENCE
    assert (hold["step_result"]["status"], hold["step_result"]["error"]) == ("failed", SENTENCE)


class _OnTheTestsSession:
    """The release's own session, on the test's transaction: closing it would undo that."""

    def __init__(self, db):
        self._db = db

    def __getattr__(self, name):
        return getattr(self._db, name)

    def close(self):
        return None


@pytest.fixture
def stopped(db_session, seed_workspace, bells, said):  # noqa: F811 — fixtures
    """A Playbook's run with its card and its Watch, and ``stop`` to end it at step 1 with ``step_calls``."""
    from services.board_task_bridge import create_recipe_board_task

    ws = UUID(seed_workspace())
    recipe = _playbook(db_session, ws)
    run = _run(db_session, ws, recipe)
    create_recipe_board_task(db_session, recipe, run)
    card = db_session.query(BoardTask).filter(BoardTask.source_type == "recipe",
                                              BoardTask.source_id == run.execution_id).one()
    watch = WatchService.create_watch(db_session, workspace_id=ws, watch_type="playbook_execution",
                                      target_type="playbook_execution", target_id=run.execution_id, title="Watch")
    h.at_the_limit_on(db_session, ws)
    failed = []

    async def fail(_db, execution_id, reason, **_kwargs):
        failed.append((execution_id, reason))

    def stop(step_calls=(), run=run):
        step = {"order": 1, "status": "failed", "agent_id": None, "agent_name": "STOCK", "tool_calls_summary": []}
        asyncio.run(playbook_holds.hold_run(
            db_session, execution=run, recipe=recipe, step_result=step, reason=SENTENCE, step_results=[step],
            step_calls=list(step_calls), fail=fail))

    def release():
        found = playbook_holds.release_playbook_holds(lambda: _OnTheTestsSession(db_session))
        return [rerun for rerun in found if rerun.workspace_id == ws]

    return NS(db=db_session, ws=ws, run=run, card=card, watch=watch, failed=failed, stop=stop, release=release)


def test_a_run_that_changed_nothing_waits_and_runs_again_on_its_card(stopped):
    stopped.stop()
    assert (stopped.run.status, stopped.run.error_message) == ("failed", SENTENCE) and stopped.failed == []
    assert (stopped.card.status, stopped.card.blocked_reason) == ("blocked", SENTENCE)
    assert PLAYBOOK_SPEND_HOLD_KEY in stopped.card.runtime_ref
    assert stopped.release() == []

    h.limit_on(stopped.db, stopped.ws, daily=5)
    (rerun,) = stopped.release()

    assert rerun.input_data == {"week": "40"}
    row = stopped.db.query(RecipeExecution).filter(RecipeExecution.execution_id == rerun.execution_id).one()
    assert (row.retry_of, row.status) == (stopped.run.execution_id, "pending")
    stopped.db.refresh(stopped.card)
    assert (stopped.card.source_id, stopped.card.status, stopped.card.blocked_reason) == (
        rerun.execution_id, "in_progress", None)
    assert PLAYBOOK_SPEND_HOLD_KEY not in stopped.card.runtime_ref
    stopped.db.refresh(stopped.watch)
    assert stopped.watch.target_id == rerun.execution_id
    assert stopped.release() == []  # once


def test_a_run_that_already_changed_something_asks_its_owner(stopped):
    stopped.stop([{"action": "SLACK_SEND_MESSAGE", "success": True}])
    question = stopped.db.query(ApprovalGrant).filter(ApprovalGrant.subject_type == "board_task",
                                                      ApprovalGrant.subject_id == str(stopped.card.id)).one()
    assert SENTENCE in question.question_md and "SLACK_SEND_MESSAGE" in question.question_md
    assert stopped.card.status == "blocked" and PLAYBOOK_SPEND_HOLD_KEY not in (stopped.card.runtime_ref or {})
    h.limit_on(stopped.db, stopped.ws, daily=5)
    assert stopped.release() == []  # theirs to answer


def test_a_run_the_limit_stops_for_the_second_time_asks_its_owner(stopped):
    """It changed nothing either time, but it costs more than the limit leaves for it."""
    stopped.stop()
    h.limit_on(stopped.db, stopped.ws, daily=5)
    (rerun,) = stopped.release()
    again = stopped.db.query(RecipeExecution).filter(RecipeExecution.execution_id == rerun.execution_id).one()
    assert again.execution_metadata[LIMIT_STOPS_KEY] == 1

    stopped.stop(run=again)

    stopped.db.refresh(stopped.card)
    question = stopped.db.query(ApprovalGrant).filter(ApprovalGrant.subject_type == "board_task",
                                                      ApprovalGrant.subject_id == str(stopped.card.id)).one()
    assert STOPPED_BEFORE in question.question_md
    assert stopped.card.status == "blocked" and PLAYBOOK_SPEND_HOLD_KEY not in (stopped.card.runtime_ref or {})
    assert stopped.release() == []


def test_a_run_cancelled_before_it_is_held_stays_cancelled_and_never_runs_again(committed_workspace):  # noqa: F811
    from services.board_task_bridge import create_recipe_board_task

    async def fail(*_args, **_kwargs):
        """The executor's: it changes nothing of a run that has ended."""

    make_session, ws = committed_workspace
    db = make_session()
    try:
        recipe = _playbook(db, ws)
        run = _run(db, ws, recipe)
        create_recipe_board_task(db, recipe, run)
        db.commit()
        execution_id = run.execution_id
        cancelled_by_somebody_else(make_session, execution_id)
        step = {"order": 1, "status": "failed", "agent_id": None, "agent_name": "STOCK", "tool_calls_summary": []}
        asyncio.run(playbook_holds.hold_run(db, execution=run, recipe=recipe, step_result=step, reason=SENTENCE,
                                            step_results=[step], step_calls=[], fail=fail))
        db.rollback()
        row = db.query(RecipeExecution).filter(RecipeExecution.execution_id == execution_id).one()
        card = db.query(BoardTask).filter(BoardTask.source_type == "recipe", BoardTask.source_id == execution_id).one()
        assert row.status == "cancelled"
        assert card.status != "blocked" and PLAYBOOK_SPEND_HOLD_KEY not in (card.runtime_ref or {})  # nothing to release
    finally:
        db.close()


def test_a_visitors_run_fails_with_the_reason(stopped):
    with turn_surface(WIDGET):
        stopped.stop()
    assert stopped.failed == [(stopped.run.execution_id, SENTENCE)]
    assert PLAYBOOK_SPEND_HOLD_KEY not in (stopped.card.runtime_ref or {})


# ── heartbeats ──────────────────────────────────────────────────────────────

SKIPPED = {"status": "skipped", "reason": "spending_limit", "detail": SENTENCE}


def test_a_heartbeat_at_the_limit_is_skipped_with_the_reason(monkeypatch):
    stored = []
    service = heartbeats._service(monkeypatch, stored)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: heartbeats._Session(False))
    monkeypatch.setattr("services.budgets.holds.why_not_start", lambda _ws, _what: SENTENCE)
    assert asyncio.run(service._orchestrator_tick(heartbeats.WS, {"force_run": True})) == SKIPPED
    assert asyncio.run(service._agent_tick(7, heartbeats.WS, {"force_run": True})) == SKIPPED
    assert stored == []


def test_a_heartbeat_the_limit_stops_part_way_is_an_error_and_makes_no_other_check(monkeypatch):
    stored, shallow = [], []
    service = heartbeats._service(monkeypatch, stored)
    monkeypatch.setattr("consumers.chatbot.personality.load_orchestrator_settings", lambda _ws: {})
    monkeypatch.setattr("services.budgets.holds.why_not_start", lambda _ws, _what: None)

    async def stopped_by_the_limit(*_args, **_kwargs):
        raise BudgetExceededError(SENTENCE)

    async def shallow_check(*_args, **_kwargs):
        shallow.append(1)

    service._orchestrator_tick_llm, service._orchestrator_tick_shallow = stopped_by_the_limit, shallow_check
    result = asyncio.run(service._orchestrator_tick(heartbeats.WS, {"force_run": True}))
    assert result["status"] == "error" and stored == [result] and shallow == []
    assert result["findings"] == [{"check": "spending_limit", "detail": SENTENCE}]
