"""F247 (night 7): a mission whose AI credit runs out pauses, and Resume continues it.

Mission #0176, from 06:53Z: the AI credit ran out mid-mission.
- Every retry of a step failed the same way, so the progress ledger read the churn as
  a stall. It re-planned twice by itself, which used up both of the re-plans the owner
  has, and filed the steps each re-plan replaced as Done: eight of them had never run.
- Then it halted ("Joiner halt: no forward progress across 3 ledger checks"), with four
  step cards left in the Inbox.
- Resume was refused (expected 'paused'), Replan was refused (maximum 2), and the board
  refuses a mission's steps, so those four cards could run nowhere.

A step that stops because the credit ran out has not failed an attempt. It goes back
to the queue with the attempt unspent. Its mission pauses, with the reason on its
card. A paused mission is never ticked, so nothing re-plans or halts, and Resume
carries on from that step once the credit is topped up. The owner's one notice of the
outage is the bell's (F197).

PRD-307: a step the workspace's own spending limit stopped is held the same way, with the limit's sentence as the
reason; ``modules.coordination.limit_pause`` resumes that mission by itself once the limit allows it. A step that may
repeat work, or that a limit stopped before, waits for a person to press Resume (``services.budgets.stopped_work``).
"""
from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

PAUSED_TEXT = ("Paused: the AI provider's account ran out of credit. Nothing is lost: top up the provider "
               "account, then press Resume to carry on from the step it stopped at.")
REPEATS_ON_RESUME = ("The step had already made changes, and pressing Resume runs it from its beginning, so check "
                     "what it did first.")
PAUSED_AFTER_ACTING = f"{PAUSED_TEXT} {REPEATS_ON_RESUME}"
QUEUED_AGAIN = "Out of AI credit: queued again with its attempt unspent; the mission is paused"
RESUME_OR_CANCEL = "Press Resume to run the step again when the limit allows it, or cancel the mission."
QUEUED_AT_LIMIT = "At the workspace's spending limit: queued again with its attempt unspent; the mission is paused"


@dataclass(frozen=True)
class _Stop:
    """Why a step stopped before its work could fail: what its mission's pause and the step's own record say."""

    reason: str
    detail: str
    step_detail: str
    queued: str
    paused: str

    @property
    def by_the_limit(self) -> bool:
        return self.queued == QUEUED_AT_LIMIT


def _at_the_limit(result: Dict[str, Any], stops_before: int) -> _Stop:
    """The stop of a workspace's spending limit. Its Mission resumes by itself, unless running the step again may
    repeat work or the limit has stopped it before (``services.budgets.stopped_work``): then a person resumes it."""
    from core.models.orchestration_enums import StopReason
    from modules.coordination.limit_pause import PAUSE_EVENT
    from services.budgets.stopped_work import CALLS_KEY, why_a_person_decides

    said = str(result.get("error") or PAUSE_EVENT)
    why = why_a_person_decides(result.get(CALLS_KEY), stops_before)
    if why is None:
        return _Stop(StopReason.SPENDING_LIMIT.value, said, said, QUEUED_AT_LIMIT, PAUSE_EVENT)
    asks = f"{said} {why} {RESUME_OR_CANCEL}"
    return _Stop(StopReason.SPENDING_LIMIT_ASKS.value, asks, asks, QUEUED_AT_LIMIT, PAUSE_EVENT)


def _stop_of(result: Any, task: Any) -> Optional[_Stop]:
    from core.llm.credit import OUT_OF_CREDIT_TEXT
    from core.models.orchestration_enums import StopReason
    from services.budgets.errors import stopped_by_limit
    from services.budgets.stopped_work import stops_of

    if stopped_by_limit(result):
        return _at_the_limit(result, stops_of(task.output_metadata))
    if ran_out_of_credit(result):
        detail = PAUSED_AFTER_ACTING if result.get("stopped_part_way") else PAUSED_TEXT
        return _Stop(StopReason.OUT_OF_CREDIT.value, detail, OUT_OF_CREDIT_TEXT, QUEUED_AGAIN,
                     "Out of AI credit: mission paused")
    return None


def pauses_when_credit_runs_out(record: Callable[..., None]) -> Callable[..., None]:
    """Wrap ``MissionDispatcher.record_task_completion``. A step that stopped for credit, or at the
    workspace's spending limit, goes back to the queue unspent and pauses its mission; any other result is recorded
    as before."""
    @functools.wraps(record)
    def wrapped(db: Session, task: Any, result: Dict[str, Any]) -> None:
        stop = _stop_of(result, task)
        if stop is None:
            return record(db, task, result)
        from services.orchestration_board_bridge import sync_board_status

        _queue_again(db, task, stop)
        _pause(db, task, stop)
        sync_board_status(db, task)
        return None
    return wrapped


def ran_out_of_credit(result: Any) -> bool:
    """The step's model call was refused for credit: the providers' own refusals, or
    the plain sentence the agent factory puts in their place."""
    from core.llm.credit import is_out_of_credit

    return isinstance(result, dict) and result.get("status") != "success" and is_out_of_credit(result.get("error"))


def _queue_again(db: Session, task: Any, stop: _Stop) -> None:
    """Back to the queue with its attempt unspent: the money stopped it, not the step."""
    from core.models.orchestration_enums import ActorType, TaskState
    from services.budgets.stopped_work import one_more_stop
    from services.orchestration_state import transition_task

    if stop.by_the_limit:  # the record of a step that completes replaces this one
        task.output_metadata = one_more_stop(task.output_metadata)
    agent_id = task.assigned_agent_id
    task.assigned_agent_id = None
    task.failure_detail = stop.step_detail
    transition_task(db=db, task=task, new_state=TaskState.QUEUED, actor_type=ActorType.AGENT,
                    actor_id=str(agent_id or "unknown"), reason=stop.queued)


def _the_person_must_know_more(run: Any, stop: _Stop) -> bool:
    """Another step paused the Mission first, and this one changes what its card must say: the limit's pause would
    end by itself and this step (one a limit stopped, or one the credit stopped after it had acted) is one a person
    restarts, or the credit's says nothing of a step that had acted."""
    from core.models.orchestration_enums import RunState, StopReason

    if run.state != RunState.PAUSED.value:
        return False
    if run.stop_reason == StopReason.SPENDING_LIMIT.value:
        return stop.reason == StopReason.SPENDING_LIMIT_ASKS.value or stop.detail == PAUSED_AFTER_ACTING
    return run.stop_detail == PAUSED_TEXT and stop.detail == PAUSED_AFTER_ACTING


def _pause(db: Session, task: Any, stop: _Stop) -> None:
    """Pause the step's mission, once: a second step stopped by the same outage finds it paused."""
    from core.models.orchestration import OrchestrationRun
    from core.models.orchestration_enums import ActorType, RunState
    from services.orchestration_board_bridge import sync_mission_board_status
    from services.orchestration_state import transition_run

    run = db.query(OrchestrationRun).filter(OrchestrationRun.id == task.run_id).first()
    if run is not None and _the_person_must_know_more(run, stop):
        run.stop_reason, run.stop_detail = stop.reason, stop.detail
        db.flush()
        sync_mission_board_status(db, run)
        return
    if run is None or run.state != RunState.RUNNING.value:
        return
    transition_run(db=db, run=run, new_state=RunState.PAUSED, actor_type=ActorType.COORDINATOR,
                   actor_id="dispatcher", reason=stop.paused,
                   stop_reason=stop.reason, stop_detail=stop.detail)
    logger.warning("[coordinator] run %s paused: %s (task %s queued again)", run.id, stop.reason, task.id)


__all__ = ["PAUSED_TEXT", "REPEATS_ON_RESUME", "pauses_when_credit_runs_out", "ran_out_of_credit"]
