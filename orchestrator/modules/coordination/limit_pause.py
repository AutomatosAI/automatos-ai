"""A Mission at its workspace's spending limit pauses, and carries on when the limit allows it (PRD-307 §10.3).

* A running Mission pauses before its next step, with the reason (``pauses_at_the_spending_limit``). A step the
  limit stops while it runs goes back to the queue with its attempt unspent (``credit_pause``).
* A check the limit refuses gives no verdict: the step (or the finished Mission) waits and is checked again.
* A Mission being planned waits: the plan is made by the coordinator's tick once the limit allows it.
* ``resume_after_limit`` (every tick) sets the paused ones running again when the limit is raised or its period
  turns over. A Mission a person paused has another reason and is left alone.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any, Awaitable, Callable, List, Optional

from sqlalchemy.orm import Session

from core.models.orchestration import OrchestrationRun
from core.models.orchestration_enums import ActorType, RunState, StopReason, TaskState

logger = logging.getLogger(__name__)

ACTOR = "spending_limit"
PAUSE_EVENT = "The workspace is at its spending limit: mission paused"
REPLAN_EVENT = "The workspace is at its spending limit: the mission was not re-planned"
UNCHECKED_EVENT = "The workspace is at its spending limit: the check did not run and will run again"
RESUME_EVENT = "The spending limit allows work again: mission resumed"


def pause_at_limit(db: Session, run: Any, reason: str) -> None:
    """Pause a running Mission with ``reason``; one that is not running any more is left as it is."""
    from services.orchestration_state import transition_run

    if run.state != RunState.RUNNING.value:
        return
    transition_run(db=db, run=run, new_state=RunState.PAUSED, actor_type=ActorType.COORDINATOR, actor_id=ACTOR,
                   reason=PAUSE_EVENT, stop_reason=StopReason.SPENDING_LIMIT.value, stop_detail=reason)
    logger.info("[budget] mission %s paused: its workspace is at its spending limit", run.id)


def _limit_reached(db: Session, run: Any) -> Optional[str]:
    """Why the Mission's next model call would be refused, or None. When that cannot be read the work goes on, and
    the gate in front of the call answers."""
    from services.budgets.holds import stop_reason

    try:
        return stop_reason(db, run.workspace_id)
    except Exception:  # noqa: BLE001 — logged; the gate still stands in front of every model call
        logger.warning("[budget] mission %s: its workspace's limit could not be read", run.id, exc_info=True)
        db.rollback()
        return None


def pauses_at_the_spending_limit(process: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    """Wrap ``CoordinatorService._process_run``: at the limit the Mission pauses instead of starting more work."""
    @functools.wraps(process)
    async def wrapped(self: Any, db: Session, run: Any) -> None:
        reason = await asyncio.to_thread(_limit_reached, db, run)
        if reason is None:
            return await process(self, db, run)
        await asyncio.to_thread(pause_at_limit, db, run, reason)
        return None
    return wrapped


def replan_stopped(db: Session, run: Any, was: RunState, stop: Exception) -> None:
    """The limit stopped a re-plan before it changed any step: the Mission is as it was. A failed one is failed again,
    to be re-planned later; a running one runs its old plan, paused with the reason."""
    from services.orchestration_state import transition_run

    back = RunState.FAILED if was == RunState.FAILED else RunState.RUNNING
    transition_run(db=db, run=run, new_state=back, actor_type=ActorType.COORDINATOR, actor_id=ACTOR,
                   reason=REPLAN_EVENT)
    pause_at_limit(db, run, str(stop))


def check_waits_for_the_limit(db: Session, run: Any, task: Any, stop: Exception) -> None:
    """The limit refused a step's check, which is no verdict: the step is finished work waiting to be checked again,
    and its Mission pauses. A step or Mission a person moved on meanwhile is left where they put it."""
    from services.orchestration_board_bridge import sync_board_status
    from services.orchestration_state import transition_task

    if task.state == TaskState.VERIFYING.value:
        transition_task(db=db, task=task, new_state=TaskState.COMPLETED, actor_type=ActorType.COORDINATOR,
                        actor_id=ACTOR, reason=UNCHECKED_EVENT)
        sync_board_status(db, task)
    pause_at_limit(db, run, str(stop))


def completion_waits_for_the_limit(db: Session, run: Any, stop: Exception) -> None:
    """The limit refused the check of the whole Mission: it is not complete. It pauses; once it runs again, every step
    is still verified, so the reconciler brings it straight back to this check."""
    from services.orchestration_state import transition_run

    if run.state != RunState.VERIFYING.value:
        return
    transition_run(db=db, run=run, new_state=RunState.RUNNING, actor_type=ActorType.COORDINATOR, actor_id=ACTOR,
                   reason=UNCHECKED_EVENT)
    pause_at_limit(db, run, str(stop))


def waits_to_be_planned(db: Session, run: Any) -> bool:
    """Whether the limit holds this Mission's planning; the reason is on it while it does."""
    reason = _limit_reached(db, run)
    _say(db, run, reason)
    return reason is not None


def _say(db: Session, run: Any, reason: Optional[str]) -> None:
    held = run.stop_reason == StopReason.SPENDING_LIMIT.value
    if reason is None and not held:
        return
    run.stop_reason = StopReason.SPENDING_LIMIT.value if reason else None
    run.stop_detail = reason
    db.commit()


async def plan_or_wait(plan: Callable[..., Awaitable[Any]], db: Session, run: Any) -> Any:
    """Plan the Mission now; stopped by the limit, leave it planning for the coordinator's tick to plan later."""
    from services.budgets.errors import SpendingStop

    try:
        return await plan(db, run)
    except SpendingStop as stop:
        run.config = {**(run.config or {}), "async_planning": True}
        run.stop_reason = StopReason.SPENDING_LIMIT.value
        run.stop_detail = str(stop)
        await asyncio.to_thread(db.flush)
        logger.info("[budget] mission %s is planned later: its workspace is at its spending limit", run.id)
        return run


async def resume_after_limit(db: Session) -> None:
    """Resume the Missions the limit paused, where it allows work again. Logged and undone when it fails."""
    try:
        await asyncio.to_thread(_resume_released, db)
    except Exception:  # noqa: BLE001 — the tick goes on; the next one tries again
        logger.exception("[budget] missions held by a spending limit could not be resumed")
        await asyncio.to_thread(db.rollback)


def _resume_released(db: Session) -> None:
    from services.budgets.holds import stop_reason
    from services.orchestration_state import transition_run

    held: List[OrchestrationRun] = (
        db.query(OrchestrationRun)
        .filter(OrchestrationRun.state == RunState.PAUSED.value,
                OrchestrationRun.stop_reason == StopReason.SPENDING_LIMIT.value).all())
    allowed = {ws for ws in {run.workspace_id for run in held} if stop_reason(db, ws) is None}
    released = [run for run in held if run.workspace_id in allowed]
    for run in released:
        transition_run(db=db, run=run, new_state=RunState.RUNNING, actor_type=ActorType.COORDINATOR,
                       actor_id=ACTOR, reason=RESUME_EVENT)
        logger.info("[budget] mission %s resumed: the spending limit allows work again", run.id)
    if released:
        db.commit()


__all__ = ["check_waits_for_the_limit", "completion_waits_for_the_limit", "pause_at_limit",
           "pauses_at_the_spending_limit", "plan_or_wait", "replan_stopped", "resume_after_limit", "waits_to_be_planned"]
