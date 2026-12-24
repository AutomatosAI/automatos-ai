"""Saving what a mission's step came back with, while people use the same mission.

A person can pause, resume or edit a mission while its steps run. Both sides write the mission's row, and each row
carries a version, so whichever writes second is refused. A refused write must not throw away a finished step: its
work is paid for, and running it again repeats whatever it did.

* ``save_result`` commits a step's result by itself, and tries again when somebody else wrote first.
* ``save_on_run`` commits a small change to the mission's row (its token count) on its own, after the result is safe.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict

from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from core.models.orchestration_enums import ActorType, EventType
from services.orchestration_state import ConflictError, emit_event

logger = logging.getLogger(__name__)

SAVE_TRIES = 3
OVER_BUDGET = 1.5
WROTE_FIRST = (ConflictError, StaleDataError)


def save_what_waits(db: Session) -> None:
    """Commit what earlier work left on the session, so that it stands or falls apart from the result recorded
    next. When somebody else changed the same row first, their change stands."""
    try:
        db.commit()
    except WROTE_FIRST:
        db.rollback()
        logger.warning("A change made beside a step's result was dropped: somebody else wrote first", exc_info=True)


def save_result(record: Callable[..., None], db: Session, task: Any, result: Dict[str, Any]) -> None:
    """``record(db, task, result)`` and commit it. When somebody else changed the step first, read it again and
    record on top of their change. The last refusal is raised."""
    for tries_left in reversed(range(SAVE_TRIES)):
        try:
            record(db, task, result)
            db.commit()
            return
        except WROTE_FIRST:
            db.rollback()
            if not tries_left:
                raise


def save_on_run(db: Session, run: Any, change: Callable[[], None]) -> None:
    """Make ``change`` to the mission's row and commit it, reading the row again when somebody else wrote first.

    Call it with nothing else unsaved: a refused try is rolled back. A change that is still refused after the last
    try is logged and left out, because the steps after it matter more than a count."""
    run_id = run.id
    for tries_left in reversed(range(SAVE_TRIES)):
        try:
            change()
            db.commit()
            return
        except WROTE_FIRST:
            db.rollback()
            if not tries_left:
                logger.exception("Mission %s: its token count could not be saved, somebody kept changing it", run_id)


def count_check_tokens(db: Session, run: Any, task: Any, tokens: int) -> None:
    """Add what a step's check used to the step and its mission, with a warning once the mission is well over."""
    task.tokens_used = (task.tokens_used or 0) + tokens
    run.tokens_used = (run.tokens_used or 0) + tokens
    estimate = run.token_budget_estimate
    if not estimate or run.tokens_used <= estimate * OVER_BUDGET:
        return
    emit_event(
        db=db, run_id=run.id, event_type=EventType.BUDGET_WARNING, actor_type=ActorType.COORDINATOR,
        actor_id="reconciler",
        payload={"tokens_used": run.tokens_used, "token_budget_estimate": estimate,
                 "ratio": round(run.tokens_used / estimate, 2)},
    )


__all__ = ["count_check_tokens", "save_on_run", "save_result", "save_what_waits"]
