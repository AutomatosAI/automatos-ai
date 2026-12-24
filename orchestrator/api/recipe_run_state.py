"""What a Playbook run's row says while the run is worked: that one task runs it, that it is alive, how it ended.

Several API workers write the same row: the worker that runs it, the one a person's Cancel reaches, and the
reconciler (``services.task_reconciler``), which fails a run nobody works any more and starts it again. So a status
is never written over one it did not expect:

* ``claim_run`` moves the run from waiting to running. A run cancelled, or failed and started again, while it waited
  for its turn is not claimed, and its steps never run.
* ``kept_alive`` stamps the run every minute for as long as its task lives, whatever the task waits on (its turn, a
  model call, a command, a render, a session), on a short session of its own. The reconciler leaves a stamped run be.
* ``ended_status`` tells the run's own task that somebody else ended it, so it stops.
* ``end_run`` writes how the run ended, once: the first ending stands.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable, Dict, Optional

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core.models.core import RecipeExecution
from services.run_cancel import FINISHED_RUN_STATUSES

logger = logging.getLogger(__name__)

WAITING, RUNNING = "pending", "running"
OPEN_STATUSES = (WAITING, RUNNING)
CANCELLED_STEP = "Cancelled by user"
STOPPED_STEP = "The run had already ended, so this step stopped."

# Only this one key changes: whatever else is in the metadata, someone else may be writing.
_STAMP = text("""
    UPDATE recipe_executions
    SET execution_metadata =
        CASE WHEN jsonb_typeof(execution_metadata) = 'object' THEN execution_metadata ELSE CAST('{}' AS jsonb) END
        || jsonb_build_object('last_progress_at', CAST(:at AS text))
    WHERE execution_id = :execution_id AND status IN ('pending', 'running')
""")


def progress_time(after_seconds: float = 0) -> str:
    """Now (or that long from now), as ``execution_metadata.last_progress_at`` holds it: naive UTC, like
    ``started_at``."""
    at = datetime.now(timezone.utc) + timedelta(seconds=after_seconds)
    return at.replace(tzinfo=None, microsecond=0).isoformat()


def progress_stamped(metadata: Any) -> Dict[str, Any]:
    """``metadata`` with the run's last progress time: a new dict."""
    return {**dict(metadata or {}), "last_progress_at": progress_time()}


def _stamp(db: Session, execution_id: str) -> None:
    db.execute(_STAMP, {"at": progress_time(), "execution_id": execution_id})


def stamp_alive(execution_id: str, session_factory: Callable[[], Session]) -> None:
    """Say that the run is alive, on a session opened and closed here: the run's own session may hold work that a
    commit here would save half done."""
    db = session_factory()
    try:
        _stamp(db, execution_id)
        db.commit()
    finally:
        db.close()


async def _keep_stamping(execution_id: str, session_factory: Callable[[], Session], every_seconds: float) -> None:
    while True:
        try:
            # On a thread: the row may be locked for a moment by the run itself, on this very loop.
            await asyncio.to_thread(stamp_alive, execution_id, session_factory)
        except Exception:
            logger.exception("[recipe_direct] run %s could not be stamped as alive; the next stamp tries again",
                             execution_id)
        await asyncio.sleep(every_seconds)


@asynccontextmanager
async def kept_alive(execution_id: str, session_factory: Callable[[], Session],
                     every_seconds: float) -> AsyncIterator[None]:
    """Stamp the run as alive now and every ``every_seconds`` while the body runs. A worker that dies stops
    stamping, and only then does the reconciler take the run for stalled."""
    stamping = asyncio.create_task(_keep_stamping(execution_id, session_factory, every_seconds))
    try:
        yield
    finally:
        stamping.cancel()


def claim_run(db: Session, execution_id: str) -> bool:
    """Move the run from waiting to running, and commit. False when it was not waiting any more (cancelled, or failed
    and started again as another run): it must not run."""
    claimed = db.query(RecipeExecution).filter(
        RecipeExecution.execution_id == execution_id, RecipeExecution.status == WAITING,
    ).update({"status": RUNNING, "current_step": 0, "step_results": []}, synchronize_session=False)
    if claimed:
        _stamp(db, execution_id)  # with the claim: a run that waited long is not taken for stalled as it starts
    db.commit()
    if not claimed:
        logger.warning("[recipe_direct] run %s is not waiting to run any more: it is left as it is", execution_id)
    return bool(claimed)


def ended_status(db: Session, execution: Any) -> Optional[str]:
    """How the run ended when somebody else ended it (read again from the database), or None while it is open.

    Asked after a step too, which may have left the session's transaction broken: that one is ended, and the row
    read in a new one, so that the caller can still save what the step did."""
    try:
        db.expire(execution)
        db.refresh(execution)
    except SQLAlchemyError:
        logger.warning("[recipe_direct] the run's transaction was broken: rolled back", exc_info=True)
        db.rollback()
        db.refresh(execution)
    return execution.status if execution.status in FINISHED_RUN_STATUSES else None


def stopped_step_text(ended: Optional[str]) -> str:
    """What a step says that stopped because its run had ended as ``ended``."""
    return STOPPED_STEP if ended not in (None, "cancelled") else CANCELLED_STEP


def end_run(db: Session, execution: Any, status: str, **values: Any) -> bool:
    """Write that the run ended as ``status``, with ``values``, for the caller to commit. False, with nothing
    written, when it had already ended: a cancel that arrives during the last model call stands."""
    execution_id = execution.execution_id
    ended = db.query(RecipeExecution).filter(
        RecipeExecution.execution_id == execution_id, RecipeExecution.status.in_(OPEN_STATUSES),
    ).update({"status": status, "completed_at": datetime.now(timezone.utc), **values}, synchronize_session=False)
    if not ended:
        db.rollback()
        logger.warning("[recipe_direct] run %s had already ended: it is not marked %s", execution_id, status)
        return False
    db.flush()  # what the caller changed on the row besides, before it is read again
    db.refresh(execution)
    return True


__all__ = ["claim_run", "end_run", "ended_status", "kept_alive", "progress_stamped", "progress_time",
           "stamp_alive", "stopped_step_text"]
