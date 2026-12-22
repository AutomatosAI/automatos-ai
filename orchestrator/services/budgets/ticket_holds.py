"""A board ticket the workspace's spending limit stopped while it ran (PRD-307 §10.3, item 8).

A ticket starts again from its beginning, so the rule of ``services.budgets.stopped_work`` decides:

* its run changed nothing: it is parked with the spend guard's hold, and comes back by itself when the limit allows;
* else its owner is asked in Questions, on the ticket, and nothing starts it again before their answer. Dismissing
  the question leaves it blocked. Where no question can be asked it is blocked with the reason, for a person to move.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from sqlalchemy.orm import Session

from services.budgets.stopped_work import CALLS_KEY, RUN_AGAIN, one_more_stop, stops_of, why_a_person_decides

logger = logging.getLogger(__name__)

ASK = "{reason}\n\n{why}\n\nShould this ticket run again from the start when the limit allows it?"
RUNNING = ("assigned", "in_progress")


async def hold_ticket(db: Session, task_id: int, result: Mapping[str, Any], *, run_id: Optional[str],
                      park: Callable[..., None]) -> None:
    """Hold the ticket whose run ``result`` says the limit stopped. ``park`` is the board's own spend hold."""
    reason = str(result.get("error") or "")
    task = await asyncio.to_thread(_still_on, db, task_id, run_id)
    if task is None:
        return
    why = why_a_person_decides(result.get(CALLS_KEY), stops_of(task.runtime_ref))
    if why is None:
        task.runtime_ref = one_more_stop(task.runtime_ref)  # park commits it
        await asyncio.to_thread(functools.partial(park, db, task_id, reason, run_id=run_id))
        return
    logger.info("[budget] ticket %s: a person decides whether it runs again", task_id)
    if not await _asked(db, task, reason, why):
        await asyncio.to_thread(_block, db, task_id, run_id, f"{reason} {why}")


def _still_on(db: Session, task_id: int, run_id: Optional[str]) -> Any:
    """The ticket while it is still on that run (F209), else None."""
    from core.models.core import BoardTask
    from services.board_dispatcher import RUN_ID_KEY

    task = db.query(BoardTask).filter(BoardTask.id == task_id).populate_existing().first()
    if task is None or task.status not in RUNNING:
        return None
    return task if run_id is None or (task.runtime_ref or {}).get(RUN_ID_KEY) == run_id else None


async def _asked(db: Session, task: Any, reason: str, why: str) -> bool:
    """Put the question on the ticket. False when it may not be asked (a visitor's or a key's turn never reaches the
    owner's Questions) or was not saved."""
    from core.security.surface import keyed_turn
    from modules.tools.discovery.handlers_asks import stage_question

    if keyed_turn():
        return False
    task_id = task.id
    task.lease_until = None
    task.runtime_ref = one_more_stop(task.runtime_ref)
    try:
        await stage_question(
            db, task.workspace_id, subject_type="board_task", subject_id=str(task_id),
            question=ASK.format(reason=reason, why=why), options=[RUN_AGAIN],
            asked_by_agent_id=task.assigned_agent_id, park=task)
    except Exception:  # noqa: BLE001 — logged; the ticket is blocked with the reason instead, never started again
        logger.exception("[budget] ticket %s: its owner could not be asked", task_id)
        await asyncio.to_thread(db.rollback)
        return await asyncio.to_thread(_is_blocked, db, task_id)
    await asyncio.to_thread(_tell_the_board, db, task)
    return True


def _is_blocked(db: Session, task_id: int) -> bool:
    """``stage_question`` parks the ticket with the question in its first commit: that stands if a later one failed."""
    from core.models.core import BoardTask

    return db.query(BoardTask.status).filter(BoardTask.id == task_id).scalar() == "blocked"


def _block(db: Session, task_id: int, run_id: Optional[str], reason: str) -> None:
    task = _still_on(db, task_id, run_id)
    if task is None:
        return
    task.status = "blocked"
    task.blocked_at = datetime.now(timezone.utc)
    task.blocked_reason = reason
    task.lease_until = None
    task.runtime_ref = one_more_stop(task.runtime_ref)
    _tell_the_board(db, task)


def _tell_the_board(db: Session, task: Any) -> None:
    from services.board_events import notify_board_event

    notify_board_event(db, workspace_id=str(task.workspace_id), task_id=task.id, status="blocked",
                       event="task_updated")
    db.commit()
