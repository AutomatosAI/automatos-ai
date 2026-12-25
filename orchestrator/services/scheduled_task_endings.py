"""A scheduled task that was due and did not do its work: what its row keeps and what its conversation is told.

* **A run that failed** (``said_by_the_run``): the agent factory answers a failure and does not raise, so the
  answer is read here. The row keeps the reason in ``last_error``.
* **A one-shot skipped when it was due** (``close_a_skipped_one_shot``): its time does not come again, so it is
  closed with the reason (``SKIPPED_STATUS``), which the calendar and Auto's check-in go on showing. A recurring
  row stays active and runs at its next time.
* **A follow-up due while the workspace is at its spending limit** (``follow_up_waits_at_the_limit``): it is not
  used up. Its row stays active, which the person's list shows as missed.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from services.budgets.errors import stopped_by_limit
from services.scheduled_task_steps import DELIVER_FOLLOW_UP, NOT_DONE, RUN_FAILED, not_done_at_the_limit

logger = logging.getLogger(__name__)

FAILED_STATUSES = frozenset({"error", "failed"})
REASON_CHARS = 500
# A failed run may have done part of its work, so it is never called "not done".
NOT_FINISHED = "This scheduled task did not finish. {reason}"
UNPAID = "Nothing could pay for it when it was due."
SKIPPED_STATUS = "failed"  # only a skipped one-shot has it: a run that failed leaves the status as it was
# "must be one of" is what the route answers 400 for (api/scheduled_tasks.py); any other refusal is a 404.
SKIPPED_IS_OVER = "Task {task_id} was skipped when it was due and will not run: its status must be one of: cancelled"
# A room's one-shot is paused instead: resumed after its time, it is due now and runs once (services.rooms.schedules).
ROOM_SKIPPED_STATUS = "paused"

_LAST_ERROR_SQL = text("UPDATE agent_scheduled_tasks SET last_error = :error, updated_at = NOW() WHERE id = :id")
_CLOSE_SQL = text("UPDATE agent_scheduled_tasks SET status = :status, last_error = :error, updated_at = NOW() "
                  "WHERE id = :id AND status = 'active'")

_IS_SKIPPED_SQL = text("SELECT 1 FROM agent_scheduled_tasks WHERE id = :id AND workspace_id = :ws "
                       "AND status = :skipped AND deliver_as <> :follow_up")


def record_failure(db: Session, task_id: Optional[int], reason: str = RUN_FAILED) -> None:
    """Keep why the last run failed on the row, and commit it."""
    if task_id is None:
        return
    db.execute(_LAST_ERROR_SQL, {"id": task_id, "error": reason})
    db.commit()


def said_by_the_run(db: Session, task_id: Optional[int], agent_id: Any, result: Any) -> str:
    """What the conversation the task came from is told: the agent's answer, or that the run did not finish and why."""
    answer = result if isinstance(result, dict) else {}
    if stopped_by_limit(result):  # PRD-307: not done, and the conversation hears why
        return not_done_at_the_limit(db, task_id, result)
    if str(answer.get("status") or "").lower() in FAILED_STATUSES:
        reason = str(answer.get("error") or RUN_FAILED)[:REASON_CHARS]
        logger.warning("[ScheduledTask] Task %s did not finish: %s", task_id, reason)
        record_failure(db, task_id, reason)
        return NOT_FINISHED.format(reason=reason)
    said = answer.get("result") or answer.get("response") or answer.get("output") or ""
    logger.info("[ScheduledTask] Agent %s completed task: %s", agent_id, str(said)[:200])
    return str(said)


def pause_reason(db: Session, task: Any) -> str:
    """Why the task's agent is paused, as ``skipped_while_paused`` logs it."""
    from services.module_host.module_paused import agent_id_paused

    return str(agent_id_paused(db, getattr(task, "target_agent_id", None)) or RUN_FAILED)


def close_a_skipped_one_shot(db: Session, task: Any, task_id: int, reason: str) -> None:
    """Close a one-shot that was skipped when it was due, saying why on its row and in the conversation it came
    from. A follow-up keeps its own ending (a missed one stays in its person's list)."""
    from services.rooms.schedules import is_a_rooms_task

    if task.task_type != "one_shot" or getattr(task, "deliver_as", None) == DELIVER_FOLLOW_UP:
        return
    in_a_room = is_a_rooms_task(db, task)
    db.execute(_CLOSE_SQL, {"id": task_id, "error": reason[:REASON_CHARS],
                            "status": ROOM_SKIPPED_STATUS if in_a_room else SKIPPED_STATUS})
    db.commit()
    if not in_a_room:
        _tell_its_conversation(db, task, task_id, NOT_DONE.format(reason=reason))


def refused_status_change(db: Session, workspace_id: Any, task_id: int) -> dict:
    """Why a status change touched no row: the task was skipped when it was due, so it can only be cancelled, or it
    is not there."""
    skipped = db.execute(_IS_SKIPPED_SQL, {"id": task_id, "ws": str(workspace_id), "skipped": SKIPPED_STATUS,
                                           "follow_up": DELIVER_FOLLOW_UP}).first()
    error = SKIPPED_IS_OVER.format(task_id=task_id) if skipped else f"Task {task_id} not found"
    return {"success": False, "error": error}


def _tell_its_conversation(db: Session, task: Any, task_id: int, said: str) -> None:
    from services.chat_messenger import deliver_background_message

    origin_chat_id = getattr(task, "origin_chat_id", None)
    if not origin_chat_id:
        return
    deliver_background_message(
        db, workspace_id=str(task.workspace_id), text=said, source={"origin": "scheduled_task"},
        chat_id=str(origin_chat_id), link_type="scheduled_task", link_id=str(task_id),
        author_agent_id=getattr(task, "target_agent_id", None),
    )


def follow_up_waits_at_the_limit(db: Session, task: Any, task_id: int) -> bool:
    """Whether the task is a follow-up due while its workspace is at its spending limit. A limit that cannot be
    read lets it fire; the gate still stands in front of its model call."""
    if getattr(task, "deliver_as", None) != DELIVER_FOLLOW_UP:
        return False
    from services.budgets.holds import limit_reached

    try:
        with db.begin_nested():
            reason = limit_reached(db, task.workspace_id)
    except Exception:  # noqa: BLE001 — logged; the gate at the model call still holds
        logger.exception("[ScheduledTask] the spending limit could not be read for follow-up %s; firing it", task_id)
        return False
    if reason is None:
        return False
    logger.warning("[ScheduledTask] Skipping follow-up %s: %s", task_id, reason)
    return True


__all__ = ["NOT_FINISHED", "SKIPPED_STATUS", "UNPAID", "close_a_skipped_one_shot", "follow_up_waits_at_the_limit",
           "pause_reason", "record_failure", "refused_status_change", "said_by_the_run"]
