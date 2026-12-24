"""The scheduler's steps that need no service object (PRD-252 split them out of
``scheduled_task_service``): what a scheduling request may ask for, what
scheduling says it did, and what firing a row does to it and to the board.

PRD-252 R4: a schedule's id never follows a '#', which now means a ticket's
number; the ticket a board-delivery row files is named by its own number.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from services.schedule_util import is_valid_cron

logger = logging.getLogger(__name__)

DELIVER_CHAT = "chat"              # PRD-77: open a chat with the target agent
DELIVER_BOARD_TASK = "board_task"  # file a board ticket (assigned, or Inbox)
DELIVERY_MODES = (DELIVER_CHAT, DELIVER_BOARD_TASK)
# PRD-268 W3: a person's follow-up, fired once in the check-in lane. Not in DELIVERY_MODES:
# only services/proactive/follow_ups.py inserts one, never create_task or platform_schedule_task.
DELIVER_FOLLOW_UP = "follow_up"
REVIEW_MODES = ("auto", "human", "llm")
# PRD-299 wave 3: a row a server key scheduled records the key (``sdk:<key id>``) as its maker in
# ``created_by_user_id``; the ticket it files is the key's, as a ticket the key files itself is.
KEY_MAKER_PREFIX = "sdk:"
# What a failed run stores in ``last_error`` (the detail is in the log); a later run clears it.
RUN_FAILED = "The last run failed. The server log has the detail."
# What the conversation it came from reads when the workspace's spending limit stopped it (PRD-307).
NOT_DONE = "This scheduled task was not done. {reason}"


def request_error(
    task_type: str, deliver_as: str, created_by_agent_id: Optional[int], created_by_user_id: Optional[str],
    target_agent_id: Optional[int], payload: Dict[str, Any],
) -> Optional[str]:
    """Why a scheduling request cannot be taken as asked, or None."""
    if task_type not in ("one_shot", "recurring"):
        return "task_type must be 'one_shot' or 'recurring'"
    if deliver_as not in DELIVERY_MODES:
        return f"deliver_as must be one of: {', '.join(DELIVERY_MODES)}"
    if created_by_agent_id is None and not created_by_user_id:
        return "A creator is required (an agent or a user)"
    if deliver_as == DELIVER_CHAT and target_agent_id is None:
        return "Chat delivery needs a target agent"
    if deliver_as == DELIVER_BOARD_TASK and not str(payload.get("title") or "").strip():
        return "A board task needs a title"
    return None


def made_by_a_key(created_by_user_id: Any) -> bool:
    """Whether a scheduled row's maker is a server key (PRD-299): no person, so no operator's consent."""
    return isinstance(created_by_user_id, str) and created_by_user_id.startswith(KEY_MAKER_PREFIX)


def _filed_by(created_by_user_id: Any, created_by_agent_id: Any) -> tuple:
    """(created_by_type, created_by_id) of the ticket a fired row files: the key's, a person's or its agent's."""
    from core.auth.server_key_gate import API_KEY_FILER

    if made_by_a_key(created_by_user_id):
        return API_KEY_FILER, created_by_user_id
    return ("user" if created_by_user_id else "agent"), str(created_by_user_id or created_by_agent_id or "")


def one_shot_time(schedule: str) -> datetime:
    return datetime.fromisoformat(schedule.replace("Z", "+00:00"))


def schedule_error(task_type: str, schedule: str) -> Optional[str]:
    """Why ``schedule`` is not a time this task can fire at, or None."""
    if task_type == "one_shot":
        try:
            if one_shot_time(schedule) <= datetime.now(timezone.utc):
                return "Schedule datetime must be in the future"
        except (ValueError, TypeError):
            return f"Invalid ISO datetime: {schedule}. Use format: 2026-03-11T09:00:00Z"
        return None
    # Validate with the shared cron util (croniter — standard crontab
    # semantics, the same the calendar and firing use post-PRD-162).
    if not is_valid_cron(schedule):
        return f"Invalid cron expression: {schedule}. Use 5-field format: '0 9 * * 1' (minute hour dom month dow)"
    return None


def scheduled_message(
    task_id: int, task_type: str, deliver_as: str, payload: Dict[str, Any], target_name: Optional[str],
) -> str:
    """What scheduling says it did. PRD-252 R4: a schedule's id never follows a
    '#', which now means a ticket's number (the ticket it files gets its own)."""
    if deliver_as == DELIVER_BOARD_TASK:
        where = f"assigned to '{target_name}'" if target_name else "in the Inbox"
        return f"Scheduled {task_type} board task (schedule {task_id}) '{payload['title']}' — filed {where} when it fires"
    return f"Scheduled {task_type} task (schedule {task_id}) for agent '{target_name or 'unknown'}'"


def skipped_for_credits(db: Session, task: Any, task_id: int) -> bool:
    """No background burn (PRD-222 FR-17, on credits since PRD-265 US-004): a
    scheduled task fires only when something other than the trial can pay for it
    (``services.credits.routing.background_allowed`` — the local edition always
    can). Visible skip, never silent."""
    try:
        from services.unpaid_work_notice import background_allowed_or_say

        if not background_allowed_or_say(db, task.workspace_id):
            logger.warning(
                "[ScheduledTask] Skipping task %d — workspace %s has nothing but the trial "
                "to pay for background work",
                task_id, task.workspace_id,
            )
            return True
    except Exception:  # noqa: BLE001 — a failed check never stops a schedule; the call gate still holds
        logger.warning("[ScheduledTask] credit check failed for task %d; firing it", task_id, exc_info=True)
    return False


def skipped_while_paused(db: Session, task: Any, task_id: int) -> bool:
    """A scheduled task whose agent its module paused does not fire (PRD-290 US-103): visible in the log, and the
    row stays active, so it fires again once the module is on."""
    from services.module_host.module_paused import agent_id_paused

    paused = agent_id_paused(db, getattr(task, "target_agent_id", None))
    if paused is None:
        return False
    logger.warning("[ScheduledTask] Skipping task %d: %s", task_id, paused)
    return True


def count_the_run(db: Session, task: Any, task_id: int) -> None:
    """Record the run, clearing an earlier run's ``last_error``; a row that reached max_runs, or a one-shot, is
    completed."""
    db.execute(
        text("""
            UPDATE agent_scheduled_tasks
            SET run_count = run_count + 1,
                last_run_at = NOW(),
                last_error = NULL,
                updated_at = NOW()
            WHERE id = :id
        """),
        {"id": task_id},
    )
    if task.max_runs and (task.run_count + 1) >= task.max_runs:
        _complete(db, task_id)
        _unschedule(task_id)
    if task.task_type == "one_shot":
        _complete(db, task_id)


def not_done_at_the_limit(db: Session, task_id: Optional[int], result: Dict[str, Any]) -> str:
    """The workspace's spending limit stopped the run (PRD-307): the row says so in ``last_error``. Returns what the
    conversation it came from is told."""
    reason = str(result.get("error") or "")
    logger.warning("[ScheduledTask] Task %s was not done: %s", task_id, reason)
    if task_id is not None:
        db.execute(text("UPDATE agent_scheduled_tasks SET last_error = :error, updated_at = NOW() WHERE id = :id"),
                   {"id": task_id, "error": reason})
        db.commit()
    return NOT_DONE.format(reason=reason)


def _complete(db: Session, task_id: int) -> None:
    db.execute(
        text("""
            UPDATE agent_scheduled_tasks
            SET status = 'completed', updated_at = NOW()
            WHERE id = :id
        """),
        {"id": task_id},
    )


def _unschedule(task_id: int) -> None:
    """Remove a completed row's job from the scheduler."""
    try:
        from services.scheduler import get_unified_scheduler
        sched = get_unified_scheduler()
        if sched.apscheduler:
            sched.apscheduler.remove_job(f"scheduled_task_{task_id}")
    except Exception:  # noqa: BLE001 — the reconcile tick drops a completed row's job too
        logger.debug("[ScheduledTask] could not remove the job for task %d", task_id, exc_info=True)


def ticket_for(task: Any, task_id: int) -> Any:
    """The board ticket a fired board-delivery row files (not yet added)."""
    from core.models.core import BoardTask
    from services.board_sla import PRIORITY_SLA_HOURS, sla_deadline_for
    from services.cli_ticket_lane import source_id_for

    payload = task.payload if isinstance(getattr(task, "payload", None), dict) else {}
    description = str(task.description or "").strip()
    first_line = description.splitlines()[0] if description else "Scheduled task"
    title = (str(payload.get("title") or "").strip() or first_line)[:255]
    priority = payload.get("priority") if payload.get("priority") in PRIORITY_SLA_HOURS else "medium"
    review_mode = payload.get("review_mode") if payload.get("review_mode") in REVIEW_MODES else "auto"
    assigned_agent_id = getattr(task, "target_agent_id", None)
    filer, filed_by = _filed_by(getattr(task, "created_by_user_id", None), getattr(task, "created_by_agent_id", None))
    now = datetime.now(timezone.utc)
    return BoardTask(
        workspace_id=task.workspace_id,
        title=title,
        description=description or title,
        priority=priority,
        review_mode=review_mode,
        assigned_agent_id=assigned_agent_id,
        status="assigned" if assigned_agent_id else "inbox",
        created_by_type=filer,
        created_by_id=filed_by,
        source_type="scheduled_task",
        source_id=source_id_for("task", task_id, now),
        tags=[str(t) for t in (payload.get("tags") or []) if t],
        sla_deadline=sla_deadline_for(priority, now=now),
    )


def tell_the_chat(db: Session, task: Any, ticket: Any) -> None:
    """Say in the chat that scheduled it that the ticket was filed (PRD-252 R4: by its number)."""
    origin_chat_id = getattr(task, "origin_chat_id", None)
    if not origin_chat_id:
        return
    from services.chat_messenger import deliver_background_message
    from services.ticket_numbers import ticket_label

    deliver_background_message(
        db, workspace_id=str(task.workspace_id),
        text=f"Filed board {ticket_label(ticket)}: {ticket.title}",
        source={"origin": "scheduled_task"}, chat_id=str(origin_chat_id),
        link_type="board_task", link_id=str(ticket.id),
        # PRD-289: the agent that scheduled it says so; in a room, only as an active member.
        author_agent_id=getattr(task, "created_by_agent_id", None),
    )
