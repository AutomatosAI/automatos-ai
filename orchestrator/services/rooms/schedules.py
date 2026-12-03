"""A scheduled task set from a room (PRD-289 §5.3, §5.11): it runs later under the room's rule and posts back
into the room.

**What the row carries.** A row of ``agent_scheduled_tasks`` set in a room's live turn
(``modules.tools.discovery.room_schedules``) is chat delivery, its ``origin_chat_id`` is the room, and its
``payload`` holds the person it was set for, as their ``users.id``, under one key the server writes
(``ROOM_KEY``: ``{"origin_room": {"asker_id": 12}}``). No model parameter reaches that key: a chat-delivery
row's payload is written by the server alone (``handlers_scheduling.schedule_task``).

**Which rows are a room's** (``is_a_rooms_task``): chat delivery, and either the server's key in its payload or
an origin chat that is a room of its workspace. Any other row runs exactly as before.

**Each run** (``runs_in_its_room``, called by ``ScheduledTaskService._deliver``): the re-check
(``later_runs.why_it_does_not_run``) before anything runs, and before the run is counted (a one-shot counted is
completed: ``ScheduledTaskService.execute_task`` leaves a room's run to be counted here). When it fails, the agent
does not run, nothing is read and nothing is counted: the task is paused (``update_task_status``, so the
scheduler stops firing it) with the reason in ``last_error``, and the agent says so in the room when it is still a
member; a one-shot resumed after its time passed is due now and runs once, through the re-check
(``due_now_if_missed``). When it passes, the agent's run and
its post both run under the room's mark, ``later`` set: the room's rules hold for the run, and the room's door
accepts the post. The run is ``core.read_only_call.reading_only()`` too, as a check-in's calls are: what the
agent reads keeps no side record of its own (a search's log row, a document's ``last_accessed``); the post, the
count, the pause and the audit rows are no such record and are written as before. The agent is told, beside the
task's own words, that its reply is read by the whole room. The re-check is read again at the door just before the
post (``later_runs.checked_before_its_post``): when it fails
there, nothing is posted and the task is paused with the reason.

**A room deleted** (``cancel_the_rooms_tasks``): its live tasks are cancelled in the deleting transaction.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from sqlalchemy import text

from config import config
from core.read_only_call import reading_only
from core.security.room_turn import room_turn
from services.rooms.audit import RoomNotSaved, commit_audited
from services.rooms.ids import task_number
from services.rooms.later_runs import (LaterRun, checked_before_its_post, is_a_room, note_in_the_room, the_room,
                                      why_it_does_not_run)

logger = logging.getLogger(__name__)

ROOM_KEY = "origin_room"
ASKER_KEY = "asker_id"
CHAT = "chat"  # services.scheduled_task_steps.DELIVER_CHAT
FOLLOW_UP = "follow_up"  # services.scheduled_task_steps.DELIVER_FOLLOW_UP: a person's own, never a room's
ORIGIN = "scheduled_task"
PAUSED = "paused"
PAUSED_NOTE = "I paused schedule {task_id} and did not run it: {reason}."
PAUSED_ERROR = "Paused: {reason}."
UNNAMED_ROOM = "this room"
ROOM_RUN_NOTE = ("This is a schedule set in the room {title}. Your reply is posted to that room, where all its "
                 "members read it: write for all of them.")
LIVE = ("active", "paused")
FIRES_CHECKED = 64  # the fires a recurring room schedule's shortest gap is read over (``fires_too_often``)
ONE_SHOT_FORMAT = "%Y-%m-%dT%H:%M:%SZ"  # a one-shot's ``schedule`` text (``scheduled_task_steps.one_shot_time``)

_THIS_ROOMS_TASK_SQL = text("""
    SELECT status FROM agent_scheduled_tasks
    WHERE id = :id AND workspace_id = CAST(:ws AS uuid) AND origin_chat_id = CAST(:room AS uuid)
      AND deliver_as <> :follow_up
""")
_LIVE_IN_THE_ROOM_SQL = text("""
    SELECT COUNT(*) FROM agent_scheduled_tasks
    WHERE workspace_id = CAST(:ws AS uuid) AND origin_chat_id = CAST(:room AS uuid)
      AND status IN ('active', 'paused') AND deliver_as <> :follow_up
      AND (CAST(:besides AS INTEGER) IS NULL OR id <> CAST(:besides AS INTEGER))
""")
_LOCK_THE_ROOM_SQL = text("SELECT id FROM chats WHERE id = CAST(:room AS uuid) AND workspace_id = CAST(:ws AS uuid) "
                          "FOR UPDATE")
_DUE_NOW_SQL = text("""
    UPDATE agent_scheduled_tasks SET schedule = :now_text, next_run_at = :now, updated_at = NOW()
    WHERE id = :id AND task_type = 'one_shot' AND (next_run_at IS NULL OR next_run_at < :now)
""")
_CANCEL_THE_ROOMS_SQL = text("""
    UPDATE agent_scheduled_tasks SET status = 'cancelled', updated_at = NOW()
    WHERE workspace_id = CAST(:ws AS uuid) AND origin_chat_id = CAST(:room AS uuid)
      AND status IN ('active', 'paused') AND deliver_as <> :follow_up
""")
_LAST_ERROR_SQL = text("UPDATE agent_scheduled_tasks SET last_error = :error, updated_at = NOW() WHERE id = :id")

Trigger = Callable[..., Awaitable[None]]


def room_payload(asker_id: int) -> Dict[str, Any]:
    """The payload of a chat-delivery row set in a room: the person it is for, by ``users.id``."""
    return {ROOM_KEY: {ASKER_KEY: int(asker_id)}}


def recorded_asker(task: Any) -> Optional[int]:
    """The person a room's row was set for (its payload's ``ROOM_KEY``), or None when it records none."""
    payload = getattr(task, "payload", None)
    room = payload.get(ROOM_KEY) if isinstance(payload, Mapping) else None
    asker = room.get(ASKER_KEY) if isinstance(room, Mapping) else None
    return asker if isinstance(asker, int) and not isinstance(asker, bool) and asker > 0 else None


def records_a_room(task: Any) -> bool:
    """Whether the row carries the server's room key (``ROOM_KEY``): set in a room, whether or not the room is
    still there."""
    payload = getattr(task, "payload", None)
    return isinstance(payload, Mapping) and ROOM_KEY in payload


def is_a_rooms_task(db: Any, task: Any) -> bool:
    """Whether a fired row is a room's: chat delivery, set in a room (the server's key) or posting back to a room
    of its workspace. A row with no origin chat and no key is no room's, and nothing more is read for it."""
    if (getattr(task, "deliver_as", None) or CHAT) != CHAT:
        return False
    if records_a_room(task):
        return True
    origin = getattr(task, "origin_chat_id", None)
    return bool(origin) and is_a_room(db, task.workspace_id, origin)


def the_later_run(task: Any) -> LaterRun:
    """A room's row as one run: its room, the person it was set for, its agent."""
    origin = getattr(task, "origin_chat_id", None)
    return LaterRun(workspace_id=str(task.workspace_id), room_id=str(origin) if origin else None,
                    asker_id=recorded_asker(task), agent_id=getattr(task, "target_agent_id", None))


def this_rooms_task(db: Any, workspace_id: Any, room_id: Any, task_id: Any) -> Optional[str]:
    """The status of task ``task_id`` when it was set in room ``room_id`` of ``workspace_id``; None when it was
    not (or there is no such task, or ``task_id`` names none: ``ids.task_number``)."""
    number = task_number(task_id)
    if number is None:
        return None
    row = db.execute(_THIS_ROOMS_TASK_SQL, {"id": number, "ws": str(workspace_id), "room": str(room_id),
                                            "follow_up": FOLLOW_UP}).fetchone()
    return row.status if row is not None else None


def live_in_the_room(db: Any, workspace_id: Any, room_id: Any, besides: Optional[int] = None) -> int:
    """How many of the room's scheduled tasks are live, active or paused (a paused one can be resumed), leaving
    out task ``besides``."""
    return int(db.execute(_LIVE_IN_THE_ROOM_SQL, {"ws": str(workspace_id), "room": str(room_id),
                                                  "follow_up": FOLLOW_UP, "besides": besides}).scalar() or 0)


def room_is_full(db: Any, workspace_id: Any, room_id: Any, besides: Optional[int] = None) -> bool:
    """Whether the room holds ``ROOM_MAX_SCHEDULED_TASKS`` live scheduled tasks already (besides task
    ``besides``)."""
    return live_in_the_room(db, workspace_id, room_id, besides) >= config.ROOM_MAX_SCHEDULED_TASKS


def lock_the_room(db: Any, workspace_id: Any, room_id: Any) -> None:
    """The room's ``chats`` row locked FOR UPDATE until the caller's transaction (or savepoint) ends, so two
    turns cannot both count the room below its cap and both add to it."""
    db.execute(_LOCK_THE_ROOM_SQL, {"room": str(room_id), "ws": str(workspace_id)})


def fires_too_often(task_type: Any, schedule: Any, now: Optional[datetime] = None) -> bool:
    """Whether a recurring schedule fires twice within ``ROOM_SCHEDULE_MIN_INTERVAL_MINUTES``: the shortest gap
    between two of its next ``FIRES_CHECKED`` fires (``schedule_util.next_run``, the parsing every schedule uses). A fire
    that cannot be computed counts as too often. A cron the service would refuse anyway is left to its refusal."""
    from services.schedule_util import is_valid_cron, next_run

    if task_type != "recurring" or not is_valid_cron(schedule):
        return False
    least = timedelta(minutes=config.ROOM_SCHEDULE_MIN_INTERVAL_MINUTES)
    fire = next_run(schedule, now=now or datetime.now(timezone.utc))  # the gaps are between fires, not from now
    for _ in range(FIRES_CHECKED):
        following = next_run(schedule, now=fire) if fire is not None else None
        if following is None or following - fire < least:
            return True
        fire = following
    return False


def due_now_if_missed(db: Any, task_id: int) -> None:
    """A one-shot room task resumed after its time passed (it was paused, not run): due now, so the resume runs
    it once, through the re-check. Uncommitted; a one-shot still ahead, or a recurring task, is left as it is."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    db.execute(_DUE_NOW_SQL, {"id": task_id, "now": now, "now_text": now.strftime(ONE_SHOT_FORMAT)})


def audited(db: Any, workspace_id: Any, room_id: Any, actor_id: int, action: str, details: Dict[str, Any]) -> None:
    """The room's audit row for a schedule set or cancelled in it, committed; ``RoomNotSaved`` when it could not
    be written (or the room is gone). ``details`` never carries the task's words."""
    room = the_room(db, workspace_id, room_id)
    if room is None:
        raise RoomNotSaved("the room is gone")
    commit_audited(db, room, actor_user_id=actor_id, action=action, details=details)


def cancel_the_rooms_tasks(db: Any, room: Any) -> None:
    """The room's live scheduled tasks (active or paused) cancelled, in the caller's transaction (a room's
    delete: ``services.rooms.manage.delete_room``). The scheduler drops their jobs on its next reconcile, and a
    job that fires first finds its row no longer active."""
    db.execute(_CANCEL_THE_ROOMS_SQL, {"ws": str(room.workspace_id), "room": str(room.id), "follow_up": FOLLOW_UP})


def room_prompt(task: Any, task_id: int, room: Any) -> str:
    """The agent's prompt for a room's run: the task's own words, as any run's, and the fixed note that the
    reply is the room's. The room's title is quoted (``turn_input.quoted``): a member chose it."""
    from services.rooms.turn_input import TITLE_LIMIT, quoted

    title = quoted(getattr(room, "title", None), TITLE_LIMIT, UNNAMED_ROOM)
    return f"[Scheduled task {task_id}] {task.description}\n\n{ROOM_RUN_NOTE.format(title=title)}"


async def _paused(db: Any, task: Any, task_id: int, run: LaterRun, reason: str, *, noted: bool = True) -> None:
    """The task paused with ``reason`` (the scheduler stops firing it), and, when ``noted``, the agent's note in the
    room."""
    from services.scheduled_task_service import ScheduledTaskService

    logger.warning("[ScheduledTask] room task %d paused, not run: %s", task_id, reason)
    await ScheduledTaskService(db, task.workspace_id).update_task_status(task_id, PAUSED)
    db.execute(_LAST_ERROR_SQL, {"id": task_id, "error": PAUSED_ERROR.format(reason=reason)})
    db.commit()
    if noted:
        note_in_the_room(db, run, PAUSED_NOTE.format(task_id=task_id, reason=reason), origin=ORIGIN,
                         link_type=ORIGIN, link_id=str(task_id))


async def runs_in_its_room(db: Any, task: Any, task_id: int, trigger: Trigger) -> None:
    """Run a room's task (``trigger``: ``ScheduledTaskService._trigger_agent_chat``) under the room's mark,
    ``later`` set, and ``reading_only()``, around both the agent's run and its post, the run counted once the
    re-check passes; or, when
    the re-check fails, pause it and run and count nothing. When the re-check fails again just before the post,
    nothing is posted and the task is paused."""
    from services.scheduled_task_steps import count_the_run

    run = the_later_run(task)
    reason = why_it_does_not_run(db, run)
    if reason is not None:
        await _paused(db, task, task_id, run, reason)
        return
    count_the_run(db, task, task_id)
    db.commit()
    room = the_room(db, run.workspace_id, run.room_id)
    with room_turn(run.mark()), reading_only(), checked_before_its_post(run) as check:
        await trigger(workspace_id=str(task.workspace_id), agent_id=task.target_agent_id,
                      message=room_prompt(task, task_id, room), db=db,
                      origin_chat_id=getattr(task, "origin_chat_id", None), task_id=task_id)
    if check.refused is not None:
        await _paused(db, task, task_id, run, check.refused, noted=False)


__all__ = [
    "ASKER_KEY",
    "LIVE",
    "PAUSED_ERROR",
    "PAUSED_NOTE",
    "ROOM_KEY",
    "ROOM_RUN_NOTE",
    "audited",
    "cancel_the_rooms_tasks",
    "due_now_if_missed",
    "fires_too_often",
    "is_a_rooms_task",
    "live_in_the_room",
    "lock_the_room",
    "recorded_asker",
    "records_a_room",
    "room_is_full",
    "room_payload",
    "room_prompt",
    "runs_in_its_room",
    "the_later_run",
    "this_rooms_task",
]
