"""A room's scheduled task or Watch changed through a route, or named by a tool outside its room (PRD-289 §5.11).

The rule is ``services.rooms.later_work``'s. Here it is applied to one row:

* **A route** (``api/scheduled_tasks.py``: cancel, pause, resume, the status change, delete; ``api/watches.py``:
  read one, cancel): a room's row is read by any member of its room, and changed (cancelled, paused, resumed)
  only by one whose room role may post there, owner or member (``room_change``); anyone else is answered as for a
  row that does not exist. A change made writes the room's audit row (``room:schedule_cancelled``,
  ``room:schedule_paused``, ``room:schedule_resumed``, ``room:watch_cancelled``) with the person as actor, never
  the task's words or the Watch's title, in the same transaction as the change: both are committed, or neither.
  A task resumed is held to the room's cap like a new one (``ROOM_IS_FULL``), a one-shot whose time passed while
  it was paused is due now, and its run is re-checked as every run of a room's task is.
* **A tool outside a room's turn** (``a_rooms_task``, ``a_rooms_watch``): a room's row answers as one that does
  not exist.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from services.rooms.ids import task_number
from services.rooms.ids import watch_id as parsed_watch_id
from services.rooms.later_work import is_a_rooms, kept_rows, reach_of
from services.rooms.schedules import records_a_room

logger = logging.getLogger(__name__)

CANCELLED, PAUSED, ACTIVE = "cancelled", "paused", "active"
ROOM_IS_FULL = "room_full"  # the key of a resume refused at the room's cap (the route answers 409)
VALID = (ACTIVE, CANCELLED, PAUSED)
NOT_FOUND = "Task {task_id} not found"
FOLLOW_UP = "follow_up"  # a person's own (services.scheduled_task_steps.DELIVER_FOLLOW_UP), never a room's
_TASK_SQL = text("SELECT status, origin_chat_id, payload FROM agent_scheduled_tasks "
                 "WHERE id = :id AND workspace_id = CAST(:ws AS uuid) AND deliver_as <> :follow_up")


class NotTheirs(Exception):
    """A room's row the caller may not read or change: answered as one that does not exist."""


@dataclass(frozen=True)
class RoomChange:
    """A change to a room's row the caller may make: the room, and the person who makes it."""

    room_id: str
    person_id: int


def room_change(db: Any, workspace_id: Any, person_id: Optional[int], origin: Any, marked: bool, *,
                runs: bool) -> Optional[RoomChange]:
    """None for a row that is no room's; the change, for a person who may make it (``runs``: a change, which
    needs a room role that may post; else a read); ``NotTheirs`` for anyone else."""
    reach = reach_of(db, workspace_id, person_id, [origin] if origin else [])
    if not is_a_rooms(reach, origin, marked):
        return None
    allowed = reach.runs(origin) if runs else reach.reads(origin)
    if not allowed or not person_id:
        raise NotTheirs()
    return RoomChange(room_id=str(origin), person_id=int(person_id))


def _task_row(db: Any, workspace_id: Any, task_id: Any) -> Any:
    """Task ``task_id``'s row (not a follow-up), or None; an id that names none (``ids.task_number``) is none."""
    number = task_number(task_id)
    if number is None:
        return None
    return db.execute(_TASK_SQL, {"id": number, "ws": str(workspace_id), "follow_up": FOLLOW_UP}).fetchone()


def task_change(db: Any, workspace_id: Any, person_id: Optional[int], task_id: Any,
                status: str) -> Optional[tuple]:
    """``(the change, the task's status before it)`` when task ``task_id`` is a room's and the person may set it
    to ``status`` (any status: a change needs a room role that may post); None for a task that is no room's (or
    none); ``NotTheirs`` otherwise."""
    row = _task_row(db, workspace_id, task_id)
    if row is None:
        return None
    change = room_change(db, workspace_id, person_id, row.origin_chat_id, records_a_room(row), runs=True)
    return None if change is None else (change, row.status)


def a_rooms_task(db: Any, workspace_id: Any, task_id: Any) -> bool:
    """Whether task ``task_id`` of the workspace is a room's (for a tool outside a room's turn: not found)."""
    row = _task_row(db, workspace_id, task_id)
    if row is None:
        return False
    reach = reach_of(db, workspace_id, None, [row.origin_chat_id] if row.origin_chat_id else [])
    return is_a_rooms(reach, row.origin_chat_id, records_a_room(row))


def a_rooms_watch(db: Any, watch: Any) -> bool:
    """Whether ``watch`` is a room's (for a tool outside a room's turn: not found, never shown)."""
    from services.rooms.watches import marked_as_the_rooms

    origin = getattr(watch, "origin_chat_id", None)
    reach = reach_of(db, getattr(watch, "workspace_id", None), None, [origin] if origin else [])
    return is_a_rooms(reach, origin, marked_as_the_rooms(watch))


def a_rooms_watch_id(db: Any, workspace_id: Any, watch_id: Any) -> bool:
    """Whether Watch ``watch_id`` of the workspace is a room's; False for an id that names no Watch
    (``ids.watch_id``)."""
    from services.watch_service import WatchService

    number = parsed_watch_id(watch_id)
    if number is None:
        return False
    watch = WatchService.get_watch(db, workspace_id, number)
    return watch is not None and a_rooms_watch(db, watch)


def watch_change(db: Any, workspace_id: Any, person_id: Optional[int], watch: Any, *,
                 runs: bool = False) -> Optional[RoomChange]:
    """The change to ``watch`` when it is a room's and the person may make it (``runs``: cancel it, which needs a
    room role that may post; else read it); None for a Watch that is no room's; ``NotTheirs`` otherwise."""
    from services.rooms.watches import marked_as_the_rooms

    return room_change(db, workspace_id, person_id, getattr(watch, "origin_chat_id", None),
                       marked_as_the_rooms(watch), runs=runs)


def the_callers_watch(db: Any, ctx: Any, watch: Any, *, runs: bool = False) -> Optional[RoomChange]:
    """``watch_change`` for the person a route's ``ctx`` names (None for a server key or a widget)."""
    from services.rooms.access import caller_person_id

    return watch_change(db, ctx.workspace_id, caller_person_id(db, ctx), watch, runs=runs)


def kept_watches(db: Any, workspace_id: Any, watches: Any, reader_id: Optional[int] = None) -> list:
    """``watches`` as ``reader_id`` may see them (``later_work.kept_rows``): a room's Watch is left out for
    anyone who does not read its room, and for no reader at all (a tool outside a room's turn)."""
    from services.rooms.watches import marked_as_the_rooms

    return kept_rows(db, workspace_id, list(watches), reader_id=reader_id, marked_of=marked_as_the_rooms)


def audited_change(db: Any, workspace_id: Any, change: RoomChange, action: str, details: Mapping[str, Any]) -> bool:
    """The room's audit row for a change made through a route, committed with whatever the change left
    uncommitted; False (logged, the uncommitted part rolled back) when it could not be written."""
    from services.rooms.audit import RoomNotSaved
    from services.rooms.schedules import audited

    try:
        audited(db, workspace_id, change.room_id, change.person_id, action, dict(details))
    except RoomNotSaved:
        db.rollback()
        logger.exception("[rooms] the audit row for %s in room %s could not be written", action, change.room_id)
        return False
    return True


def _the_change(db: Any, ctx: Any, task_id: Any, status: str) -> Optional[tuple]:
    from services.rooms.access import caller_person_id

    workspace_id = getattr(ctx, "workspace_id", None)
    return task_change(db, workspace_id, caller_person_id(db, ctx), task_id, status)


def _task_audit(status: str) -> str:
    from services.rooms.audit import ROOM_SCHEDULE_CANCELLED, ROOM_SCHEDULE_PAUSED, ROOM_SCHEDULE_RESUMED

    return {CANCELLED: ROOM_SCHEDULE_CANCELLED, PAUSED: ROOM_SCHEDULE_PAUSED, ACTIVE: ROOM_SCHEDULE_RESUMED}[status]


def _resume_refused(db: Any, workspace_id: Any, change: RoomChange, task_id: int) -> Optional[Dict[str, Any]]:
    """A room's task resumed, under the room's lock (``_room_status_set``): refused (``ROOM_IS_FULL``) when the
    room holds its cap of live tasks besides it; else a one-shot whose time passed is made due now. Uncommitted."""
    from config import config
    from modules.tools.discovery.room_schedules import ROOM_FULL
    from services.rooms.schedules import due_now_if_missed, room_is_full

    if room_is_full(db, workspace_id, change.room_id, besides=task_id):
        return {"success": False, "error": ROOM_FULL.format(cap=config.ROOM_MAX_SCHEDULED_TASKS), ROOM_IS_FULL: True}
    due_now_if_missed(db, task_id)
    return None


def _room_status_set(db: Any, service: Any, change: RoomChange, task_id: int, status: str) -> Dict[str, Any]:
    """A room's task set to ``status`` and its audit row, in one transaction: both committed, or neither (the
    refusal, or ``NOT_SAVED``); then what follows a status change (``after_status_set``)."""
    from services.rooms.audit import NOT_SAVED
    from services.rooms.schedules import lock_the_room

    workspace_id = service.workspace_id
    if status == ACTIVE:  # the room's lock before the row's, as a new task's count and insert take it
        lock_the_room(db, workspace_id, change.room_id)
    refused = service.set_status_row(task_id, status)
    if refused is None and status == ACTIVE:
        refused = _resume_refused(db, workspace_id, change, task_id)
    if refused is not None:
        db.rollback()
        return refused
    if not audited_change(db, workspace_id, change, _task_audit(status), {"taskId": task_id}):
        return {"success": False, "error": NOT_SAVED}
    return service.after_status_set(task_id, status)


async def task_status_set(db: Any, ctx: Any, task_id: int, status: str) -> Dict[str, Any]:
    """A route's status change (``ScheduledTaskService.update_task_status``, as before for a task that is no
    room's): a room's task is changed only by whom ``room_change`` allows, not found for anyone else, and its
    change and its audit row are committed together (``_room_status_set``)."""
    from services.scheduled_task_service import ScheduledTaskService

    service = ScheduledTaskService(db, ctx.workspace_id)
    if status not in VALID:
        return await service.update_task_status(task_id, status)
    try:
        found = await run_in_threadpool(_the_change, db, ctx, task_id, status)
    except NotTheirs:
        return {"success": False, "error": NOT_FOUND.format(task_id=task_id)}
    if found is None:
        return await service.update_task_status(task_id, status)
    return await run_in_threadpool(_room_status_set, db, service, found[0], task_number(task_id), status)


__all__ = [
    "ACTIVE",
    "CANCELLED",
    "NOT_FOUND",
    "ROOM_IS_FULL",
    "PAUSED",
    "VALID",
    "NotTheirs",
    "RoomChange",
    "a_rooms_task",
    "a_rooms_watch",
    "a_rooms_watch_id",
    "audited_change",
    "kept_watches",
    "room_change",
    "task_change",
    "task_status_set",
    "the_callers_watch",
    "watch_change",
]
