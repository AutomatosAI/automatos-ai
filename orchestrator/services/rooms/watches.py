"""A report-only Watch on a board ticket, set from a room (PRD-289 §5.3, §5.11).

**What the row carries.** A Watch set in a room's live turn (``modules.tools.discovery.room_watches``) has the
room as its ``origin_chat_id``, the calling agent, a member of the room, as its ``owner_agent_id``, and the
person it was set for in ``created_by``, written by the server from the room's mark in the form a Mission records
its person (``modules.tools.discovery.mission_person``: their Clerk id, else their email on the local edition),
so ``core.auth.actor.resolve_recorded_person`` reads it back on both editions. Its target is a board ticket of
the workspace; its policy only reports (``REPORT_ONLY``); it holds no allowed actions and no action budget.

**Which Watches are a room's** (``is_a_rooms_watch``): those the server marked as a room's when it set them (the
first entry of their ``lineage`` carries ``ROOM_KEY``, ``kept_as_the_rooms``), and any whose origin chat is a room
of their workspace. The mark keeps a Watch the room's when its room is gone.

**Each check** (``services.rooms.watch_runs``) re-checks it as a room's scheduled task is re-checked
(``later_runs.why_it_does_not_run``), and its ticket is still on this workspace's board.

**A room deleted** (``cancel_the_rooms_watches``): its live Watches are cancelled in the deleting transaction.
"""
from __future__ import annotations

import uuid
from typing import Any, Optional

from sqlalchemy import func, update

from config import config
from core.models.watch_enums import LIVE_WATCH_STATUSES, WatchPolicy, WatchStatus
from core.models.watches import Watch
from services.rooms.ids import task_number
from services.rooms.ids import watch_id as parsed_watch_id
from services.rooms.later_runs import LaterRun, is_a_room, why_it_does_not_run

BOARD_TASK = "board_task"
ROOM_KEY = "origin_room"
# The policies that never start work, take an action or wait on a grant (``services.watch_decider.POLICY_TABLE``:
# none acts on a low score or a failure). ``score_and_improve`` re-runs the ticket, so it is not set from a room.
REPORT_ONLY = frozenset({WatchPolicy.RUN_AND_REPORT.value, WatchPolicy.WATCH_CHANGE.value,
                         WatchPolicy.PERSISTENT.value})
NO_ACTION_BUDGET = 0
TICKET_GONE = "the ticket it watches is no longer on this workspace's board"
ROOM_DELETED = "its room was deleted"

_LIVE = tuple(status.value for status in LIVE_WATCH_STATUSES)


def _uuid(value: Any) -> Optional[uuid.UUID]:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


def recorded_person(db: Any, user_pk: int) -> Optional[str]:
    """``user_pk`` as a Watch records its person: their Clerk id, else (the local edition) their email; None
    when they have neither."""
    from core.auth.clerk_person import clerk_id_row
    from core.models.core import User

    row = clerk_id_row(db, int(user_pk))
    clerk = str(row[0] or "").strip() if row else ""
    if clerk:
        return clerk
    email = db.query(User.email).filter(User.id == int(user_pk)).scalar()
    return str(email or "").strip() or None


def the_ticket(db: Any, workspace_id: Any, target_id: Any) -> Any:
    """The board ticket ``target_id`` names on ``workspace_id``'s board, or None (also when ``target_id`` names
    no ticket: ``ids.task_number``)."""
    from core.models.core import BoardTask

    number, workspace = task_number(target_id), _uuid(workspace_id)
    if number is None or workspace is None:
        return None
    return db.query(BoardTask.id).filter(BoardTask.id == number, BoardTask.workspace_id == workspace).first()


def marked_as_the_rooms(watch: Any) -> bool:
    """Whether the Watch carries the server's room mark (``kept_as_the_rooms``), whether or not its room is
    still there."""
    lineage = getattr(watch, "lineage", None)
    first = lineage[0] if isinstance(lineage, list) and lineage else None
    return isinstance(first, dict) and first.get(ROOM_KEY) is True


def is_a_rooms_watch(db: Any, watch: Any) -> bool:
    """Whether ``watch`` is a room's: marked so when it was set (the mark wins, with or without an origin chat:
    a marked Watch with none finds no room on its re-check and is closed), or reporting into a room of its
    workspace. A Watch with no mark and no origin chat is no room's, and nothing is read for it."""
    if marked_as_the_rooms(watch):
        return True
    origin = getattr(watch, "origin_chat_id", None)
    return bool(origin) and is_a_room(db, getattr(watch, "workspace_id", None), origin)


def kept_as_the_rooms(db: Any, watch_id: Any) -> None:
    """A Watch just set in a room, kept as the room's: no allowed actions, and the room's mark on its first
    lineage entry. Flushed, not committed."""
    watch = db.get(Watch, _uuid(watch_id))
    if watch is None:
        return
    lineage = list(watch.lineage or [])
    first = {**(lineage[0] if lineage else {}), ROOM_KEY: True}
    watch.allowed_actions = []
    watch.lineage = [first, *lineage[1:]]
    db.flush()


def this_rooms_watch(db: Any, workspace_id: Any, room_id: Any, watch_id: Any) -> Optional[Watch]:
    """Watch ``watch_id`` when it was set in room ``room_id`` of ``workspace_id``; None otherwise (also when
    ``watch_id`` names no Watch: ``ids.watch_id``)."""
    number = parsed_watch_id(watch_id)
    watch, room = _uuid(number) if number else None, _uuid(room_id)
    if watch is None or room is None:
        return None
    return db.query(Watch).filter(Watch.id == watch, Watch.workspace_id == _uuid(workspace_id),
                                  Watch.origin_chat_id == room).first()


def live_in_the_room(db: Any, workspace_id: Any, room_id: Any) -> int:
    """How many of the room's Watches are live."""
    return int(db.query(func.count(Watch.id)).filter(
        Watch.workspace_id == _uuid(workspace_id), Watch.origin_chat_id == _uuid(room_id),
        Watch.status.in_(_LIVE)).scalar() or 0)


def room_is_watched_full(db: Any, workspace_id: Any, room_id: Any) -> bool:
    """Whether the room holds ``ROOM_MAX_WATCHES`` live Watches already."""
    return live_in_the_room(db, workspace_id, room_id) >= config.ROOM_MAX_WATCHES


def the_watch_run(db: Any, watch: Any) -> LaterRun:
    """A room's Watch as one later run: its room, the person it was set for (read back from ``created_by``), its
    agent."""
    from core.auth.actor import resolve_recorded_person

    origin = getattr(watch, "origin_chat_id", None)
    return LaterRun(workspace_id=str(watch.workspace_id), room_id=str(origin) if origin else None,
                    asker_id=resolve_recorded_person(db, getattr(watch, "created_by", None)),
                    agent_id=getattr(watch, "owner_agent_id", None))


def why_the_watch_does_not_run(db: Any, watch: Any, run: LaterRun) -> Optional[str]:
    """Why a room's Watch is not checked now, in plain words; None when it is: the re-check every room's later
    work has, and its ticket still on this workspace's board."""
    reason = why_it_does_not_run(db, run)
    if reason is not None:
        return reason
    if watch.target_type != BOARD_TASK or the_ticket(db, watch.workspace_id, watch.target_id) is None:
        return TICKET_GONE
    return None


def cancel_the_rooms_watches(db: Any, room: Any) -> None:
    """The room's live Watches cancelled, in the caller's transaction (a room's delete:
    ``services.rooms.manage.delete_room``)."""
    db.execute(update(Watch).where(
        Watch.workspace_id == _uuid(room.workspace_id), Watch.origin_chat_id == room.id, Watch.status.in_(_LIVE),
    ).values(status=WatchStatus.CANCELLED.value, closed_at=func.now(), updated_at=func.now(),
             final_verdict=ROOM_DELETED, version_id=Watch.version_id + 1).execution_options(
        synchronize_session=False))


__all__ = [
    "BOARD_TASK",
    "NO_ACTION_BUDGET",
    "REPORT_ONLY",
    "ROOM_KEY",
    "ROOM_DELETED",
    "TICKET_GONE",
    "cancel_the_rooms_watches",
    "is_a_rooms_watch",
    "kept_as_the_rooms",
    "live_in_the_room",
    "marked_as_the_rooms",
    "recorded_person",
    "room_is_watched_full",
    "the_ticket",
    "the_watch_run",
    "this_rooms_watch",
    "why_the_watch_does_not_run",
]
