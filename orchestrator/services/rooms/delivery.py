"""Who on a workspace's stream receives a room's event (PRD-289 Wave 1, §5.7, US-107).

The board stream (``services.board_events.board_event_stream``) is one per signed-in tab or phone,
filtered by workspace. A room's event (``room_changed``) must reach the room's members only, so the
stream asks here, on the server, before it sends one:

* **Who is listening** is resolved once, when the stream opens (``room_listener``): the caller's
  ``users.id`` when the caller is a person, else none. A server key or a publishable key (any SDK
  key, whatever its scope), the instance's env API key, a widget turn and a caller with no principal
  are no person, and receive no room's event. The request's database session is never kept: the
  listener holds plain values and the request's frozen context.
* **Whether they receive this event** is read fresh for every room event
  (``may_receive_room_event``), with no cache, so a person removed from the room or from the
  workspace stops receiving at once. They receive it only when rooms are on (``ROOMS_ENABLED``),
  they hold an ACTIVE membership of the room, in this workspace, and they are still active in the
  workspace: the same read ``services.rooms.access.room_for_member`` makes, through the permission
  gate's own lanes (``ACTIVE_IN_WORKSPACE``).
* **The people a change took the room from** (``services.rooms.departures``: a deleted room, a member removed or
  gone) are named in that one event by the server. They receive it with no membership left to read, while they are
  still active in the workspace; the next event of the room no longer reaches them.
* **Off the event loop.** Each read runs in a worker thread on a session of its own, always closed
  (the ``consumers.chatbot.turn_notes`` pattern). Any error drops the event (fail closed) and is
  logged; it never ends the stream.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from typing import Any, FrozenSet, Optional

from config import config
from core.auth.principal import resolve_user_pk
from core.auth.server_key_gate import is_server_key
from core.auth.workspace_permission import workspace_permission_granted
from core.security.surface import keyed_turn
from services.rooms.access import ACTIVE_IN_WORKSPACE
from services.rooms.members import person_membership

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoomListener:
    """Who listens on one stream: its workspace, the person's ``users.id`` (None for a caller that is
    no person), and the request's context, which the workspace check reads lane by lane. Plain values
    only: no database session."""

    workspace_id: str
    user_id: Optional[int]
    ctx: Any


def _open_session() -> Any:
    """A short-lived session of its own; the caller closes it."""
    from core.database.database import SessionLocal

    return SessionLocal()


def _persons_id(db: Any, ctx: Any) -> Optional[int]:
    """The caller's ``users.id``, or None for a caller that is no person: an SDK key (server or
    publishable), a widget turn, a caller with no principal, or one no ``users`` row names (the env
    API key)."""
    if ctx is None or is_server_key(ctx) or keyed_turn() or getattr(ctx, "user", None) is None:
        return None
    return resolve_user_pk(db, ctx)


def listener_for(db: Any, ctx: Any) -> RoomListener:
    """The stream's listener for ``ctx``: no person when rooms are off, so no read is made."""
    user_id = _persons_id(db, ctx) if config.ROOMS_ENABLED else None
    return RoomListener(workspace_id=str(getattr(ctx, "workspace_id", "")), user_id=user_id, ctx=ctx)


def _listener_in_own_session(ctx: Any) -> RoomListener:
    """``listener_for`` on a session of its own, always closed; on an error, no person (logged)."""
    db = _open_session()
    try:
        return listener_for(db, ctx)
    except Exception:  # noqa: BLE001 - fail closed: the board stream opens, no room's event reaches it
        logger.exception("[rooms] could not resolve the stream's listener; it receives no room's event")
        return RoomListener(workspace_id=str(getattr(ctx, "workspace_id", "")), user_id=None, ctx=ctx)
    finally:
        db.close()


async def room_listener(ctx: Any) -> RoomListener:
    """Who listens on the stream ``ctx`` opens, resolved once, off the event loop."""
    return await asyncio.to_thread(_listener_in_own_session, ctx)


def receives_room_event(db: Any, listener: Optional[RoomListener], chat_id: Any) -> bool:
    """Whether ``listener`` may receive room ``chat_id``'s event: rooms are on, the listener is a
    person with an active membership of the room in their own workspace, and still active in it."""
    if not _may_ask(listener):
        return False
    try:
        room = chat_id if isinstance(chat_id, uuid.UUID) else uuid.UUID(str(chat_id))
    except (TypeError, ValueError, AttributeError):
        return False
    member = person_membership(db, room, listener.user_id)
    if member is None or str(member.workspace_id) != listener.workspace_id:
        return False
    return _still_in_the_workspace(db, listener)


def _still_in_the_workspace(db: Any, listener: RoomListener) -> bool:
    return workspace_permission_granted(db, listener.ctx, ACTIVE_IN_WORKSPACE)


def _may_ask(listener: Optional[RoomListener]) -> bool:
    """Rooms are on and the listener is a person: otherwise no read is worth making."""
    return bool(config.ROOMS_ENABLED) and listener is not None and listener.user_id is not None


def _receives_in_own_session(listener: RoomListener, chat_id: Any, lost_by: FrozenSet[int]) -> bool:
    """``receives_room_event`` on a session of its own, always closed; for a listener this event says lost the room,
    whether they are still in the workspace. An error drops the event."""
    db = _open_session()
    try:
        if listener.user_id in lost_by:
            return _still_in_the_workspace(db, listener)
        return receives_room_event(db, listener, chat_id)
    except Exception:  # noqa: BLE001 - fail closed: the event is dropped, the stream goes on
        logger.exception("[rooms] membership read failed for room %s; its event is dropped", chat_id)
        return False
    finally:
        db.close()


async def may_receive_room_event(listener: Optional[RoomListener], chat_id: Any,
                                 lost_by: FrozenSet[int] = frozenset()) -> bool:
    """Whether this stream's listener receives room ``chat_id``'s event, read now, off the event
    loop, on a session opened and closed for this event alone. ``lost_by``: the people this event names as
    having lost the room (``services.rooms.departures.lost_by``), an event of the listener's own workspace
    (the stream checks that first). Any failure is False (logged)."""
    if not _may_ask(listener):
        return False
    try:
        return await asyncio.to_thread(_receives_in_own_session, listener, chat_id, lost_by)
    except Exception:  # noqa: BLE001 - fail closed: the event is dropped, the stream goes on
        logger.exception("[rooms] membership check failed for room %s; its event is dropped", chat_id)
        return False


__all__ = [
    "RoomListener",
    "listener_for",
    "may_receive_room_event",
    "receives_room_event",
    "room_listener",
]
