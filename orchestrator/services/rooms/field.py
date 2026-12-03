"""A room's shared field, as the room sees it (PRD-289 Wave 3, §5.8, US-301).

The entries live in the field's store (``modules.context.adapters.room_field``), keyed by the room. Here:

* **Which store.** In a turn (async), the platform's shared adapter (``shared_room_field``). From a route or
  the purge (sync), a store of its own for one call (``with_a_store``), as the GDPR erasers use one.
  Without Qdrant (``QDRANT_URL`` empty, the field off in this edition) there is no store, and no room has a
  field.
* **The room's mark** (``chats.last_context['room_field']``, no new column): set, under the room's row lock,
  before the first entry is written, and kept. It says "this room's field may hold entries", so a room
  never written to (every room on an install without the field, and every room until an agent keeps
  something) is deleted and erased without a call to the store, and a turn in it reads no field. The mark
  is set and the entry written while the room's row is locked (``marked_for_a_write``): a delete or an
  erasure, which lock the row first, either sees the mark or finds the room gone.
* **Whether the field holds entries** (``field_has_entries``, US-303): the mark, then one point of the store;
  a turn whose room has entries reads a shorter window of the room. A failed read is "no entries".
* **Deleting a room deletes its field** (``delete_with_the_room``): under the room's row lock, before its
  row goes; when the store does not take the delete, the room is kept (``RoomFieldNotDeleted``, a
  ``RoomNotSaved``: the route answers 503 and nothing changed), so no field outlives its room.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Iterable, List, Optional, TypeVar

from sqlalchemy import text

from config import config
from core.models.rooms import CHAT_KIND_ROOM
from services.rooms.audit import RoomNotSaved

logger = logging.getLogger(__name__)

FIELD_MARK = "room_field"
NOT_DELETED = ("The room's shared field could not be deleted just now, so the room was kept. Nothing changed. "
               "Try again in a moment.")
T = TypeVar("T")

_MARK = text("""
    UPDATE chats
    SET last_context = jsonb_set(COALESCE(last_context, CAST('{}' AS jsonb)), ARRAY[CAST(:mark AS text)],
                                 CAST('true' AS jsonb))
    WHERE id = CAST(:room AS uuid) AND kind = :kind
    RETURNING id
""")
_MARKED = text("""
    SELECT COALESCE((last_context ->> CAST(:mark AS text)) = 'true', false) FROM chats
    WHERE id = CAST(:room AS uuid) AND kind = :kind
""")
_MARKED_LOCKED = text("""
    SELECT COALESCE((last_context ->> CAST(:mark AS text)) = 'true', false) FROM chats
    WHERE id = CAST(:room AS uuid) AND kind = :kind
    FOR UPDATE
""")


class RoomFieldNotDeleted(RoomNotSaved):
    """The store did not take a room's field's delete: the room is kept."""


class RoomFieldUnavailable(RuntimeError):
    """The room has a field but no store answers for it now."""


def field_on() -> bool:
    """Whether this install keeps fields at all (Qdrant is configured)."""
    return bool(config.QDRANT_URL)


def shared_room_field() -> Optional[Any]:
    """The rooms' fields over the platform's shared field adapter (for a turn's own loop); None when the field
    is off or its backend is not the vector field."""
    if not field_on():
        return None
    from modules.context.adapters.room_field import RoomField
    from modules.context.adapters.vector_field import VectorFieldSharedContext
    from modules.context.factory import get_shared_context

    shared = get_shared_context()
    inner = getattr(shared, "_inner", shared) if shared is not None else None
    return RoomField(inner) if isinstance(inner, VectorFieldSharedContext) else None


def with_a_store(work: Callable[[Any], Awaitable[T]]) -> T:
    """Run ``work(room_field)`` on a store of its own, on a loop of its own (a sync caller: a route, the purge),
    and close the store's client after. Raises what ``work`` raises; ``RoomFieldUnavailable`` when the store
    cannot be made."""
    from modules.context.adapters.room_field import RoomField
    from modules.context.adapters.vector_field import VectorFieldSharedContext

    async def run() -> T:
        try:
            inner = VectorFieldSharedContext()
        except RuntimeError as exc:
            raise RoomFieldUnavailable(str(exc)) from exc
        try:
            return await work(RoomField(inner))
        finally:
            await inner._client.aclose()

    return asyncio.run(run())


def room_is_marked(db: Any, room_id: Any, *, lock: bool = False) -> bool:
    """Whether the room's field may hold entries (its mark); ``lock`` holds the room's row until the
    transaction ends. False for a room that does not exist."""
    statement = _MARKED_LOCKED if lock else _MARKED
    return bool(db.execute(statement, _params(room_id)).scalar())


def mark_the_room(db: Any, room_id: Any) -> bool:
    """Mark the room as having a field, holding its row until the caller commits; False when the room is gone."""
    return db.execute(_MARK, _params(room_id)).first() is not None


async def field_has_entries(db: Any, room_id: Any) -> bool:
    """Whether the room's field holds at least one entry (US-303), read cheaply: the room's mark first (its row,
    by id), and only for a marked room one scroll of one point, no payload. False when the store cannot be
    reached or does not answer (logged): the turn then reads the room's full window, as before the field."""
    if not room_is_marked(db, room_id):
        return False
    try:
        store = shared_room_field()
        return bool(store is not None and await store.has_entries(str(room_id)))
    except Exception:  # noqa: BLE001 — logged with its trace; the turn falls back to the full window
        logger.exception("[rooms] whether room %s's field holds entries could not be read", room_id)
        return False


def _params(room_id: Any) -> dict:
    return {"room": str(room_id), "kind": CHAT_KIND_ROOM, "mark": FIELD_MARK}


def delete_with_the_room(db: Any, room_id: Any) -> None:
    """Before the room's row is deleted (in the same transaction): its row locked, and, when it is marked,
    every entry of its field deleted. ``RoomFieldNotDeleted`` (the transaction rolled back, the room kept)
    when the store does not take it."""
    if not room_is_marked(db, room_id, lock=True) or not field_on():
        return
    try:
        with_a_store(lambda store: store.delete(str(room_id)))
    except Exception as exc:  # noqa: BLE001 — logged with its trace; the room is kept and the caller told
        logger.exception("[rooms] the field of room %s could not be deleted; the room is kept", room_id)
        db.rollback()
        raise RoomFieldNotDeleted(NOT_DELETED) from exc


def clear_fields(room_ids: Iterable[Any]) -> int:
    """Every entry of each room's field deleted (the rooms are the caller's, already known to be marked); how
    many. Raises when the store does not take one: the caller's transaction must not complete without it."""
    rooms: List[str] = [str(room_id) for room_id in dict.fromkeys(room_ids)]
    if not rooms or not field_on():
        return 0

    async def clear(store: Any) -> int:
        return sum([await store.delete(room) for room in rooms])

    return with_a_store(clear)


__all__ = ["FIELD_MARK", "NOT_DELETED", "RoomFieldNotDeleted", "RoomFieldUnavailable", "clear_fields",
           "delete_with_the_room", "field_has_entries", "field_on", "mark_the_room", "room_is_marked", "shared_room_field",
           "with_a_store"]
