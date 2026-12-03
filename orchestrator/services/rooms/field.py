"""A room's shared field, as the room sees it (PRD-289 Wave 3, §5.8, US-301).

The entries live in the field's store (``modules.context.adapters.room_field``), keyed by the room. Here:

* **Which store.** In a turn (async), the platform's shared adapter (``shared_room_field``). From a route or
  the purge (sync), a store of its own for one call (``with_a_store``), as the GDPR erasers use one.
  Without Qdrant (``QDRANT_URL`` empty, the field off in this edition) there is no store, and no room has a
  field.
* **The room's mark** (``chats.last_context['room_field']``, no new column): set under the room's row lock
  and COMMITTED in a step of its own before the first entry is written (``handlers_room_field._written``),
  and kept. A write that fails or is cancelled after that step leaves the room marked, never an entry in an
  unmarked room. So a room with no mark has no entries: a read of its field, the shorter window, a delete and
  an erasure answer it from its row alone and never ask the store. A marked room MAY hold entries: those ask
  the store.
* **Whether the field holds entries** (``field_has_entries``, US-303): the mark (read off the event loop),
  then the store, with the read path's archival test; a turn whose room has entries reads a shorter window of
  the room. A failed read is "no entries".
* **Deleting a room deletes its field** (``delete_with_the_room``): its mark read under the room's row lock,
  before its row goes. A room with no mark goes without a call to the store. For a marked room, when the
  store does not take the delete, the room is kept (``RoomFieldNotDeleted``, a ``RoomNotSaved``: the route
  answers 503 and nothing changed), so no field outlives its room. When the store is configured off
  (``store_configured``) a marked room is deleted without it, with a warning.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Awaitable, Callable, Iterable, List, Optional, Tuple, TypeVar

from sqlalchemy import text

from config import config
from core.models.rooms import CHAT_KIND_ROOM
from services.rooms.audit import RoomNotSaved

logger = logging.getLogger(__name__)

FIELD_MARK = "room_field"
NOT_DELETED = ("The room's shared field could not be deleted just now, so the room was kept. Nothing changed. "
               "Try again in a moment.")
T = TypeVar("T")
_shared_lock = threading.Lock()
_shared: List[Any] = []  # the one RoomField over the platform's shared adapter, once made (F9: indexes once)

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


def store_configured() -> bool:
    """Whether a room's field has a store on this install now: Qdrant configured and the field's backend the
    vector one (the backend ``modules.context.factory`` builds)."""
    return field_on() and getattr(config, "SHARED_CONTEXT_BACKEND", "vector_field") == "vector_field"


def shared_room_field() -> Optional[Any]:
    """The rooms' fields over the platform's shared field adapter (for a turn's own loop), one per process so
    its payload indexes are made once; None when the field is off or its backend is not the vector field."""
    if not field_on():
        return None
    from modules.context.adapters.room_field import RoomField
    from modules.context.adapters.vector_field import VectorFieldSharedContext
    from modules.context.factory import get_shared_context

    shared = get_shared_context()
    inner = getattr(shared, "_inner", shared) if shared is not None else None
    if not isinstance(inner, VectorFieldSharedContext):
        return None
    with _shared_lock:
        if not _shared or _shared[0]._inner is not inner:
            _shared[:] = [RoomField(inner)]
        return _shared[0]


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
    """Whether the room's field may hold entries (its mark; with no mark it holds none); ``lock`` holds the
    room's row until the transaction ends. False for a room that does not exist."""
    statement = _MARKED_LOCKED if lock else _MARKED
    return bool(db.execute(statement, _params(room_id)).scalar())


def mark_the_room(db: Any, room_id: Any) -> bool:
    """Mark the room as having a field, holding its row until the caller commits (a write commits it before
    its first entry is put); False when the room is gone."""
    return db.execute(_MARK, _params(room_id)).first() is not None


async def field_has_entries(db: Any, room_id: Any) -> bool:
    """Whether the room's field holds at least one entry a read would return (US-303): the room's mark first
    (its row, by id), and only for a marked room the store (``RoomField.has_entries``). False when the store
    cannot be reached or does not answer (logged): the turn then reads the room's full window, as before the
    field. The mark is read in a worker thread (a synchronous query), off the event loop."""
    if not await asyncio.to_thread(room_is_marked, db, room_id):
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
    """Before the room's row is deleted (in the same transaction): its row locked and its mark read under that
    lock, so no write can mark it between the read and the delete. A room with no mark has no entries: nothing
    is asked of the store. A marked room's field is deleted; ``RoomFieldNotDeleted`` (the transaction rolled
    back, the room kept) when the store does not take it. With the store configured off a marked room goes
    without it, with a warning."""
    if not room_is_marked(db, room_id, lock=True):
        return
    if not store_configured():
        _warn_store_off([str(room_id)])
        return
    try:
        with_a_store(lambda store: store.delete(str(room_id)))
    except Exception as exc:  # noqa: BLE001 — logged with its trace; the room is kept and the caller told
        logger.exception("[rooms] the field of room %s could not be deleted; the room is kept", room_id)
        db.rollback()
        raise RoomFieldNotDeleted(NOT_DELETED) from exc


def _warn_store_off(marked_rooms: List[str]) -> None:
    """One warning, ids only, when rooms marked as having a field are deleted or erased with the store off."""
    if marked_rooms:
        logger.warning("[rooms] the field's store is off; room(s) %s, marked as having a field, went without it",
                       ", ".join(marked_rooms))


def clear_fields(marked_rooms: Iterable[Any], *, asked_by: Optional[Tuple[Iterable[Any], int]] = None) -> int:
    """Every entry of each of ``marked_rooms``' fields deleted (rooms carrying the mark, read under their row
    locks: a room with no mark has no entries and is not passed), and, with ``asked_by`` (workspaces holding at
    least one marked room, person), every room entry of those workspaces that person's turns wrote; how many.
    With nothing to clear the store is not asked. Raises when the store does not take one: the caller's
    transaction must not complete without it. With the store configured off, nothing is asked of it: the
    marked rooms are named in one warning."""
    rooms: List[str] = [str(room_id) for room_id in dict.fromkeys(marked_rooms)]
    workspaces = [str(w) for w in dict.fromkeys(asked_by[0])] if asked_by else []
    if not rooms and not workspaces:
        return 0
    if not store_configured():
        _warn_store_off(rooms)
        return 0

    async def clear(store: Any) -> int:
        cleared = sum([await store.delete(room) for room in rooms])
        return cleared + sum([await store.delete_asked_by(w, int(asked_by[1])) for w in workspaces])

    return with_a_store(clear)


__all__ = ["FIELD_MARK", "NOT_DELETED", "RoomFieldNotDeleted", "RoomFieldUnavailable", "clear_fields",
           "delete_with_the_room", "field_has_entries", "field_on", "mark_the_room", "room_is_marked", "shared_room_field",
           "store_configured", "with_a_store"]
