"""Erasing a person clears the fields of the rooms they wrote in (PRD-289 Wave 3, US-301).

A room's field entry may repeat a person's words. So when a person is erased, in the same pass as their messages
(``services.workspace_purge._delete_person``, the one place a person's row is deleted), every entry of the
field of each room they wrote in is deleted, and the field of each room they made that the erasure deletes
goes with it. It is blunt on purpose: a field can be rebuilt from what remains in the room.

In this order, in the caller's transaction:

1. **Their rooms are locked and read** (``chats`` rows ``FOR UPDATE``, in id order): every room they made, have
   a membership in, or wrote in, with whether its field may hold entries (``services.rooms.field``'s mark).
   ``erase_person_from_rooms`` locks the same rooms in the same order next, so it takes no new lock. A turn
   that writes into one of these fields locks its row first, so it waits for this transaction.
2. **Their words are erased in rooms** (``services.rooms.erasure.erase_person_from_rooms``, unchanged).
3. **The fields are cleared**: of each marked room they wrote in, and of each marked room they made that is gone
   now. When the field's store does not take it, this raises: the caller's transaction rolls back whole and the
   purge is run again (``workspace_purge``), so their words never stay readable in a field.

A room never marked (no entry was ever kept in its field) is cleared without a call to the store.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Tuple

from sqlalchemy import text

from core.models.rooms import CHAT_KIND_ROOM
from services.rooms.erasure import RoomErasure, erase_person_from_rooms
from services.rooms.field import FIELD_MARK, clear_fields

logger = logging.getLogger(__name__)

_THEIR_ROOMS_LOCKED = text("""
    SELECT c.id,
           COALESCE((c.last_context ->> CAST(:mark AS text)) = 'true', false) AS marked,
           c.user_id = :user AS made,
           EXISTS (SELECT 1 FROM messages m WHERE m.chat_id = c.id AND m.author_user_id = :user) AS wrote
    FROM chats c
    WHERE c.kind = :room
      AND (c.user_id = :user
           OR c.id IN (SELECT chat_id FROM chat_members WHERE user_id = :user)
           OR c.id IN (SELECT chat_id FROM messages WHERE author_user_id = :user))
    ORDER BY c.id
    FOR UPDATE OF c
""")
_STILL_THERE = text("SELECT id FROM chats WHERE id = ANY(CAST(:ids AS uuid[]))")


@dataclass(frozen=True)
class FieldsToClear:
    """The marked rooms they wrote in, and the marked rooms they made (which go if the erasure deletes them)."""

    wrote_in: Tuple[str, ...]
    made: Tuple[str, ...]


def their_rooms(db: Any, user_id: int) -> FieldsToClear:
    """Their rooms locked, and which marked ones a field clearing may concern."""
    rows = db.execute(_THEIR_ROOMS_LOCKED, {"user": user_id, "room": CHAT_KIND_ROOM, "mark": FIELD_MARK}).fetchall()
    marked = [row for row in rows if row.marked]
    return FieldsToClear(wrote_in=tuple(str(row.id) for row in marked if row.wrote),
                         made=tuple(str(row.id) for row in marked if row.made and not row.wrote))


def gone(db: Any, room_ids: Tuple[str, ...]) -> List[str]:
    """Of ``room_ids``, the rooms that no longer exist."""
    if not room_ids:
        return []
    kept = {str(row[0]) for row in db.execute(_STILL_THERE, {"ids": list(room_ids)}).fetchall()}
    return [room_id for room_id in room_ids if room_id not in kept]


def erase_person_and_their_room_fields(db: Any, user_id: int) -> RoomErasure:
    """``erase_person_from_rooms``, with the fields of the rooms they wrote in cleared, and the fields of the
    rooms of theirs it deleted gone, in the same pass. Raises when the field's store does not take it."""
    concerned = their_rooms(db, user_id)
    erased = erase_person_from_rooms(db, user_id)
    cleared = clear_fields([*concerned.wrote_in, *gone(db, concerned.made)])
    if cleared:
        logger.info("[rooms] erased person %s: %d field entr(ies) cleared in their rooms", user_id, cleared)
    return erased


__all__ = ["FieldsToClear", "erase_person_and_their_room_fields", "gone", "their_rooms"]
