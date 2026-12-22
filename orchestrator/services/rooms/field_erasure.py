"""Erasing a person clears the fields of the rooms they wrote in (PRD-289 Wave 3, US-301).

A room's field entry may repeat a person's words. So when a person is erased, in the same pass as their messages
(``services.workspace_purge._delete_person``, the one place a person's row is deleted), every entry of the
field of each room they wrote in is deleted, the field of each room they made that the erasure deletes goes
with it, and every room entry their own turns wrote (``asker_id``), in any room of the workspaces their rooms
are in, goes too. It is blunt on purpose: a field can be rebuilt from what remains in the room.

Only marked rooms are asked of the store. A room's mark is committed before the first entry of its field is
written (``modules.tools.discovery.handlers_room_field._written``), so a room with no mark has no entries, and
a workspace with no marked room holds no entry any turn wrote.

In this order, in the caller's transaction:

1. **Their rooms are locked and read** (``chats`` rows ``FOR UPDATE``, in id order): every room they made, have
   a membership in, or wrote in, with its workspace and its mark (``services.rooms.field``), read under that
   lock; then, in one query, which of their rooms' workspaces hold at least one marked room.
   ``erase_person_from_rooms`` locks the same rooms in the same order next, so it takes no new lock. A turn
   that writes into one of these fields takes its row lock before its put, so it waits for this transaction.
2. **Their words are erased in rooms** (``services.rooms.erasure.erase_person_from_rooms``, unchanged).
3. **The fields are cleared**: of each marked room they wrote in, and of each marked room they made that is
   gone now, and the entries their turns wrote in those workspaces that hold a marked room. With none of
   these, the store is not asked at all. When the field's store does not take it, this raises: the caller's
   transaction rolls back whole and the purge is run again (``workspace_purge``), so their words never stay
   readable in a field. With the store configured off nothing is asked of it (a warning names the marked
   rooms).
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
    SELECT c.id, c.workspace_id,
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
_WORKSPACES_MARKED = text("""
    SELECT DISTINCT workspace_id FROM chats
    WHERE kind = :room AND workspace_id = ANY(CAST(:workspaces AS uuid[]))
      AND COALESCE((last_context ->> CAST(:mark AS text)) = 'true', false)
""")


@dataclass(frozen=True)
class FieldsToClear:
    """The rooms they wrote in, the rooms they made (which go if the erasure deletes them), which of those carry
    the mark (read under their row locks), and the workspaces of all their rooms that hold a marked room."""

    wrote_in: Tuple[str, ...]
    made: Tuple[str, ...]
    marked: Tuple[str, ...] = ()
    marked_workspaces: Tuple[str, ...] = ()


def their_rooms(db: Any, user_id: int) -> FieldsToClear:
    """Their rooms locked, which a field clearing concerns and which of those are marked, and which of their
    rooms' workspaces hold a marked room."""
    rows = db.execute(_THEIR_ROOMS_LOCKED, {"user": user_id, "room": CHAT_KIND_ROOM, "mark": FIELD_MARK}).fetchall()
    return FieldsToClear(wrote_in=tuple(str(row.id) for row in rows if row.wrote),
                         made=tuple(str(row.id) for row in rows if row.made and not row.wrote),
                         marked=tuple(str(row.id) for row in rows if row.marked and (row.wrote or row.made)),
                         marked_workspaces=workspaces_marked(db, [row.workspace_id for row in rows]))


def workspaces_marked(db: Any, workspace_ids: List[Any]) -> Tuple[str, ...]:
    """Of ``workspace_ids``, those holding at least one marked room (one query; none asked, none answered)."""
    wanted = list(dict.fromkeys(str(w) for w in workspace_ids if w is not None))
    if not wanted:
        return ()
    rows = db.execute(_WORKSPACES_MARKED, {"room": CHAT_KIND_ROOM, "workspaces": wanted, "mark": FIELD_MARK})
    return tuple(str(row[0]) for row in rows.fetchall())


def gone(db: Any, room_ids: Tuple[str, ...]) -> List[str]:
    """Of ``room_ids``, the rooms that no longer exist."""
    if not room_ids:
        return []
    kept = {str(row[0]) for row in db.execute(_STILL_THERE, {"ids": list(room_ids)}).fetchall()}
    return [room_id for room_id in room_ids if room_id not in kept]


def erase_person_and_their_room_fields(db: Any, user_id: int) -> RoomErasure:
    """``erase_person_from_rooms``, with the fields of the marked rooms they wrote in cleared, the fields of the
    marked rooms of theirs it deleted gone, and the room entries their turns wrote in those workspaces holding a
    marked room deleted, in the same pass. With no marked room among these the store is not asked. Raises
    when the field's store does not take it."""
    concerned = their_rooms(db, user_id)
    erased = erase_person_from_rooms(db, user_id)
    marked = set(concerned.marked)
    rooms = [room for room in (*concerned.wrote_in, *gone(db, concerned.made)) if room in marked]
    cleared = clear_fields(rooms, asked_by=(concerned.marked_workspaces, user_id))
    if cleared:
        logger.info("[rooms] erased person %s: %d field entr(ies) cleared in their rooms", user_id, cleared)
    return erased


__all__ = ["FieldsToClear", "erase_person_and_their_room_fields", "gone", "their_rooms", "workspaces_marked"]
