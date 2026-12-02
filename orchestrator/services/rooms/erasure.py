"""Erasing a person, in rooms (PRD-289 Wave 1, §5.11, US-109).

Erasure removes the TEXT of a person's messages in rooms and leaves a "removed" line; it never deletes a
room other people are in. The schema would do otherwise on its own when the ``users`` row goes:
``chats.user_id`` (a room's creator) is ON DELETE CASCADE, so the whole room would go with its creator;
``chat_members.user_id`` is CASCADE; ``messages.author_user_id`` is SET NULL, which keeps the words.

So :func:`erase_person_from_rooms` runs before the ``users`` row is deleted, in the same transaction, and
never commits. In this order:

1. **The rooms they created.** One with another active person member passes to that person
   (``chats.user_id``): a room owner first, else the longest-standing member. One where they were the
   only person is deleted (its messages and members with it).
2. **Their messages in rooms.** ``parts`` becomes exactly ``[{"type": "removed"}]``
   (``MESSAGE_PART_REMOVED``), ``attachments`` empty; ``mentions``, ``author_user_id`` and the retrieval
   and context traces are cleared. The row, its place and its replies stay.
3. **Mentions of them** in other people's messages: their ``{"type": "user", "id"}`` entries go; a list
   left empty is NULL, as a message with no mentions is.
4. **Their memberships** are deleted.

Their personal chats are left to the ``users`` row's cascade, exactly as erasure treats them today.
The room routes pass ``parts`` through unchanged and Studio draws the removed line.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sqlalchemy import text

from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, MENTION_USER

logger = logging.getLogger(__name__)

MESSAGE_PART_REMOVED = "removed"
REMOVED_PARTS = json.dumps([{"type": MESSAGE_PART_REMOVED}])

_THEIR_ROOMS = text("SELECT id FROM chats WHERE user_id = :user AND kind = :room ORDER BY created_at, id")
# Another active person member: a room owner first, else the longest-standing.
_HEIR = text("""
    SELECT user_id FROM chat_members
    WHERE chat_id = :chat AND user_id IS NOT NULL AND user_id <> :user AND left_at IS NULL
    ORDER BY (role = :owner) DESC, created_at ASC, id ASC
    LIMIT 1
""")
_HAND_OVER = text("UPDATE chats SET user_id = :heir WHERE id = :chat")
_DELETE_ROOM = text("DELETE FROM chats WHERE id = :chat AND kind = :room")
_REMOVE_THEIR_WORDS = text("""
    UPDATE messages AS m
    SET parts = CAST(:removed AS jsonb), attachments = CAST('[]' AS jsonb), mentions = NULL,
        author_user_id = NULL, retrieval_context = NULL, context_trace = NULL
    FROM chats AS c
    WHERE c.id = m.chat_id AND c.kind = :room AND m.author_user_id = :user
""")
_REMOVE_MENTIONS_OF_THEM = text("""
    UPDATE messages
    SET mentions = (
        SELECT jsonb_agg(entry ORDER BY place)
        FROM jsonb_array_elements(messages.mentions) WITH ORDINALITY AS listed(entry, place)
        WHERE NOT (entry @> CAST(:them AS jsonb))
    )
    WHERE mentions IS NOT NULL AND mentions @> CAST(:mentioned AS jsonb)
""")
_DELETE_MEMBERSHIPS = text("DELETE FROM chat_members WHERE user_id = :user")


@dataclass(frozen=True)
class RoomErasure:
    """What erasing one person did in rooms: counts, for the erasure's result and its log."""

    rooms_handed_over: int = 0
    rooms_deleted: int = 0
    messages_removed: int = 0
    mentions_removed: int = 0
    memberships_deleted: int = 0

    def counts(self) -> Dict[str, int]:
        """The non-zero counts, by name."""
        return {name: value for name, value in vars(self).items() if value}


def _heir(db: Any, chat_id: Any, user_id: int) -> Optional[int]:
    row = db.execute(_HEIR, {"chat": chat_id, "user": user_id, "owner": MEMBER_ROLE_OWNER}).first()
    return int(row[0]) if row is not None else None


def _settle_their_rooms(db: Any, user_id: int) -> List[int]:
    """Each room they created passes to an heir, or is deleted; ``[handed over, deleted]``."""
    settled = [0, 0]
    for (chat_id,) in db.execute(_THEIR_ROOMS, {"user": user_id, "room": CHAT_KIND_ROOM}).fetchall():
        heir = _heir(db, chat_id, user_id)
        if heir is not None:
            db.execute(_HAND_OVER, {"heir": heir, "chat": chat_id})
            settled[0] += 1
        else:
            db.execute(_DELETE_ROOM, {"chat": chat_id, "room": CHAT_KIND_ROOM})
            settled[1] += 1
    return settled


def _mention_of(user_id: int) -> Dict[str, str]:
    them = {"type": MENTION_USER, "id": int(user_id)}
    return {"them": json.dumps(them), "mentioned": json.dumps([them])}


def erase_person_from_rooms(db: Any, user_id: int) -> RoomErasure:
    """Erase ``user_id`` from every room, before their ``users`` row is deleted, in the caller's
    transaction (flushed by the statements, never committed). See the module docstring."""
    handed_over, deleted = _settle_their_rooms(db, user_id)
    removed = db.execute(_REMOVE_THEIR_WORDS, {"removed": REMOVED_PARTS, "room": CHAT_KIND_ROOM,
                                               "user": user_id}).rowcount or 0
    unmentioned = db.execute(_REMOVE_MENTIONS_OF_THEM, _mention_of(user_id)).rowcount or 0
    left = db.execute(_DELETE_MEMBERSHIPS, {"user": user_id}).rowcount or 0
    erased = RoomErasure(rooms_handed_over=handed_over, rooms_deleted=deleted, messages_removed=removed,
                         mentions_removed=unmentioned, memberships_deleted=left)
    if erased.counts():
        logger.info("[rooms] erased person %s from rooms: %s", user_id, erased.counts())
    return erased


__all__ = ["MESSAGE_PART_REMOVED", "REMOVED_PARTS", "RoomErasure", "erase_person_from_rooms"]
