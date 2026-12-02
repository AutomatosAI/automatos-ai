"""Erasing a person, in rooms (PRD-289 Wave 1, §5.11, US-109).

Erasure removes the TEXT of a person's messages in rooms and leaves a "removed" line; it never deletes a
room other people are in. The schema would do otherwise on its own when the ``users`` row goes:
``chats.user_id`` (a room's creator) is ON DELETE CASCADE, so the whole room would go with its creator;
``chat_members.user_id`` is CASCADE; ``messages.author_user_id`` is SET NULL, which keeps the words.

So :func:`erase_person_from_rooms` runs before the ``users`` row is deleted, in the same transaction, and
never commits. In this order:

1. **Their memberships** are deleted.
2. **The rooms they created.** One where another person is still an active member stays; one where
   they were the only person is deleted (its messages and members with it).
3. **A room owner.** In every room they were in or created that stays, the routes' rule for leaving
   (``services.rooms.manage``) holds: with people left in the room and no room owner among them, the
   longest-standing of them becomes its owner. "People" are active members still active in the room's
   workspace (they own it or hold an active ``workspace_members`` row), as the room routes show them;
   if an owner remains, nothing is promoted.
4. **The creator's row** (``chats.user_id``) of a room they created passes to an heir: an active
   member, the people active in the workspace first, a room owner before the longest-standing.
5. **Their messages in rooms.** ``parts`` becomes exactly ``[{"type": "removed"}]``
   (``MESSAGE_PART_REMOVED``), ``attachments`` empty; ``mentions``, ``author_user_id`` and the retrieval
   and context traces are cleared. The row, its place and its replies stay.
6. **Mentions of them** in other people's messages: their ``{"type": "user", "id"}`` entries go; a list
   left empty is NULL, as a message with no mentions is.

Erasure never deletes a ``users`` row on the local edition (``workspace_purge``), so the workspace check
is never the one-person edition's "everyone is active".

Their personal chats are left to the ``users`` row's cascade, exactly as erasure treats them today.
The room routes pass ``parts`` through unchanged and Studio draws the removed line.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text

from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, MENTION_USER

logger = logging.getLogger(__name__)

MESSAGE_PART_REMOVED = "removed"
REMOVED_PARTS = json.dumps([{"type": MESSAGE_PART_REMOVED}])

_THEIR_ROOMS = text("SELECT id FROM chats WHERE user_id = :user AND kind = :room ORDER BY created_at, id")
# Every statement below reads a room's people as ``m`` (an active person member) in ``c`` (the room). One
# is "active in the workspace" as ``core.auth.person`` decides who may open it: they own the room's
# workspace or hold an active ``workspace_members`` row in it.
_ANYONE_ELSE = text("""
    SELECT 1 FROM chat_members m
    WHERE m.chat_id = :chat AND m.user_id IS NOT NULL AND m.left_at IS NULL AND m.user_id <> :user
    LIMIT 1
""")
# The routes' hand-over: with no room owner among the people active in the workspace, the longest-standing
# of them becomes one.
_PROMOTE = text("""
    WITH people AS (
        SELECT m.id, m.role, m.created_at
        FROM chat_members m JOIN chats c ON c.id = m.chat_id
        WHERE m.chat_id = :chat AND m.user_id IS NOT NULL AND m.left_at IS NULL
          AND (EXISTS (SELECT 1 FROM workspaces w WHERE w.id = c.workspace_id AND w.owner_id = m.user_id)
               OR EXISTS (SELECT 1 FROM workspace_members wm WHERE wm.workspace_id = c.workspace_id
                          AND wm.user_id = m.user_id AND wm.is_active = true))
    )
    UPDATE chat_members SET role = :owner
    WHERE id = (SELECT id FROM people ORDER BY created_at ASC, id ASC LIMIT 1)
      AND NOT EXISTS (SELECT 1 FROM people WHERE role = :owner)
""")
# The creator's row: the people active in the workspace first, a room owner before the longest-standing.
_HEIR = text("""
    SELECT m.user_id
    FROM chat_members m JOIN chats c ON c.id = m.chat_id
    WHERE m.chat_id = :chat AND m.user_id IS NOT NULL AND m.left_at IS NULL AND m.user_id <> :user
    ORDER BY (EXISTS (SELECT 1 FROM workspaces w WHERE w.id = c.workspace_id AND w.owner_id = m.user_id)
              OR EXISTS (SELECT 1 FROM workspace_members wm WHERE wm.workspace_id = c.workspace_id
                         AND wm.user_id = m.user_id AND wm.is_active = true)) DESC,
             (m.role = :owner) DESC, m.created_at ASC, m.id ASC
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
_DELETE_MEMBERSHIPS = text("DELETE FROM chat_members WHERE user_id = :user RETURNING chat_id, left_at")


@dataclass(frozen=True)
class RoomErasure:
    """What erasing one person did in rooms: counts, for the erasure's result and its log."""

    rooms_handed_over: int = 0
    rooms_deleted: int = 0
    owners_promoted: int = 0
    messages_removed: int = 0
    mentions_removed: int = 0
    memberships_deleted: int = 0

    def counts(self) -> Dict[str, int]:
        """The non-zero counts, by name."""
        return {name: value for name, value in vars(self).items() if value}


def _heir(db: Any, chat_id: Any, user_id: int) -> Optional[int]:
    row = db.execute(_HEIR, {"chat": chat_id, "user": user_id, "owner": MEMBER_ROLE_OWNER}).first()
    return int(row[0]) if row is not None else None


def _leave_every_room(db: Any, user_id: int) -> Tuple[int, List[Any]]:
    """Their memberships deleted: ``(rows deleted, the rooms they were an active member of)``."""
    rows = db.execute(_DELETE_MEMBERSHIPS, {"user": user_id}).fetchall()
    return len(rows), [chat_id for chat_id, left_at in rows if left_at is None]


def _keep_or_delete_their_rooms(db: Any, user_id: int) -> Tuple[List[Any], int]:
    """``(the rooms they created that stay, how many were deleted)``: a room stays while another person
    is an active member of it."""
    kept, deleted = [], 0
    for (chat_id,) in db.execute(_THEIR_ROOMS, {"user": user_id, "room": CHAT_KIND_ROOM}).fetchall():
        if db.execute(_ANYONE_ELSE, {"chat": chat_id, "user": user_id}).first() is not None:
            kept.append(chat_id)
        else:
            db.execute(_DELETE_ROOM, {"chat": chat_id, "room": CHAT_KIND_ROOM})
            deleted += 1
    return kept, deleted


def _promote_where_no_owner_remains(db: Any, chat_ids: List[Any]) -> int:
    """How many of these rooms got a new room owner (each at most one)."""
    promoted = 0
    for chat_id in dict.fromkeys(chat_ids):  # each room once, in order
        promoted += db.execute(_PROMOTE, {"chat": chat_id, "owner": MEMBER_ROLE_OWNER}).rowcount or 0
    return promoted


def _hand_over(db: Any, chat_ids: List[Any], user_id: int) -> int:
    """Each room's creator row passed to its heir; how many."""
    handed = 0
    for chat_id in chat_ids:
        heir = _heir(db, chat_id, user_id)
        if heir is not None:
            db.execute(_HAND_OVER, {"heir": heir, "chat": chat_id})
            handed += 1
    return handed


def _mention_of(user_id: int) -> Dict[str, str]:
    them = {"type": MENTION_USER, "id": int(user_id)}
    return {"them": json.dumps(them), "mentioned": json.dumps([them])}


def _remove_their_words(db: Any, user_id: int) -> Tuple[int, int]:
    """``(their room messages removed, other messages unmentioning them)``."""
    removed = db.execute(_REMOVE_THEIR_WORDS, {"removed": REMOVED_PARTS, "room": CHAT_KIND_ROOM,
                                               "user": user_id}).rowcount or 0
    unmentioned = db.execute(_REMOVE_MENTIONS_OF_THEM, _mention_of(user_id)).rowcount or 0
    return removed, unmentioned


def erase_person_from_rooms(db: Any, user_id: int) -> RoomErasure:
    """Erase ``user_id`` from every room, before their ``users`` row is deleted, in the caller's
    transaction (flushed by the statements, never committed). See the module docstring."""
    left, were_in = _leave_every_room(db, user_id)
    kept, deleted = _keep_or_delete_their_rooms(db, user_id)
    promoted = _promote_where_no_owner_remains(db, were_in + kept)
    handed_over = _hand_over(db, kept, user_id)
    removed, unmentioned = _remove_their_words(db, user_id)
    erased = RoomErasure(rooms_handed_over=handed_over, rooms_deleted=deleted, owners_promoted=promoted,
                         messages_removed=removed, mentions_removed=unmentioned, memberships_deleted=left)
    if erased.counts():
        logger.info("[rooms] erased person %s from rooms: %s", user_id, erased.counts())
    return erased


__all__ = ["MESSAGE_PART_REMOVED", "REMOVED_PARTS", "RoomErasure", "erase_person_from_rooms"]
