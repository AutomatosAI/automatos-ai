"""Erasing a person, in rooms (PRD-289 Wave 1, §5.11, US-109).

Erasure removes the TEXT of a person's messages in rooms and leaves a "removed" line; it deletes a room that
holds anything of anyone else's in one case only: a room they created that stays (step 2) but has no heir among
its people, in a workspace with no owner or that they own, is deleted with them (step 4), so its creator's row
never points at the person erased. The schema would do otherwise on its own when the ``users``
row goes: ``chats.user_id`` (a room's creator) is ON DELETE CASCADE, so the whole room would go with its
creator; ``chat_members.user_id`` is CASCADE; ``messages.author_user_id`` is SET NULL, which keeps the
words.

So :func:`erase_person_from_rooms` runs before the ``users`` row is deleted, in the same transaction, and
never commits. In this order:

0. **Their rooms are locked** (``chats`` rows, ``FOR UPDATE``, by id): every room they created or have
   a membership in. The routes lock a room's row before they write its members
   (``services.rooms.manage``), so erasure takes the same order and the two cannot deadlock.
1. **Their memberships** are deleted.
2. **The rooms they created that hold only theirs** are deleted (messages and members with them): rooms
   where no other person was ever a member (no other person's ``chat_members`` row, active or left)
   and no other person wrote a message. Every other room they created stays.
3. **A room owner.** In every room they were in or created that stays, the routes' rule for leaving
   (``services.rooms.manage``) holds: with no room owner among the people left, the longest-standing
   ``member`` becomes its owner. "People" are active members still active in the room's workspace (they
   own it or hold an active ``workspace_members`` row), as the room routes show them; a ``viewer`` is
   never promoted; if an owner remains, nothing is.
4. **The creator's row** (``chats.user_id``) of a room they created that stays passes to an heir: an
   active member of the room, active in its workspace, whose room role is ``owner`` or ``member`` (a
   room owner first, then the longest-standing, ties by id). With no such person it passes to the
   workspace's owner (``workspaces.owner_id``; the creator's row only, no membership is made). When the
   workspace has no owner, or they are its owner, the room is deleted with them: the creator's row never
   points at the person erased.
5. **The traces on the replies to their messages**: ``retrieval_context`` and ``context_trace`` cleared
   on every room message that answers one of theirs in the same room (the retrieval trace holds the
   question's words).
6. **Their messages in rooms.** ``parts`` becomes exactly ``[{"type": "removed"}]``
   (``MESSAGE_PART_REMOVED``), ``attachments`` empty; ``mentions``, ``author_user_id`` and the retrieval
   and context traces are cleared. The row, its place and its replies stay.
7. **Mentions of them** in other people's messages: their ``{"type": "user", "id"}`` entries go; a list
   left empty is NULL, as a message with no mentions is.
8. **Interview cards they answered** (PRD-306), on an agent's message: their own words
   (``other_text``) and their name (``answered_by``) go. The card stays locked, with the options chosen.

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

from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_MEMBER, MEMBER_ROLE_OWNER, MENTION_USER

logger = logging.getLogger(__name__)

MESSAGE_PART_REMOVED = "removed"
REMOVED_PARTS = json.dumps([{"type": MESSAGE_PART_REMOVED}])

_LOCK_THEIR_ROOMS = text("""
    SELECT id FROM chats
    WHERE kind = :room AND (user_id = :user OR id IN (SELECT chat_id FROM chat_members WHERE user_id = :user))
    ORDER BY id
    FOR UPDATE
""")
_THEIR_ROOMS = text("SELECT id FROM chats WHERE user_id = :user AND kind = :room ORDER BY created_at, id")
# Nothing in the room is anyone else's: no other person's membership, active or left, and no message
# another person wrote. No index serves the message read: ix_messages_author_user is keyed on the author, and
# ``author_user_id <> :user`` within one room needs an index on ``messages(chat_id)``, which does not exist yet.
_ONLY_THEIRS = text("""
    SELECT NOT EXISTS (SELECT 1 FROM chat_members
                       WHERE chat_id = :chat AND user_id IS NOT NULL AND user_id <> :user)
       AND NOT EXISTS (SELECT 1 FROM messages
                       WHERE chat_id = :chat AND author_user_id IS NOT NULL AND author_user_id <> :user)
""")
# Every statement below reads a room's people as ``m`` (an active person member) in ``c`` (the room). One
# is "active in the workspace" as ``core.auth.person`` decides who may open it: they own the room's
# workspace or hold an active ``workspace_members`` row in it.
# The routes' hand-over: with no room owner among the people active in the workspace, the longest-standing
# ``member`` among them becomes one (a viewer never does).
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
    WHERE id = (SELECT id FROM people WHERE role = :member ORDER BY created_at ASC, id ASC LIMIT 1)
      AND NOT EXISTS (SELECT 1 FROM people WHERE role = :owner)
""")
# The creator's row: an owner or member active in the workspace, a room owner before the longest-standing.
_HEIR = text("""
    SELECT m.user_id
    FROM chat_members m JOIN chats c ON c.id = m.chat_id
    WHERE m.chat_id = :chat AND m.user_id IS NOT NULL AND m.left_at IS NULL AND m.user_id <> :user
      AND m.role IN (:owner, :member)
      AND (EXISTS (SELECT 1 FROM workspaces w WHERE w.id = c.workspace_id AND w.owner_id = m.user_id)
           OR EXISTS (SELECT 1 FROM workspace_members wm WHERE wm.workspace_id = c.workspace_id
                      AND wm.user_id = m.user_id AND wm.is_active = true))
    ORDER BY (m.role = :owner) DESC, m.created_at ASC, m.id ASC
    LIMIT 1
""")
_WORKSPACE_OWNER = text("SELECT w.owner_id FROM chats c JOIN workspaces w ON w.id = c.workspace_id WHERE c.id = :chat")
_HAND_OVER = text("UPDATE chats SET user_id = :heir WHERE id = :chat")
_DELETE_ROOM = text("DELETE FROM chats WHERE id = :chat AND kind = :room")
_CLEAR_TRACES_ON_REPLIES = text("""
    UPDATE messages AS reply
    SET retrieval_context = NULL, context_trace = NULL
    FROM messages AS theirs JOIN chats AS c ON c.id = theirs.chat_id
    WHERE theirs.author_user_id = :user AND c.kind = :room AND reply.reply_to_message_id = theirs.id
      AND reply.chat_id = theirs.chat_id
      AND (reply.retrieval_context IS NOT NULL OR reply.context_trace IS NOT NULL)
""")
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
_REMOVE_THEIR_ANSWERS = text("""
    UPDATE messages AS m
    SET parts = (
        SELECT jsonb_agg(
            CASE WHEN part @> CAST(:card AS jsonb) THEN part || jsonb_build_object(
                'answered_by', NULL,
                'answers', (SELECT jsonb_agg(answer || jsonb_build_object('other_text', NULL) ORDER BY at)
                            FROM jsonb_array_elements(part -> 'answers') WITH ORDINALITY AS given(answer, at)))
            ELSE part END ORDER BY place)
        FROM jsonb_array_elements(m.parts) WITH ORDINALITY AS listed(part, place)
    )
    FROM chats AS c
    WHERE c.id = m.chat_id AND c.kind = :room AND m.parts @> CAST(:holds AS jsonb)
""")
_DELETE_MEMBERSHIPS = text("DELETE FROM chat_members WHERE user_id = :user RETURNING chat_id, left_at")


@dataclass(frozen=True)
class RoomErasure:
    """What erasing one person did in rooms: counts, for the erasure's result and its log."""

    rooms_handed_over: int = 0
    rooms_deleted: int = 0
    owners_promoted: int = 0
    reply_traces_cleared: int = 0
    messages_removed: int = 0
    mentions_removed: int = 0
    memberships_deleted: int = 0
    answers_removed: int = 0

    def counts(self) -> Dict[str, int]:
        """The non-zero counts, by name."""
        return {name: value for name, value in vars(self).items() if value}


def _lock_their_rooms(db: Any, user_id: int) -> None:
    """Every room they created or have a membership in, its ``chats`` row locked, in id order."""
    db.execute(_LOCK_THEIR_ROOMS, {"user": user_id, "room": CHAT_KIND_ROOM}).fetchall()


def _leave_every_room(db: Any, user_id: int) -> Tuple[int, List[Any]]:
    """Their memberships deleted: ``(rows deleted, the rooms they were an active member of)``."""
    rows = db.execute(_DELETE_MEMBERSHIPS, {"user": user_id}).fetchall()
    return len(rows), [chat_id for chat_id, left_at in rows if left_at is None]


def _delete_room(db: Any, chat_id: Any) -> None:
    db.execute(_DELETE_ROOM, {"chat": chat_id, "room": CHAT_KIND_ROOM})


def _keep_or_delete_their_rooms(db: Any, user_id: int) -> Tuple[List[Any], int]:
    """``(the rooms they created that stay, how many were deleted)``: a room goes only when nothing in it
    is anyone else's (``_ONLY_THEIRS``)."""
    kept, deleted = [], 0
    for (chat_id,) in db.execute(_THEIR_ROOMS, {"user": user_id, "room": CHAT_KIND_ROOM}).fetchall():
        if db.execute(_ONLY_THEIRS, {"chat": chat_id, "user": user_id}).scalar():
            _delete_room(db, chat_id)
            deleted += 1
        else:
            kept.append(chat_id)
    return kept, deleted


def _promote_where_no_owner_remains(db: Any, chat_ids: List[Any]) -> int:
    """How many of these rooms got a new room owner (each at most one)."""
    promoted = 0
    for chat_id in dict.fromkeys(chat_ids):  # each room once, in order
        promoted += db.execute(_PROMOTE, {"chat": chat_id, "owner": MEMBER_ROLE_OWNER,
                                          "member": MEMBER_ROLE_MEMBER}).rowcount or 0
    return promoted


def _heir(db: Any, chat_id: Any, user_id: int) -> Optional[int]:
    """The room's next creator: its heir among its people, else its workspace's owner; None when there is
    neither, or the workspace's owner is the person erased."""
    row = db.execute(_HEIR, {"chat": chat_id, "user": user_id, "owner": MEMBER_ROLE_OWNER,
                             "member": MEMBER_ROLE_MEMBER}).first()
    if row is not None:
        return int(row[0])
    owner = db.execute(_WORKSPACE_OWNER, {"chat": chat_id}).scalar()
    return int(owner) if owner is not None and int(owner) != int(user_id) else None


def _hand_over(db: Any, chat_ids: List[Any], user_id: int) -> Tuple[int, int]:
    """Each room's creator row passed to its heir, or the room deleted when it has none:
    ``(handed over, deleted)``."""
    handed, deleted = 0, 0
    for chat_id in chat_ids:
        heir = _heir(db, chat_id, user_id)
        if heir is None:
            _delete_room(db, chat_id)
            deleted += 1
        else:
            db.execute(_HAND_OVER, {"heir": heir, "chat": chat_id})
            handed += 1
    return handed, deleted


def _mention_of(user_id: int) -> Dict[str, str]:
    them = {"type": MENTION_USER, "id": int(user_id)}
    return {"them": json.dumps(them), "mentioned": json.dumps([them])}


def _remove_their_words(db: Any, user_id: int) -> Tuple[int, int, int]:
    """``(replies' traces cleared, their room messages removed, other messages unmentioning them)``. The
    replies first: they are found by their messages' author, which the removal clears."""
    cleared = db.execute(_CLEAR_TRACES_ON_REPLIES, {"room": CHAT_KIND_ROOM, "user": user_id}).rowcount or 0
    removed = db.execute(_REMOVE_THEIR_WORDS, {"removed": REMOVED_PARTS, "room": CHAT_KIND_ROOM,
                                               "user": user_id}).rowcount or 0
    unmentioned = db.execute(_REMOVE_MENTIONS_OF_THEM, _mention_of(user_id)).rowcount or 0
    return cleared, removed, unmentioned


def _remove_their_answers(db: Any, user_id: int) -> int:
    """How many messages' interview cards lost their name and their own words."""
    from modules.tools.execution.grill_me_card import GRILL_ME_CARD_PART   # here: its package imports the executors
    from services.board_consent import actor_from_user_id

    card = {"type": GRILL_ME_CARD_PART, "locked": True, "answered_by": actor_from_user_id(int(user_id))}
    return db.execute(_REMOVE_THEIR_ANSWERS, {"card": json.dumps(card), "holds": json.dumps([card]),
                                              "room": CHAT_KIND_ROOM}).rowcount or 0


def erase_person_from_rooms(db: Any, user_id: int) -> RoomErasure:
    """Erase ``user_id`` from every room, before their ``users`` row is deleted, in the caller's
    transaction (flushed by the statements, never committed). See the module docstring."""
    _lock_their_rooms(db, user_id)
    left, were_in = _leave_every_room(db, user_id)
    kept, only_theirs = _keep_or_delete_their_rooms(db, user_id)
    promoted = _promote_where_no_owner_remains(db, were_in + kept)
    handed_over, no_heir = _hand_over(db, kept, user_id)
    cleared, removed, unmentioned = _remove_their_words(db, user_id)
    answers = _remove_their_answers(db, user_id)
    erased = RoomErasure(rooms_handed_over=handed_over, rooms_deleted=only_theirs + no_heir,
                         owners_promoted=promoted, reply_traces_cleared=cleared, messages_removed=removed,
                         mentions_removed=unmentioned, memberships_deleted=left, answers_removed=answers)
    if erased.counts():
        logger.info("[rooms] erased person %s from rooms: %s", user_id, erased.counts())
    return erased


__all__ = ["MESSAGE_PART_REMOVED", "REMOVED_PARTS", "RoomErasure", "erase_person_from_rooms"]
