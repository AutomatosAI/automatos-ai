"""Erasing an end user, in a product's rooms (PRD-303 §5.7, US-C5), and their retention there (D8).

``services.end_user_memory.erase`` runs :func:`erase_end_user_from_product_rooms` after it sets the erase mark and
before the consent record goes. It is the person's erasure (``services.rooms.erasure``) for an end user, in one
transaction of its own, committed once every step is done:

0. **Their rooms are locked** (``chats`` rows ``FOR UPDATE``, in id order, the order ``erasure.py`` and the member
   routes take): every product room they have a membership in, active or left, or wrote in; with each room's field
   mark, read under the lock.
1. **The traces on the replies to their messages** (``retrieval_context``, ``context_trace``) are cleared.
2. **Their words** are removed: ``parts`` becomes ``[{"type": "removed"}]`` (``erasure.REMOVED_PARTS``),
   ``attachments`` empty; ``mentions``, the author reference and the message's traces are cleared. The row, its
   place and its replies stay.
3. **Mentions of them** in other members' messages go; a list left empty is NULL.
4. **Their memberships** are deleted, and their display names with them.
5. **A room that held only theirs** is deleted: no other end user was ever a member of it and no other end user
   wrote in it (an agent's membership and replies do not count; a product room has no person in it).
6. **The fields** of the marked rooms they wrote in, and of the marked rooms deleted, are cleared
   (``services.rooms.field.clear_fields``). When the store does not take it this raises and the transaction rolls
   back whole: the erase mark stays and the next erase runs this again.

Running it again changes nothing and counts nothing: every step finds nothing left of theirs. What stays, as for a
person: an agent's reply that repeats their words, and another member's message that quotes them.

**Retention (D8).** :func:`remove_words_older_than` removes the words of their room messages sent before a cutoff,
as step 2 removes them (with step 1 for those messages), for the daily sweep (``services.end_user_retention``).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import text

from core.models.rooms import CHAT_KIND_ROOM, MENTION_END_USER, ROOM_KIND_PRODUCT
from services.rooms.erasure import REMOVED_PARTS
from services.rooms.field import FIELD_MARK, clear_fields

logger = logging.getLogger(__name__)

# Every product room they are or were a member of, or wrote in, locked in id order, with its mark.
_THEIR_ROOMS_LOCKED = text("""
    SELECT c.id,
           COALESCE((c.last_context ->> CAST(:mark AS text)) = 'true', false) AS marked,
           EXISTS (SELECT 1 FROM messages m WHERE m.chat_id = c.id AND m.author_end_user_record_id = :record) AS wrote
    FROM chats c
    WHERE c.kind = :room AND c.room_kind = :product
      AND (c.id IN (SELECT chat_id FROM chat_members WHERE end_user_record_id = :record)
           OR c.id IN (SELECT chat_id FROM messages WHERE author_end_user_record_id = :record))
    ORDER BY c.id
    FOR UPDATE OF c
""")
_ACTIVE_IN = text("SELECT count(*) FROM chat_members WHERE end_user_record_id = :record AND left_at IS NULL")
# Nothing in the room is another end user's: no other end user's membership, active or left, and no message
# another end user wrote.
_ONLY_THEIRS = text("""
    SELECT NOT EXISTS (SELECT 1 FROM chat_members
                       WHERE chat_id = :chat AND end_user_record_id IS NOT NULL AND end_user_record_id <> :record)
       AND NOT EXISTS (SELECT 1 FROM messages
                       WHERE chat_id = :chat AND author_end_user_record_id IS NOT NULL
                         AND author_end_user_record_id <> :record)
""")
_CLEAR_TRACES_ON_REPLIES = text("""
    UPDATE messages AS reply
    SET retrieval_context = NULL, context_trace = NULL
    FROM messages AS theirs JOIN chats AS c ON c.id = theirs.chat_id
    WHERE theirs.author_end_user_record_id = :record AND c.kind = :room
      AND (CAST(:before AS timestamp) IS NULL OR theirs.created_at < CAST(:before AS timestamp))
      AND reply.reply_to_message_id = theirs.id AND reply.chat_id = theirs.chat_id
      AND (reply.retrieval_context IS NOT NULL OR reply.context_trace IS NOT NULL)
""")
_REMOVE_THEIR_WORDS = text("""
    UPDATE messages AS m
    SET parts = CAST(:removed AS jsonb), attachments = CAST('[]' AS jsonb), mentions = NULL,
        author_end_user_record_id = NULL, retrieval_context = NULL, context_trace = NULL
    FROM chats AS c
    WHERE c.id = m.chat_id AND c.kind = :room AND m.author_end_user_record_id = :record
      AND (CAST(:before AS timestamp) IS NULL OR m.created_at < CAST(:before AS timestamp))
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
_DELETE_MEMBERSHIPS = text("DELETE FROM chat_members WHERE end_user_record_id = :record")
_DELETE_ROOM = text("DELETE FROM chats WHERE id = :chat AND kind = :room AND room_kind = :product")
# No cutoff: an erase removes every word of theirs, whenever written.
_EVERYTHING = None


@dataclass(frozen=True)
class ProductRoomErasure:
    """What erasing one end user did in product rooms: counts, for the erase's answer and its log."""

    rooms_left: int = 0
    messages_erased: int = 0
    rooms_deleted: int = 0
    reply_traces_cleared: int = 0
    mentions_removed: int = 0
    fields_cleared: int = 0

    def counts(self) -> Dict[str, int]:
        """The non-zero counts, by name."""
        return {name: value for name, value in vars(self).items() if value}


def _rooms(db: Any, record: str) -> List[Any]:
    return db.execute(_THEIR_ROOMS_LOCKED, {"record": record, "room": CHAT_KIND_ROOM, "product": ROOM_KIND_PRODUCT,
                                            "mark": FIELD_MARK}).fetchall()


def _only_theirs(db: Any, record: str, rooms: Sequence[Any]) -> List[str]:
    return [str(row.id) for row in rooms if db.execute(_ONLY_THEIRS, {"chat": row.id, "record": record}).scalar()]


def _mention_of(record: str) -> Dict[str, str]:
    them = {"type": MENTION_END_USER, "id": record}
    return {"them": json.dumps(them), "mentioned": json.dumps([them])}


def _remove_words(db: Any, record: str, before: Any) -> tuple:
    """``(replies' traces cleared, their messages removed)``, for their messages sent before ``before`` (naive UTC,
    as ``messages.created_at``; None: all of them). The
    replies first: they are found by their messages' author, which the removal clears."""
    params = {"record": record, "room": CHAT_KIND_ROOM, "before": before}
    cleared = db.execute(_CLEAR_TRACES_ON_REPLIES, params).rowcount or 0
    removed = db.execute(_REMOVE_THEIR_WORDS, {**params, "removed": REMOVED_PARTS}).rowcount or 0
    return cleared, removed


def _delete_rooms(db: Any, room_ids: Sequence[str]) -> int:
    for room_id in room_ids:
        db.execute(_DELETE_ROOM, {"chat": room_id, "room": CHAT_KIND_ROOM, "product": ROOM_KIND_PRODUCT})
    return len(room_ids)


def _erased_in_rooms(db: Any, record: str) -> tuple:
    """Steps 0 to 5, uncommitted: the counts, and the marked rooms whose fields are to be cleared."""
    rooms = _rooms(db, record)
    if not rooms:
        return ProductRoomErasure(), []
    rooms_left = int(db.execute(_ACTIVE_IN, {"record": record}).scalar() or 0)
    only_theirs = _only_theirs(db, record, rooms)
    cleared, removed = _remove_words(db, record, _EVERYTHING)
    unmentioned = db.execute(_REMOVE_MENTIONS_OF_THEM, _mention_of(record)).rowcount or 0
    db.execute(_DELETE_MEMBERSHIPS, {"record": record})
    deleted = _delete_rooms(db, only_theirs)
    marked = [str(row.id) for row in rooms if row.marked and (row.wrote or str(row.id) in only_theirs)]
    erased = ProductRoomErasure(rooms_left=rooms_left, messages_erased=removed, rooms_deleted=deleted,
                                reply_traces_cleared=cleared, mentions_removed=unmentioned)
    return erased, marked


def erase_end_user_from_product_rooms(db: Any, record_id: Any) -> ProductRoomErasure:
    """Erase the end user whose consent record is ``record_id`` from every product room (see the module docstring);
    committed. Raises, with everything rolled back, when a step fails: the next erase runs it again."""
    record = str(record_id)
    try:
        erased, marked = _erased_in_rooms(db, record)
        fields = clear_fields(marked)
        db.commit()
    except Exception:  # noqa: BLE001 — logged and rolled back whole; the erase keeps its mark and is run again
        logger.exception("[rooms] end user record %s: their product rooms could not be erased", record)
        db.rollback()
        raise
    done = ProductRoomErasure(**{**vars(erased), "fields_cleared": fields})
    if done.counts():
        logger.info("[rooms] erased end user record %s from product rooms: %s", record, done.counts())
    return done


def remove_words_older_than(db: Any, record_id: Optional[Any], before: Any) -> int:
    """The words of the end user's room messages sent before ``before`` (naive UTC) removed (D8), with the traces on
    the replies to them; how many messages. Committed. None for ``record_id`` (no consent on record) removes nothing."""
    if record_id is None:
        return 0
    _cleared, removed = _remove_words(db, str(record_id), before)
    db.commit()
    return removed


__all__ = ["ProductRoomErasure", "erase_end_user_from_product_rooms", "remove_words_older_than"]
