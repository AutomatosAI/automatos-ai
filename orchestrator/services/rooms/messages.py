"""The one write path for a message in a room (PRD-289 Wave 1, §5.1, §5.3).

``save_room_message`` saves a message in a room with its author: a person (``author_user_id``, saved
with role ``user``), an agent (``author_agent_id``, role ``assistant``) or a product's end user
(``author_end_user_record_id``, their consent record, role ``user``; PRD-303), exactly one of the three.
It may carry ``mentions`` (each ``{"type": "agent" | "user", "id": <int>}`` or ``{"type": "end_user",
"id": "<end_users.id>"}``, shape-checked here; whether
each is an active member, and how many a message may hold, is the caller's check), the message it
answers (``reply_to_message_id``, a message of the same room), a background ``source`` and a preset
``message_id``, as ``ChatService.save_message`` takes them.

The row itself is written by ``ChatService.save_message``, unchanged, so a room message keeps every rule
of a chat message: the workspace it is saved in, ``chats.updated_at``, the decorators on the service.
The author, mentions and reply go into the same INSERT: the service is handed the caller's session
wrapped so the one ``Message`` it adds carries them (as ``consumers.chatbot.reply_id`` wraps the turn's
chat service). A personal chat is refused here, and its rows are never written by this path.

``save_message`` commits. The caller emits the room's event (``services.board_events.notify_room_event``)
and commits it.
"""
from __future__ import annotations

import uuid
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence

from consumers.chatbot.service import ChatService
from core.models.core import Message
from core.models.rooms import CHAT_KIND_ROOM, MENTION_END_USER, MENTION_TYPES

PERSONS_ROLE = "user"
AGENTS_ROLE = "assistant"
NOT_A_ROOM = "Only a room takes a room message."
ONE_AUTHOR = "A room message has one author: a person, an agent or an end user."
BAD_MENTIONS = ("Mentions are a list of {type: agent or user, id: a positive integer} or {type: end_user, id: "
                "an end user's record id}.")
NOT_IN_THIS_ROOM = "The message replied to is not in this room."


class RoomMessageRefused(ValueError):
    """A room message this path does not save: not a room, not one author, malformed mentions, or a
    reply to a message of another chat."""


class _Authored:
    """The caller's session, except that the ``Message`` added through it carries the room fields."""

    def __init__(self, db: Any, fields: Mapping[str, Any]) -> None:
        self._db = db
        self._fields = MappingProxyType(dict(fields))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)

    def add(self, instance: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(instance, Message):
            for name, value in self._fields.items():
                setattr(instance, name, value)
        return self._db.add(instance, *args, **kwargs)


def checked_mentions(mentions: Optional[Sequence[Any]]) -> Optional[List[Dict[str, Any]]]:
    """Each mention as ``{"type", "id"}``, in the order given; None for none. ``RoomMessageRefused`` for
    anything else (an unknown type, an id that is not a positive integer, extra shapes)."""
    if not mentions:
        return None
    if isinstance(mentions, (str, bytes, Mapping)) or not isinstance(mentions, Sequence):
        raise RoomMessageRefused(BAD_MENTIONS)
    return [_mention(entry) for entry in mentions]


def _record_id(ident: Any) -> Optional[str]:
    """An end user's consent record id as its canonical string; None for anything that is not one."""
    if isinstance(ident, uuid.UUID):
        return str(ident)
    try:
        return str(uuid.UUID(ident)) if isinstance(ident, str) else None
    except ValueError:
        return None


def _mention(entry: Any) -> Dict[str, Any]:
    kind = entry.get("type") if isinstance(entry, Mapping) else None
    ident = entry.get("id") if isinstance(entry, Mapping) else None
    if kind == MENTION_END_USER:
        record = _record_id(ident)
        if record is None:
            raise RoomMessageRefused(BAD_MENTIONS)
        return {"type": kind, "id": record}
    if kind not in MENTION_TYPES or isinstance(ident, bool) or not isinstance(ident, int) or ident <= 0:
        raise RoomMessageRefused(BAD_MENTIONS)
    return {"type": kind, "id": ident}


def _replied_to(db: Any, room: Any, reply_to_message_id: Any) -> Optional[uuid.UUID]:
    """The id of the message a reply answers, once it is found in this room; None for no reply."""
    if reply_to_message_id is None:
        return None
    try:
        wanted = reply_to_message_id if isinstance(reply_to_message_id, uuid.UUID) else uuid.UUID(str(reply_to_message_id))
    except ValueError:
        raise RoomMessageRefused(NOT_IN_THIS_ROOM) from None
    if db.query(Message.id).filter(Message.id == wanted, Message.chat_id == room.id).first() is None:
        raise RoomMessageRefused(NOT_IN_THIS_ROOM)
    return wanted


def agents_chat_service(db: Any, room: Any, *, author_agent_id: int, reply_to_message_id: Any) -> ChatService:
    """A ``ChatService`` whose saves in ``room`` are its agent's: every message added through it carries
    ``author_agent_id`` and the message it answers, in the same INSERT (PRD-289 US-105). A turn's reply and
    its failure note are saved through it, with the service's own arguments (the reply's id, its trace).
    ``RoomMessageRefused`` for a chat that is not a room, or a message answered that is not in it."""
    if getattr(room, "kind", None) != CHAT_KIND_ROOM:
        raise RoomMessageRefused(NOT_A_ROOM)
    fields = {"author_user_id": None, "author_agent_id": int(author_agent_id), "author_end_user_record_id": None,
              "mentions": None,
              "reply_to_message_id": _replied_to(db, room, reply_to_message_id)}
    return ChatService(_Authored(db, fields))


def save_room_message(db: Any, room: Any, parts: Sequence[Mapping[str, Any]], *,
                      author_user_id: Optional[int] = None, author_agent_id: Optional[int] = None,
                      author_end_user_record_id: Any = None, mentions: Optional[Sequence[Any]] = None, reply_to_message_id: Any = None,
                      source: Optional[Dict[str, Any]] = None, message_id: Optional[uuid.UUID] = None,
                      attachments: Optional[List[Dict[str, Any]]] = None) -> Message:
    """Save a message in ``room`` (a ``chats`` row of kind ``room``) with its one author; the saved row.
    ``RoomMessageRefused`` before anything is written when it cannot be saved."""
    if getattr(room, "kind", None) != CHAT_KIND_ROOM:
        raise RoomMessageRefused(NOT_A_ROOM)
    if sum(author is not None for author in (author_user_id, author_agent_id, author_end_user_record_id)) != 1:
        raise RoomMessageRefused(ONE_AUTHOR)
    fields = {
        "author_user_id": author_user_id,
        "author_agent_id": author_agent_id,
        "author_end_user_record_id": author_end_user_record_id,
        "mentions": checked_mentions(mentions),
        "reply_to_message_id": _replied_to(db, room, reply_to_message_id),
    }
    saved = ChatService(_Authored(db, fields)).save_message(
        chat_id=str(room.id),
        role=AGENTS_ROLE if author_agent_id is not None else PERSONS_ROLE,
        parts=[dict(part) for part in parts],
        attachments=attachments,
        workspace_id=str(room.workspace_id),
        source=source,
        message_id=message_id,
    )
    if fields["mentions"]:
        from services.notification_events.room_mention import notify_bell_mentions

        notify_bell_mentions(db, room, saved)
    return saved


__all__ = [
    "AGENTS_ROLE",
    "BAD_MENTIONS",
    "NOT_A_ROOM",
    "NOT_IN_THIS_ROOM",
    "ONE_AUTHOR",
    "PERSONS_ROLE",
    "RoomMessageRefused",
    "agents_chat_service",
    "checked_mentions",
    "save_room_message",
]
