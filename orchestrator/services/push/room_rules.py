"""PRD-289 Wave 4 (US-402, D12): a room mention's push: whether it may go now, what it says, and once.

The announcer (``services.notification_events.room_mention``) hands the fan-out one ``PushEvent`` per
person mentioned in a room message: ``event_type`` ``room_mention``, ``link_type`` ``room``, ``link_id``
the room's id, ``message_id`` the message's and ``user_id`` the person's. When the push is sent, the
fan-out (``services.push.fanout``) asks this module, which reads everything again on the fan-out's own
session:

* ``mention_lines``: what the push shows, or None when it may not go. It goes only while rooms are on
  (``config.ROOMS_ENABLED``); for a room of the event's workspace; for a message of that room that
  mentions the person (``{"type": "user", "id": <person>}``) and that they did not write; while the
  person is an active member of the room who has not muted it, and active in the workspace
  (``services.rooms.roster.active_people``, the rule the room's member list uses); and outside the
  workspace's quiet hours, which hold every other push too (``core.services.notification_dispatcher``).
  The body is "<author> mentioned you in <room>"; the title is the rooms label, or the agent's name
  (shown with the AI badge) when an agent wrote. A person is named by their display name only
  (``users.name``), never their username, which can be an email address: with none, ``UNNAMED_PERSON``.
  When the workspace sends its pushes generic (``redact_questions_enabled``, the switch a question's push
  honours), the body is the generic line (``ROOM_MENTION_LINE``) under the rooms label: no author and no
  room title. Names and the title are one bounded line each, with no control characters. Never the
  message's text.
* ``claim``: the once-only mark, one Redis ``SET NX EX`` per message and person, held as long as a
  push's signature stays fresh (``CLAIM_TTL_SECONDS``). The fan-out takes it after the phones are
  resolved and before the send, so a second delivery of the same mention (a retry, a second worker)
  finds it taken and sends nothing. Without Redis nothing is sent (a warning is logged): a mention push
  needs Redis. A missed push still leaves the mention in the room, a doubled one cannot be taken back.

Reads only, on the caller's session; logs ids only.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, Optional, Tuple

from config import config
from core.models.core import Chat, Message, User
from core.models.rooms import CHAT_KIND_ROOM, MENTION_USER
from core.services.auto_reporting import is_quiet_hours, load_auto_reporting_settings
from services.core_menu.entries import ROOMS_LABEL
from services.push.payload import (
    ELLIPSIS,
    PUSH_SIG_MAX_AGE_SECONDS,
    ROOM_MENTION,
    ROOM_MENTION_LINE,
    RoomLines,
    push_type_for,
    redact_questions_enabled,
)
from services.rooms.members import person_membership
from services.rooms.roster import UNNAMED_AGENT, UNNAMED_PERSON, active_people, names_of

logger = logging.getLogger(__name__)

ROOM_LINK_TYPE = "room"
AUTHOR_NAME_MAX_CHARS = 60
ROOM_TITLE_MAX_CHARS = 80
MENTIONED_FORMAT = "{author} mentioned you in {room}"
UNTITLED_ROOM = "a room"

CLAIM_KEY_PREFIX = "push:room_mention"
CLAIM_MARK = "1"
CLAIM_TTL_SECONDS = PUSH_SIG_MAX_AGE_SECONDS
NO_REDIS = "Room mention push: no Redis, so not sent (message %s, person %s)"
CLAIM_FAILED = "Room mention push: the once-only mark failed, so not sent (message %s, person %s)"
ALREADY_SENT = "Room mention push: already sent (message %s, person %s)"


def rooms_on() -> bool:
    """Rooms are switched on for this install, read from config on every call."""
    return bool(config.ROOMS_ENABLED)


def one_line(value: Any, limit: int) -> Optional[str]:
    """``value`` as one plain line: control and format characters dropped, runs of space made one, at
    most ``limit`` characters with an ellipsis; None when nothing is left."""
    if not isinstance(value, str):
        return None
    printable = "".join(char for char in value if char.isprintable() or char.isspace())
    line = " ".join(printable.split())
    if len(line) > limit:
        line = line[: limit - len(ELLIPSIS)].rstrip() + ELLIPSIS
    return line or None


def _uuid(value: Any) -> Optional[uuid.UUID]:
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError, AttributeError):
        return None


def _room(db: Any, event: Any) -> Any:
    """The event's room (id, title, workspace), in the event's workspace only."""
    room_id = _uuid(event.link_id) if event.link_type == ROOM_LINK_TYPE else None
    workspace_id = _uuid(event.workspace_id)
    if room_id is None or workspace_id is None:
        return None
    return db.query(Chat.id, Chat.title, Chat.workspace_id).filter(
        Chat.id == room_id, Chat.workspace_id == workspace_id, Chat.kind == CHAT_KIND_ROOM).first()


def _message(db: Any, room_id: Any, message_id: Any) -> Any:
    """The message's author and mentions, when it is a message of this room."""
    wanted = _uuid(message_id)
    if wanted is None:
        return None
    return db.query(Message.author_user_id, Message.author_agent_id, Message.mentions).filter(
        Message.id == wanted, Message.chat_id == room_id).first()


def mentions_person(mentions: Any, person: int) -> bool:
    """Whether the server-checked ``mentions`` name this person."""
    return isinstance(mentions, list) and any(
        isinstance(mention, dict) and mention.get("type") == MENTION_USER
        and type(mention.get("id")) is int and mention.get("id") == person
        for mention in mentions)


def _mention(db: Any, event: Any) -> Optional[Tuple[Any, Any]]:
    """The room and the message, when the message mentions the event's person and is not theirs."""
    room = _room(db, event)
    row = _message(db, room.id, event.message_id) if room is not None else None
    if row is None or row.author_user_id == event.user_id or not mentions_person(row.mentions, event.user_id):
        return None
    return room, row


def _listening(db: Any, room: Any, person: int) -> bool:
    """The person is an active member of the room who has not muted it, and active in its workspace."""
    member = person_membership(db, room.id, person)
    return member is not None and not member.muted and person in active_people(db, room.workspace_id, [person])


def _quiet(db: Any, workspace_id: Any) -> bool:
    """The workspace's quiet hours hold pushes now (as the notification dispatcher reads them)."""
    settings = load_auto_reporting_settings(db, workspace_id)
    return bool(settings.get("enabled")) and is_quiet_hours(settings)


def _display_name(db: Any, user_id: int) -> Optional[str]:
    """The person's display name (``users.name``) alone: never the username, which can be an email address
    (``names_of`` falls back to it for the room's own screens)."""
    return db.query(User.name).filter(User.id == user_id).scalar()


def _author(db: Any, row: Any) -> Optional[Tuple[str, bool]]:
    """The message's author's name, and whether an agent wrote it; None for a message with no author."""
    user_id, agent_id = row.author_user_id, row.author_agent_id
    if user_id is not None:
        return one_line(_display_name(db, user_id), AUTHOR_NAME_MAX_CHARS) or UNNAMED_PERSON, False
    if agent_id is not None:
        agent_names = names_of(db, [], [agent_id])[1]
        return one_line(agent_names.get(agent_id), AUTHOR_NAME_MAX_CHARS) or UNNAMED_AGENT, True
    return None


def _lines(author: Tuple[str, bool], room_title: Any, redact: bool) -> RoomLines:
    """The push's lines: the author and the room, or, when the workspace sends its pushes generic, the
    generic line under the rooms label, naming neither."""
    if redact:
        return RoomLines(title=ROOMS_LABEL, body=ROOM_MENTION_LINE)
    name, ai = author
    body = MENTIONED_FORMAT.format(author=name, room=one_line(room_title, ROOM_TITLE_MAX_CHARS) or UNTITLED_ROOM)
    return RoomLines(title=name if ai else ROOMS_LABEL, body=body, ai=ai)


def mention_lines(db: Any, event: Any, workspace_settings: Any) -> Optional[RoomLines]:
    """What a room mention's push shows, read now; None when it may not go (see the module's rules).
    ``workspace_settings`` is the workspace's ``settings``, read by the fan-out for every push."""
    if not rooms_on() or push_type_for(event.event_type) != ROOM_MENTION or event.user_id is None:
        return None
    found = _mention(db, event)
    if found is None:
        return None
    room, row = found
    if not _listening(db, room, event.user_id) or _quiet(db, room.workspace_id):
        return None
    author = _author(db, row)
    if author is None:
        return None
    return _lines(author, room.title, redact_questions_enabled(workspace_settings))


def _platform_redis() -> Optional[Any]:
    """The platform's Redis connection, or None when Redis is not set up."""
    from core.redis.client import get_redis_client

    client = get_redis_client()
    return client.get_redis() if client is not None else None


def claim_key(message_id: Any, user_id: int) -> str:
    """The once-only mark of one message's mention of one person."""
    return f"{CLAIM_KEY_PREFIX}:{message_id}:{int(user_id)}"


def claim(event: Any) -> bool:
    """Take the mention's once-only mark: True the first time for this message and person, False after
    that, and False (nothing is sent) when Redis is missing or fails. Never raises."""
    try:
        redis = _platform_redis()
        if redis is None:
            logger.warning(NO_REDIS, event.message_id, event.user_id)
            return False
        taken = bool(redis.set(claim_key(event.message_id, event.user_id), CLAIM_MARK, nx=True,
                               ex=CLAIM_TTL_SECONDS))
    except Exception:
        logger.exception(CLAIM_FAILED, event.message_id, event.user_id)
        return False
    if not taken:
        logger.info(ALREADY_SENT, event.message_id, event.user_id)
    return taken


__all__ = [
    "CLAIM_TTL_SECONDS",
    "MENTIONED_FORMAT",
    "ROOM_LINK_TYPE",
    "claim",
    "claim_key",
    "mention_lines",
    "mentions_person",
    "one_line",
    "rooms_on",
]
