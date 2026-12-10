"""PRD-289 Wave 4 (US-402, D12) & Issue #1806: a person mentioned in a room is told on their phone and in the bell.

``save_room_message`` (``services.rooms.messages``) calls :func:`notify_bell_mentions` after saving a
message with person mentions: for each mentioned active, unmuted room member who is still active in the
workspace and is not the author, it writes one in-app ``notifications`` row (``event_type='room_mention'``,
``link_type='room'``, ``link_id=str(room.id)``) scoped to that user only. It does NOT go through
``core.services.notification_dispatcher``, whose routes and preference rows could send a workspace-wide
channel (Telegram, Slack, webhook) a line about a private room.

``POST /api/rooms/{room_id}/messages`` (``api/rooms.py``) also calls :func:`announce` after it committed the
message, with plain values: for each person mentioned other than the author (each once, however often they
are named), :func:`announce` hands one ``room_mention`` push event to the push fan-out's own threads
(``services.push.fanout.deliver_later``).

Nothing is written or handed over while rooms are off. Both are courtesies, never part of the post: nothing
here raises, and a failure is logged with ids only.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence, Tuple

from sqlalchemy import text

from core.models.rooms import MENTION_USER, ChatMember
from core.services.notification_columns import fit_columns
from services.push.fanout import PushEvent, deliver_later
from services.push.payload import ROOM_MENTION
from services.push.room_rules import (
    AUTHOR_NAME_MAX_CHARS,
    MENTIONED_FORMAT,
    ROOM_LINK_TYPE,
    ROOM_TITLE_MAX_CHARS,
    UNTITLED_ROOM,
    one_line,
    rooms_on,
)
from services.rooms.roster import UNNAMED_AGENT, UNNAMED_PERSON, active_people, names_of
from services.rooms.views import preview

logger = logging.getLogger(__name__)

ANNOUNCE_FAILED = "Room mention push: not handed over (room %s, message %s)"
BELL_FAILED = "Room mention bell: not written (room %s, message %s)"
EXCERPT_MAX_CHARS = 200

_INSERT_BELL_ROW = text(
    "INSERT INTO notifications "
    "(workspace_id, user_id, event_type, title, message, "
    " link_type, link_id, agent_id, agent_name, status, created_at) "
    "VALUES (:ws_id, :user_id, :event_type, :title, :message, "
    " :link_type, :link_id, :agent_id, :agent_name, :status, clock_timestamp())"
)


def mentioned_people(mentions: Any, author_user_id: Optional[int]) -> Tuple[int, ...]:
    """The people ``mentions`` name, each once, less the author, in id order."""
    if not isinstance(mentions, list):
        return ()
    named = (mention.get("id") for mention in mentions
             if isinstance(mention, dict) and mention.get("type") == MENTION_USER)
    return tuple(sorted({person for person in named if type(person) is int and person != author_user_id}))


def _unmuted_members(db: Any, room: Any, candidates: Tuple[int, ...]) -> Tuple[int, ...]:
    """Active, unmuted room members among ``candidates`` who are still active in the room's workspace."""
    rows = db.query(ChatMember.user_id).filter(
        ChatMember.chat_id == room.id,
        ChatMember.workspace_id == room.workspace_id,
        ChatMember.left_at.is_(None),
        ChatMember.muted.is_(False),
        ChatMember.user_id.in_(candidates),
    ).all()
    unmuted = [int(row[0]) for row in rows if row[0] is not None]
    if not unmuted:
        return ()
    active = active_people(db, room.workspace_id, unmuted)
    return tuple(uid for uid in candidates if uid in active)


def _author_info(db: Any, saved: Any) -> Optional[Tuple[str, Optional[int], Optional[str]]]:
    """``(display_name, agent_id, agent_name)`` for ``saved``'s author, or None when unauthored."""
    user_id = getattr(saved, "author_user_id", None)
    if user_id is not None:
        user_names = names_of(db, [int(user_id)], [])[0]
        name = one_line(user_names.get(int(user_id)), AUTHOR_NAME_MAX_CHARS) or UNNAMED_PERSON
        return name, None, None
    agent_id = getattr(saved, "author_agent_id", None)
    if agent_id is not None:
        agent_names = names_of(db, [], [int(agent_id)])[1]
        name = one_line(agent_names.get(int(agent_id)), AUTHOR_NAME_MAX_CHARS) or UNNAMED_AGENT
        return name, int(agent_id), name
    return None


def _bell_payloads(room: Any, saved: Any, recipients: Tuple[int, ...],
                   author: Tuple[str, Optional[int], Optional[str]]) -> list[Dict[str, Any]]:
    """Build bounded parameter dicts for each recipient's in-app ``notifications`` row."""
    author_name, agent_id, agent_name = author
    room_title = one_line(getattr(room, "title", None), ROOM_TITLE_MAX_CHARS) or UNTITLED_ROOM
    title = MENTIONED_FORMAT.format(author=author_name, room=room_title)
    excerpt = preview(getattr(saved, "parts", None), limit=EXCERPT_MAX_CHARS) or None
    return [
        fit_columns({
            "ws_id": str(room.workspace_id),
            "user_id": person_id,
            "event_type": ROOM_MENTION,
            "title": title,
            "message": excerpt,
            "link_type": ROOM_LINK_TYPE,
            "link_id": str(room.id),
            "agent_id": agent_id,
            "agent_name": agent_name,
            "status": "ok",
        })
        for person_id in recipients
    ]


def _insert_bell_rows(db: Any, rows: Sequence[Dict[str, Any]], *, commit: bool) -> int:
    """Insert bell rows inside a savepoint so a missing table or DB fault never aborts the post."""
    if not rows:
        return 0
    conn = db.connection() if hasattr(db, "connection") else None
    if conn is not None:
        with conn.begin_nested():
            for params in rows:
                db.execute(_INSERT_BELL_ROW, params)
    else:
        for params in rows:
            db.execute(_INSERT_BELL_ROW, params)
    if commit and hasattr(db, "commit"):
        db.commit()
    return len(rows)


def notify_bell_mentions(db: Any, room: Any, saved: Any, *, commit: bool = True) -> int:
    """Write one in-app bell notification per mentioned active, unmuted room member (not the author).
    Returns how many rows were written. 0 while rooms are off. Never raises."""
    try:
        if not rooms_on():
            return 0
        candidates = mentioned_people(getattr(saved, "mentions", None), getattr(saved, "author_user_id", None))
        if not candidates:
            return 0
        recipients = _unmuted_members(db, room, candidates)
        if not recipients:
            return 0
        author = _author_info(db, saved)
        if author is None:
            return 0
        return _insert_bell_rows(db, _bell_payloads(room, saved, recipients, author), commit=commit)
    except Exception:
        logger.exception(BELL_FAILED, getattr(room, "id", None), getattr(saved, "id", None))
        return 0


def _events(workspace_id: Any, room_id: Any, message_id: Any, people: Tuple[int, ...]) -> Tuple[PushEvent, ...]:
    return tuple(
        PushEvent(workspace_id=str(workspace_id), event_type=ROOM_MENTION, link_type=ROOM_LINK_TYPE,
                  link_id=str(room_id), message_id=str(message_id), user_id=person)
        for person in people
    )


def announce(*, workspace_id: Any, room_id: Any, message_id: Any, author_user_id: Optional[int],
             mentions: Any) -> int:
    """Hand one ``room_mention`` push per person mentioned (not the author) to the push threads; how many
    were handed over. 0 while rooms are off. Never raises."""
    try:
        if not rooms_on():
            return 0
        events = _events(workspace_id, room_id, message_id, mentioned_people(mentions, author_user_id))
        for event in events:
            deliver_later(event)
    except Exception:
        logger.exception(ANNOUNCE_FAILED, room_id, message_id)
        return 0
    return len(events)


__all__ = ["announce", "mentioned_people", "notify_bell_mentions"]
