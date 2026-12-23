"""The room routes' reads (PRD-289 Wave 1, US-103, §5.11). Nothing here writes.

* ``rooms_of``: the caller's rooms in a workspace (active membership), most recent activity first, each
  with its counts and latest message; with an agent's id, only those the agent is an active member of
  (PRD-291 §4.3, the agent page's General tab).
* ``room_detail``: a room with its shown members (``services.rooms.roster``) and whether the caller muted it.
* Each room answers its kind's label (``services.rooms.kinds.kind_label``), each kind read once per answer.
* ``messages_page``: a room's messages, oldest first within a page, paged back by a ``before`` cursor.
* ``search_messages``: messages that contain the words, over the rooms the caller is an active member of
  in this workspace, and no others (§5.11: search over rooms is by membership), from the last ``days``
  (``SEARCH_DAYS_DEFAULT``, at most ``SEARCH_DAYS_MAX``, as the personal search's window).

Each answers the shapes in ``services.rooms.views``.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import and_, exists, func, select, text, true, tuple_
from sqlalchemy.orm import aliased, load_only

from core.models.core import Chat, Message
from core.models.rooms import CHAT_KIND_ROOM, ChatMember
from core.utils.timestamps import utc_iso
from services.rooms.ask_views import asks_of
from services.rooms.kinds import kind_label, kind_labels
from services.rooms.roster import names_of, room_roster, shown_rows_by_room
from services.rooms.views import (
    author_ids, author_view, last_message_view, message_view, preview, room_summary, room_view,
)

NOT_IN_THIS_ROOM = "That message is not in this room."
LIKE_ESCAPE = "\\"
SEARCH_DAYS_DEFAULT = 30
SEARCH_DAYS_MAX = 365

_MESSAGE_COLUMNS = (Message.id, Message.chat_id, Message.role, Message.parts, Message.attachments, Message.source,
                    Message.created_at, Message.author_user_id, Message.author_agent_id, Message.mentions,
                    Message.reply_to_message_id, Message.author_end_user_record_id)

# Messages since :since in this workspace's rooms that the person is an active member of, whose text holds
# :pattern. The CASE keeps a ``parts`` that is no array from ever reaching ``jsonb_array_elements``.
_SEARCH_SQL = text(
    "SELECT m.id, m.chat_id, m.parts, m.author_user_id, m.author_agent_id, m.created_at, c.title AS room_title "
    "FROM messages m "
    "JOIN chats c ON c.id = m.chat_id AND c.kind = :kind AND c.workspace_id = CAST(:ws AS uuid) "
    "JOIN chat_members cm ON cm.chat_id = c.id AND cm.user_id = :me AND cm.left_at IS NULL "
    "WHERE m.created_at >= :since AND CASE WHEN jsonb_typeof(m.parts) = 'array' THEN EXISTS ("
    "  SELECT 1 FROM jsonb_array_elements(m.parts) AS p "
    "  WHERE p->>'type' = 'text' AND p->>'text' ILIKE :pattern ESCAPE '\\') "
    "ELSE false END "
    "ORDER BY m.created_at DESC, m.id DESC LIMIT :lim"
)


class CursorRefused(ValueError):
    """A ``before`` cursor that names no message of this room."""


def _uuid(value: Any) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def _latest_messages(db: Any, room_ids: List[Any]) -> Dict[Any, Any]:
    """Each room's latest message, in one read that reads one message per room (a LATERAL ``LIMIT 1``)."""
    if not room_ids:
        return {}
    latest = select(Message.id, Message.parts, Message.author_user_id, Message.author_agent_id,
                    Message.created_at).where(Message.chat_id == Chat.id).order_by(
        Message.created_at.desc(), Message.id.desc()).limit(1).correlate(Chat).lateral("latest")
    rows = db.execute(select(Chat.id.label("chat_id"), latest.c.id, latest.c.parts, latest.c.author_user_id,
                             latest.c.author_agent_id, latest.c.created_at).select_from(Chat).join(latest, true())
                      .where(Chat.id.in_(room_ids))).all()
    return {row.chat_id: row for row in rows}


def _unread_counts(db: Any, workspace: uuid.UUID, user_id: int, room_ids: List[Any]) -> Dict[Any, int]:
    """Unread message count per room for ``user_id`` in one batched SQL query: messages created after the
    member's ``last_read_at`` (or membership ``created_at`` when NULL), excluding the viewer's own messages."""
    if not room_ids:
        return {}
    watermark = func.timezone("UTC", func.coalesce(ChatMember.last_read_at, ChatMember.created_at))
    stmt = (
        select(ChatMember.chat_id, func.count(Message.id).label("unread_count"))
        .join(
            Message,
            and_(
                Message.chat_id == ChatMember.chat_id,
                Message.created_at > watermark,
                Message.author_user_id.is_distinct_from(user_id),
            ),
        )
        .where(
            ChatMember.workspace_id == workspace,
            ChatMember.user_id == user_id,
            ChatMember.left_at.is_(None),
            ChatMember.chat_id.in_(room_ids),
        )
        .group_by(ChatMember.chat_id)
    )
    return {row.chat_id: int(row.unread_count) for row in db.execute(stmt).all()}


def _holds_agent(workspace: uuid.UUID, agent_id: int) -> Any:
    """The room (``Chat``, correlated) holds the agent as an active member: the definition
    ``services.rooms.members.agent_membership`` reads (its row, ``left_at`` NULL), in the room's workspace."""
    held = aliased(ChatMember)
    return exists().where(held.chat_id == Chat.id, held.agent_id == agent_id, held.left_at.is_(None),
                          held.workspace_id == workspace).correlate(Chat)


def rooms_of(db: Any, workspace_id: Any, user_id: int, limit: int,
             agent_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """The person's rooms in this workspace, most recent activity first, at most ``limit``. With ``agent_id``,
    only those in which that agent is an active member (PRD-291 §4.3): the filter is in the query, before the
    limit, and only narrows the caller's own rooms, so an agent of another workspace, an unknown id or an agent
    in none of them is the same empty list."""
    workspace = _uuid(workspace_id)
    query = db.query(Chat, ChatMember.role, ChatMember.muted).join(ChatMember, ChatMember.chat_id == Chat.id).filter(
        ChatMember.user_id == user_id, ChatMember.left_at.is_(None), ChatMember.workspace_id == workspace,
        Chat.workspace_id == workspace, Chat.kind == CHAT_KIND_ROOM,
    )
    if agent_id is not None:
        query = query.filter(_holds_agent(workspace, agent_id))
    rows = query.order_by(Chat.updated_at.desc(), Chat.id.desc()).limit(limit).all()
    room_ids = [room.id for room, _role, _muted in rows]
    members = shown_rows_by_room(db, workspace, room_ids)
    latest = _latest_messages(db, room_ids)
    unread = _unread_counts(db, workspace, user_id, room_ids)
    user_names, agent_names = names_of(db, *author_ids(list(latest.values())))
    labels = kind_labels(db, (room.room_kind for room, _role, _muted in rows))
    return [
        room_summary(room, role, members.get(room.id, []),
                     last_message_view(latest[room.id], user_names, agent_names) if room.id in latest else None,
                     my_muted=muted, kind_label=labels[room.room_kind], unread_count=unread.get(room.id, 0))
        for room, role, muted in rows
    ]


def room_detail(db: Any, room: Any, my_role: Optional[str], my_muted: bool = False) -> Dict[str, Any]:
    """``room`` with its shown members, as the caller sees it (``my_muted``: their membership is muted)."""
    from services.rooms.ticket_rooms import linked_task_for_room

    return room_view(
        room,
        room_roster(db, room),
        my_role,
        my_muted,
        kind_label=kind_label(db, room.room_kind),
        linked_task=linked_task_for_room(db, room),
    )


def _anchor(db: Any, room: Any, before: Any) -> Any:
    try:
        wanted = _uuid(before)
    except (TypeError, ValueError, AttributeError):
        raise CursorRefused(NOT_IN_THIS_ROOM) from None
    anchor = db.query(Message.created_at, Message.id).filter(Message.id == wanted, Message.chat_id == room.id).first()
    if anchor is None:
        raise CursorRefused(NOT_IN_THIS_ROOM)
    return anchor


def page_rows(db: Any, room: Any, *, before: Any = None, limit: int) -> Tuple[List[Any], bool]:
    """Up to ``limit`` of ``room``'s messages older than the message ``before`` names (the latest ones without
    it), oldest first, and whether older ones remain. ``CursorRefused`` for a cursor that is no message of this
    room. ``messages_page`` and a product's page (``services.rooms.product_views``, PRD-303) both read it."""
    query = db.query(Message).options(load_only(*_MESSAGE_COLUMNS)).filter(Message.chat_id == room.id)
    if before is not None:
        anchor = _anchor(db, room, before)
        query = query.filter(tuple_(Message.created_at, Message.id) < tuple_(anchor.created_at, anchor.id))
    rows = query.order_by(Message.created_at.desc(), Message.id.desc()).limit(limit + 1).all()
    return list(reversed(rows[:limit])), len(rows) > limit


def messages_page(db: Any, room: Any, *, before: Any = None, limit: int) -> Dict[str, Any]:
    """Up to ``limit`` of ``room``'s messages older than the message ``before`` names (the latest ones
    without it), oldest first; ``hasMore`` says whether older ones remain and ``nextBefore`` is the cursor
    for them. ``CursorRefused`` for a cursor that is no message of this room."""
    page, has_more = page_rows(db, room, before=before, limit=limit)
    user_names, agent_names = names_of(db, *author_ids(page))
    asks = asks_of(db, room.id, [row.id for row in page])
    return {
        "messages": [message_view(row, user_names, agent_names, asks.get(str(row.id))) for row in page],
        "hasMore": has_more,
        "nextBefore": str(page[0].id) if has_more and page else None,
    }


def one_message(db: Any, row: Any) -> Dict[str, Any]:
    """One room message, in the shape ``messages_page`` answers each."""
    user_names, agent_names = names_of(db, *author_ids([row]))
    return message_view(row, user_names, agent_names, asks_of(db, row.chat_id, [row.id]).get(str(row.id)))


def _like(words: str) -> str:
    escaped = words.replace(LIKE_ESCAPE, LIKE_ESCAPE * 2).replace("%", LIKE_ESCAPE + "%").replace("_", LIKE_ESCAPE + "_")
    return f"%{escaped}%"


def search_messages(db: Any, workspace_id: Any, user_id: int, words: str, limit: int,
                    days: int = SEARCH_DAYS_DEFAULT) -> Dict[str, Any]:
    """Up to ``limit`` messages, newest first, whose text holds ``words``, from the rooms of this workspace
    the person is an active member of, written in the last ``days`` (at most ``SEARCH_DAYS_MAX``).
    ``messages.created_at`` is naive UTC (``ChatService.save_message``), so the window is too."""
    since = datetime.utcnow() - timedelta(days=min(days, SEARCH_DAYS_MAX))
    rows = db.execute(_SEARCH_SQL, {"kind": CHAT_KIND_ROOM, "ws": str(workspace_id), "me": user_id, "since": since,
                                    "pattern": _like(words), "lim": limit}).fetchall()
    user_names, agent_names = names_of(db, *author_ids(rows))
    results = [
        {"messageId": str(row.id), "roomId": str(row.chat_id), "roomTitle": row.room_title,
         "author": author_view(row, user_names, agent_names), "text": preview(row.parts),
         "createdAt": utc_iso(row.created_at)}
        for row in rows
    ]
    return {"query": words, "total": len(results), "results": results}


__all__ = [
    "CursorRefused",
    "NOT_IN_THIS_ROOM",
    "SEARCH_DAYS_DEFAULT",
    "SEARCH_DAYS_MAX",
    "messages_page",
    "one_message",
    "page_rows",
    "room_detail",
    "rooms_of",
    "search_messages",
]
