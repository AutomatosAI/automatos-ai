"""The chat list, ``GET /api/chat/history``: one page of a user's chats in a workspace; and the
search over them, ``GET /api/chat/search``, and a new chat's free title.

PRD-220 S2 ordered the list by most recent activity (``updated_at``, bumped on every
``save_message``), so a thread that just received a message surfaces first. PRD-266
(§4.9, US-007b) pages it with a chat-id cursor, ``starting_after``: a page holds the
chats that come after that chat in the list's own order. A tie on ``updated_at`` is
broken by ``id`` (both descending), so chats touched in the same instant page with no
gap and no repeat. A cursor that is not the caller's chat in this workspace raises
``ChatCursorNotFound``, which the route answers with 404.

PRD-315 (5.1): with words (``q``), the list holds only the chats whose title or messages hold them, in
the same order, rows and pages. The message search below answers messages and never looks at a title, so
it can't find a chat somebody named.

``history_row`` is the row each chat becomes in the route's answer (it moved here from
``api/chat.py``, which is over AGENTS.md's 800-line limit).

PRD-289 (§5.11, US-109): all three stay personal. A room's creator is its ``chats.user_id``, and a
room is no chat here: it is never listed, never searched, never a cursor (``starting_after`` naming a
room answers as an unknown chat does), and its title never numbers a new chat's. Rooms have their own
list and search, by membership, on ``/api/rooms``.
"""

import itertools
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy import and_, desc, or_, select, text
from sqlalchemy.orm import Query, Session

from core.models import Chat
from core.models.rooms import CHAT_KIND_ROOM
from core.utils.timestamps import utc_iso

SEARCH_MAX_RESULTS = 100
SEARCH_MAX_DAYS = 365
SEARCH_CONTENT_MAX_CHARS = 500
HISTORY_WORDS_MAX_CHARS = 200
_LIKE_ESCAPE = "\\"
# ``chats`` is the list's own table: the words are looked for in the messages of each chat it holds.
_SAID_IN_CHAT = text("""
    EXISTS (
        SELECT 1
        FROM messages m,
             jsonb_array_elements(
                 CASE WHEN jsonb_typeof(m.parts) = 'array' THEN m.parts ELSE CAST('[]' AS jsonb) END) AS p
        WHERE m.chat_id = chats.id
          AND p->>'text' ILIKE :said
    )
""")
_SEARCH = text("""
    SELECT m.id, m.chat_id, m.role, m.parts, m.created_at,
           c.title AS chat_title
    FROM messages m
    JOIN chats c ON c.id = m.chat_id
    WHERE c.user_id = :user_id
      AND c.kind <> :room
      AND c.workspace_id = :workspace_id
      AND m.created_at >= :since
      AND EXISTS (
          SELECT 1 FROM jsonb_array_elements(m.parts) AS p
          WHERE p->>'text' ILIKE :search
      )
    ORDER BY m.created_at DESC
    LIMIT :lim
""")
_FIRST_TITLE_NUMBER = 2  # the second chat called "Standup" is "Standup (2)"


class ChatCursorNotFound(LookupError):
    """``starting_after`` names no chat of this user in this workspace."""


def _users_chats(db: Session, user_id: int, workspace_id: Optional[uuid.UUID]) -> Query:
    """The user's chats, in ``workspace_id`` when one is given (as the list always was); never a room."""
    query = db.query(Chat).filter(Chat.user_id == user_id, Chat.kind != CHAT_KIND_ROOM)
    if workspace_id is not None:
        query = query.filter(Chat.workspace_id == workspace_id)
    return query


def _cursor_chat(chats: Query, starting_after: str) -> Chat:
    """The chat ``starting_after`` names among ``chats``; ``ChatCursorNotFound`` when none."""
    try:
        chat_id = uuid.UUID(str(starting_after))
    except ValueError:
        raise ChatCursorNotFound(starting_after) from None
    cursor = chats.filter(Chat.id == chat_id).first()
    if cursor is None:
        raise ChatCursorNotFound(starting_after)
    return cursor


def _after(cursor: Chat):
    """The filter for the chats that come after ``cursor`` in the list's order."""
    return or_(
        Chat.updated_at < cursor.updated_at,
        and_(Chat.updated_at == cursor.updated_at, Chat.id < cursor.id),
    )


def _literally(words: str) -> str:
    """``words`` in a LIKE pattern, taken as they are: ``%``, ``_`` and a backslash match only themselves."""
    return words.replace(_LIKE_ESCAPE, _LIKE_ESCAPE * 2).replace("%", r"\%").replace("_", r"\_")


def _holding(words: str):
    """The filter for the chats whose title or messages hold ``words`` (any case)."""
    pattern = f"%{_literally(words)}%"
    return or_(Chat.title.ilike(pattern, escape=_LIKE_ESCAPE), _SAID_IN_CHAT.bindparams(said=pattern))


def history_page(
    db: Session,
    user_id: int,
    limit: int,
    starting_after: Optional[str],
    workspace_id: Optional[uuid.UUID],
    words: Optional[str] = None,
) -> List[Chat]:
    """Up to ``limit`` of the user's chats, most recent activity first.

    With ``starting_after`` (a chat id), the chats after that one in the same order;
    raises ``ChatCursorNotFound`` when it is not this user's chat in this workspace.
    With ``words``, only the chats whose title or messages hold them; blank words filter nothing.
    """
    chats = _users_chats(db, user_id, workspace_id)
    if starting_after:
        chats = chats.filter(_after(_cursor_chat(chats, starting_after)))
    if words and words.strip():
        chats = chats.filter(_holding(words.strip()))
    return chats.order_by(desc(Chat.updated_at), desc(Chat.id)).limit(limit).all()


def history_row(chat: Chat, preview: Optional[str]) -> Dict[str, Any]:
    """One chat as ``GET /api/chat/history`` lists it; ``preview`` is its latest message, cut."""
    return {
        "id": str(chat.id),
        "userId": chat.user_id,
        "title": chat.title,
        "createdAt": utc_iso(chat.created_at),
        "updatedAt": utc_iso(chat.updated_at),
        "visibility": chat.visibility,
        "lastContext": chat.last_context,
        "lastMessagePreview": preview,
        # PRD-205 S7: 'auto' marks the thread where Auto speaks unprompted.
        "kind": chat.kind,
    }


def free_title(db: Session, user_id: int, base: str) -> str:
    """``base``, or ``base (N)`` with the smallest free number when one of the user's own chats (in any
    workspace, as titles always were) is called that already. One read, however many chats start with the
    same words. A room's title is not its creator's, so it takes none."""
    numbered = f"{_literally(base)} (%)"
    taken = frozenset(db.execute(
        select(Chat.title).where(
            Chat.user_id == user_id,
            Chat.kind != CHAT_KIND_ROOM,
            or_(Chat.title == base, Chat.title.like(numbered, escape=_LIKE_ESCAPE)),
        )
    ).scalars())
    if base not in taken:
        return base
    titles = (f"{base} ({number})" for number in itertools.count(_FIRST_TITLE_NUMBER))
    return next(title for title in titles if title not in taken)


def _search_row(row: Any) -> Dict[str, Any]:
    """One found message as ``GET /api/chat/search`` answers it."""
    parts = row.parts if isinstance(row.parts, list) else []
    text_content = " ".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))
    return {
        "message_id": str(row.id),
        "chat_id": str(row.chat_id),
        "chat_title": row.chat_title,
        "role": row.role,
        "content": text_content[:SEARCH_CONTENT_MAX_CHARS],
        "created_at": utc_iso(row.created_at),
    }


def search_messages(db: Session, *, user_id: int, workspace_id: Any, q: str, limit: int,
                    days: int) -> List[Dict[str, Any]]:
    """The messages of the user's own chats in the workspace whose text holds ``q`` (any case), newest
    first: at most ``limit`` (capped at ``SEARCH_MAX_RESULTS``), from the last ``days`` (capped at
    ``SEARCH_MAX_DAYS``). A room's messages are never among them."""
    since = datetime.utcnow() - timedelta(days=min(days, SEARCH_MAX_DAYS))
    rows = db.execute(_SEARCH, {
        "user_id": user_id, "room": CHAT_KIND_ROOM, "workspace_id": str(workspace_id), "since": since,
        "search": f"%{q}%", "lim": min(limit, SEARCH_MAX_RESULTS),
    }).fetchall()
    return [_search_row(row) for row in rows]
