"""One agent's replies in rooms, for the agent page (PRD-291 §4.3, §4.11, D24, US-307; PRD-289 §5.5, D15).

``GET /api/rooms/replies`` (``agent_replies_page``): the messages the agent wrote in rooms, newest first, each
``{"id", "room": {"id", "title"}, "createdAt", "excerpt", "parts"}``, with ``hasMore`` and ``nextBefore`` (a message id).

* **Only from the rooms of this workspace the caller is an active member of,** whatever their role, as the asks read
  beside it (``services.rooms.ask_views``): the workspace, the membership, the agent, what counts as a reply and the
  cursor are ONE predicate in the query, so a page is never filtered after its LIMIT. Another workspace's agent, an
  unknown id and an agent with no reply the caller may see are the same empty page.
* **A reply** is a message the agent wrote (``messages.author_agent_id``) as an agent (role ``assistant``) that has
  words, and is none of these: an ask's own message (an ``agent_asks`` row names it: the room's messages read shows
  it as the ask's line, ``ask_views.asks_of``); the note under an ask the asked agent did not take
  (``ask_delivery.NOTE_ORIGIN``); a turn's note for a turn that failed or was stopped (``TURN_ERROR_ORIGIN``); a
  turn's text saved in place of an answer it never got (``NO_ANSWER_SENTENCES``, the chat history's own rule). A
  post the agent made from the background (a Watch, a scheduled task) is a reply: it is the agent's, in the room.
* **The excerpt** is the room's own preview of a message (``views.preview``, the function the room list's latest
  message and the room search answer with), cut at ``REPLY_EXCERPT_MAX_CHARS``. The caller can read the message
  itself in the room (``GET /api/rooms/{id}/messages``), which shows every message of the room as it is stored, so
  the excerpt shows nothing the room does not.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy import text

from consumers.chatbot.model_history import NO_ANSWER_SENTENCES
from consumers.chatbot.turn_errors import TURN_ERROR_ORIGIN
from core.models.rooms import CHAT_KIND_ROOM
from core.utils.timestamps import utc_iso
from services.rooms.ask_delivery import NOTE_ORIGIN
from services.rooms.messages import AGENTS_ROLE
from services.rooms.views import PREVIEW_MAX_CHARS, message_parts_view, preview

NOT_A_MESSAGE = "That is not a message's id."
REPLY_EXCERPT_MAX_CHARS = PREVIEW_MAX_CHARS  # as long as the room list's preview of a room's latest message
HAS_WORDS = r"\S"  # a text part holding at least one character that is not white space

# The agent's replies (see the module docstring) in the rooms of this workspace the caller (:me) is an active
# member of, newest first, from below the cursor message (read under the same rooms and the same agent: a cursor
# the caller may not see pages nothing). Read along ``ix_messages_author_agent``. Each CASE keeps a ``parts`` that
# is no array from ``jsonb_array_elements``.
_AGENT_REPLIES_SQL = text(
    "WITH cursor_message AS ("
    "  SELECT b.created_at, b.id FROM messages b "
    "  JOIN chats bc ON bc.id = b.chat_id AND bc.kind = :kind AND bc.workspace_id = CAST(:ws AS uuid) "
    "  JOIN chat_members bm ON bm.chat_id = bc.id AND bm.user_id = :me AND bm.left_at IS NULL "
    "  WHERE b.id = CAST(:before AS uuid) AND b.author_agent_id = :agent"
    ") "
    "SELECT m.id, m.chat_id, m.parts, m.created_at, c.title AS room_title FROM messages m "
    "JOIN chats c ON c.id = m.chat_id AND c.kind = :kind AND c.workspace_id = CAST(:ws AS uuid) "
    "JOIN chat_members cm ON cm.chat_id = c.id AND cm.user_id = :me AND cm.left_at IS NULL "
    "WHERE m.author_agent_id = :agent AND m.role = :agents_role "
    "AND (CAST(:before AS uuid) IS NULL OR (m.created_at, m.id) < (SELECT created_at, id FROM cursor_message)) "
    "AND NOT EXISTS (SELECT 1 FROM agent_asks k WHERE k.message_id = m.id) "
    "AND COALESCE(m.source->>'origin', '') NOT IN (:turn_note, :ask_note) "
    "AND EXISTS (SELECT 1 FROM jsonb_array_elements(CASE WHEN jsonb_typeof(m.parts) = 'array' THEN m.parts "
    "  ELSE CAST('[]' AS jsonb) END) AS p WHERE p->>'type' = 'text' AND p->>'text' ~ :has_words) "
    "AND NOT EXISTS (SELECT 1 FROM jsonb_array_elements(CASE WHEN jsonb_typeof(m.parts) = 'array' THEN m.parts "
    "  ELSE CAST('[]' AS jsonb) END) AS p, unnest(CAST(:no_answer AS text[])) AS said "
    "  WHERE p->>'type' = 'text' AND strpos(p->>'text', said) > 0) "
    "ORDER BY m.created_at DESC, m.id DESC LIMIT :lim"
)


class ReplyCursorRefused(ValueError):
    """A ``before`` cursor that is no message id at all."""


def _cursor(before: Any) -> Optional[str]:
    if before is None:
        return None
    try:
        return str(before if isinstance(before, uuid.UUID) else uuid.UUID(str(before)))
    except (TypeError, ValueError, AttributeError):
        raise ReplyCursorRefused(NOT_A_MESSAGE) from None


def _row_view(row: Any) -> Dict[str, Any]:
    return {"id": str(row.id), "room": {"id": str(row.chat_id), "title": row.room_title},
            "createdAt": utc_iso(row.created_at), "excerpt": preview(row.parts, REPLY_EXCERPT_MAX_CHARS),
            "parts": message_parts_view(row.parts)}


def agent_replies_page(db: Any, workspace_id: Any, user_id: int, agent_id: int, *, limit: int,
                       before: Any = None) -> Dict[str, Any]:
    """Up to ``limit`` of the agent's replies, newest first, older than the message ``before`` names, from the rooms
    the caller (``user_id``) is an active member of (see the module docstring). ``ReplyCursorRefused`` for a cursor
    that is no id."""
    rows = db.execute(_AGENT_REPLIES_SQL, {
        "kind": CHAT_KIND_ROOM, "ws": str(workspace_id), "me": int(user_id), "agent": int(agent_id),
        "before": _cursor(before), "agents_role": AGENTS_ROLE, "turn_note": TURN_ERROR_ORIGIN,
        "ask_note": NOTE_ORIGIN, "has_words": HAS_WORDS, "no_answer": list(NO_ANSWER_SENTENCES),
        "lim": int(limit) + 1,
    }).fetchall()
    page: List[Any] = list(rows[:limit])
    has_more = len(rows) > limit
    return {"replies": [_row_view(row) for row in page], "hasMore": has_more,
            "nextBefore": str(page[-1].id) if has_more and page else None}


__all__ = ["NOT_A_MESSAGE", "REPLY_EXCERPT_MAX_CHARS", "ReplyCursorRefused", "agent_replies_page"]
