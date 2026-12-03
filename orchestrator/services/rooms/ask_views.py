"""What the room and the read show of agents' asks (PRD-289 Wave 2, D14, US-205).

* **A message that is an ask** carries ``ask``: ``{"id", "state", "reason", "to": {"type": "agent", "id",
  "name"}, "waits", "replyMessageId"}``; every other message carries ``"ask": null``. ``asks_of`` reads the asks
  of a page of messages in ONE query (joined to the asked agents' names).
* **One agent's asks** (``GET /api/rooms/asks``, ``agent_asks_page``): received and sent, newest first, each
  ``{"id", "direction": "sent" | "received", "other": {"type": "agent", "id", "name"}, "room": {"id",
  "title"}, "state", "createdAt", "answeredAt"}``, with ``hasMore`` and ``nextBefore`` (an ask id). Only from
  the rooms of this workspace the caller is an active member of, whatever their role: the membership, the
  agent and the cursor are ONE predicate in the query, so a page is never filtered after its LIMIT. No ask text.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional

from sqlalchemy import text

from core.models.agent_asks import AgentAsk
from core.models.core import Agent
from core.models.rooms import CHAT_KIND_ROOM, MENTION_AGENT
from core.utils.timestamps import utc_iso
from services.rooms.roster import UNNAMED_AGENT

SENT, RECEIVED = "sent", "received"
NOT_AN_ASK = "That is not an ask's id."

# One agent's asks in the rooms of this workspace the caller is an active member of, newest first, from below
# the cursor ask (read under the same predicate: a cursor the caller may not see pages nothing). Two branches,
# its sent asks and its received ones, each read newest first along its own index (``ix_agent_asks_from_agent``,
# ``ix_agent_asks_to_agent``) under the same membership predicate and cursor, each cut at the page's size; then
# the two together ordered and cut again. An OR of the two would sort every ask the agent ever had.
_AGENT_ASKS_SQL = text(
    "WITH cursor_ask AS ("
    "  SELECT b.created_at, b.id FROM agent_asks b "
    "  JOIN chats bc ON bc.id = b.chat_id AND bc.kind = :kind AND bc.workspace_id = CAST(:ws AS uuid) "
    "  JOIN chat_members bm ON bm.chat_id = bc.id AND bm.user_id = :me AND bm.left_at IS NULL "
    "  WHERE b.id = CAST(:before AS uuid) AND b.workspace_id = CAST(:ws AS uuid) "
    "  AND (b.from_agent_id = :agent OR b.to_agent_id = :agent)"
    "), picked AS ("
    "  (SELECT a.id, a.created_at FROM agent_asks a "
    "   JOIN chats c ON c.id = a.chat_id AND c.kind = :kind AND c.workspace_id = CAST(:ws AS uuid) "
    "   JOIN chat_members cm ON cm.chat_id = c.id AND cm.user_id = :me AND cm.left_at IS NULL "
    "   WHERE a.from_agent_id = :agent AND a.workspace_id = CAST(:ws AS uuid) "
    "   AND (CAST(:before AS uuid) IS NULL OR (a.created_at, a.id) < (SELECT created_at, id FROM cursor_ask)) "
    "   ORDER BY a.created_at DESC, a.id DESC LIMIT :lim) "
    "  UNION ALL "
    "  (SELECT a.id, a.created_at FROM agent_asks a "
    "   JOIN chats c ON c.id = a.chat_id AND c.kind = :kind AND c.workspace_id = CAST(:ws AS uuid) "
    "   JOIN chat_members cm ON cm.chat_id = c.id AND cm.user_id = :me AND cm.left_at IS NULL "
    "   WHERE a.to_agent_id = :agent AND a.from_agent_id <> :agent AND a.workspace_id = CAST(:ws AS uuid) "
    "   AND (CAST(:before AS uuid) IS NULL OR (a.created_at, a.id) < (SELECT created_at, id FROM cursor_ask)) "
    "   ORDER BY a.created_at DESC, a.id DESC LIMIT :lim)"
    ") "
    "SELECT a.id, a.from_agent_id, a.to_agent_id, a.state, a.created_at, a.answered_at, a.chat_id, "
    "c.title AS room_title, o.name AS other_name "
    "FROM picked p JOIN agent_asks a ON a.id = p.id "
    "JOIN chats c ON c.id = a.chat_id "
    "LEFT JOIN agents o ON o.id = CASE WHEN a.from_agent_id = :agent THEN a.to_agent_id ELSE a.from_agent_id END "
    "ORDER BY a.created_at DESC, a.id DESC LIMIT :lim"
)


class AskCursorRefused(ValueError):
    """A ``before`` cursor that is no ask id at all."""


def ask_view(ask: AgentAsk, to_name: Optional[str]) -> Dict[str, Any]:
    """An ask, as the message that is it shows it."""
    return {"id": str(ask.id), "state": ask.state, "reason": ask.reason,
            "to": {"type": MENTION_AGENT, "id": ask.to_agent_id, "name": to_name or UNNAMED_AGENT},
            "waits": bool(ask.waits), "replyMessageId": str(ask.reply_message_id) if ask.reply_message_id else None}


def asks_of(db: Any, room_id: Any, message_ids: Iterable[Any]) -> Mapping[str, Dict[str, Any]]:
    """The ask each of these messages of the room is, by message id, in one query; a message that is no ask
    is absent."""
    wanted = list({mid for mid in message_ids if mid is not None})
    if not wanted:
        return {}
    rows = (db.query(AgentAsk, Agent.name).outerjoin(Agent, Agent.id == AgentAsk.to_agent_id)
            .filter(AgentAsk.chat_id == room_id, AgentAsk.message_id.in_(wanted)).all())
    return {str(ask.message_id): ask_view(ask, name) for ask, name in rows}


def _cursor(before: Any) -> Optional[str]:
    if before is None:
        return None
    try:
        return str(before if isinstance(before, uuid.UUID) else uuid.UUID(str(before)))
    except (TypeError, ValueError, AttributeError):
        raise AskCursorRefused(NOT_AN_ASK) from None


def _row_view(row: Any, agent_id: int) -> Dict[str, Any]:
    sent = int(row.from_agent_id) == int(agent_id)
    other = row.to_agent_id if sent else row.from_agent_id
    return {"id": str(row.id), "direction": SENT if sent else RECEIVED,
            "other": {"type": MENTION_AGENT, "id": other, "name": row.other_name or UNNAMED_AGENT},
            "room": {"id": str(row.chat_id), "title": row.room_title}, "state": row.state,
            "createdAt": utc_iso(row.created_at), "answeredAt": utc_iso(row.answered_at)}


def agent_asks_page(db: Any, workspace_id: Any, user_id: int, agent_id: int, *, limit: int,
                    before: Any = None) -> Dict[str, Any]:
    """Up to ``limit`` of the agent's asks, sent and received, newest first, older than the ask ``before`` names,
    from the rooms the caller (``user_id``) is an active member of (see the module docstring).
    ``AskCursorRefused`` for a cursor that is no id."""
    rows = db.execute(_AGENT_ASKS_SQL, {"kind": CHAT_KIND_ROOM, "ws": str(workspace_id), "me": int(user_id),
                                        "agent": int(agent_id), "before": _cursor(before),
                                        "lim": int(limit) + 1}).fetchall()
    page: List[Any] = list(rows[:limit])
    has_more = len(rows) > limit
    return {"asks": [_row_view(row, agent_id) for row in page], "hasMore": has_more,
            "nextBefore": str(page[-1].id) if has_more and page else None}


__all__ = ["AskCursorRefused", "NOT_AN_ASK", "RECEIVED", "SENT", "agent_asks_page", "ask_view", "asks_of"]
