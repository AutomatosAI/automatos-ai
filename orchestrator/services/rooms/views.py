"""What the room routes answer (PRD-289 Wave 1, US-103, US-104): one shape for each thing, used by every
route that shows it.

* A message: ``{id, role, author, mentions, replyTo, parts, attachments, source, createdAt, ask}``. ``author``
  is ``{type: "user" | "agent", id, name}``, or null when the author is gone (or the message has none).
  ``mentions`` is the server-checked list, ``[]`` for none. ``ask`` is the agent's ask the message is
  (``services.rooms.ask_views``, PRD-289 Wave 2), null for every other message.
* A member: ``{type: "user" | "agent", id, name, role, addedAt}``; for agents, also ``status`` and ``canAnswer``
  when known (``canAnswer`` is false for paused, inactive, or CLI session agents).
* A room: ``{id, title, roomKind, roomKindLabel, createdAt, updatedAt, myRole, myMuted, members, memberCount,
  peopleCount, agentCount}``; in the caller's list, a summary without ``members`` and with
  ``lastMessage`` (``{id, author, text, createdAt}`` or null). ``myMuted`` (PRD-289 Wave 4, D12) is
  whether the caller muted the room: false for a caller who is no member. ``roomKindLabel`` (PRD-290 §5.4) is the
  kind as a person reads it (``services.rooms.kinds.kind_label``): never a module's whole ``<module id>/<name>``.

Times are ISO strings with an explicit offset (``core.utils.timestamps.utc_iso``).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from core.models.rooms import MENTION_AGENT, MENTION_USER
from core.utils.timestamps import utc_iso
from services.rooms.roster import UNNAMED_AGENT, UNNAMED_PERSON, Roster, RosterEntry

PREVIEW_MAX_CHARS = 140
ELLIPSIS = "…"
TEXT_PART = "text"
REASONING_PART = "reasoning"
NARRATION_PART = "narration"
RECEIPTS_PART = "receipts"
REMOVED_PART = "removed"
PICTURE_PART = "picture"
RECEIPT_KEYS = ("action", "kind", "status", "subject", "effect", "link", "reason")


def _safe_receipt_link(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.startswith("/") and not value.startswith("//"):
        return value
    return None


def _receipt_view(item: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(item, Mapping):
        return None
    sanitized: Dict[str, Any] = {}
    for key in RECEIPT_KEYS:
        if key not in item:
            continue
        value = item[key]
        if key == "link":
            sanitized[key] = _safe_receipt_link(value)
        elif value is None or isinstance(value, str):
            sanitized[key] = value
    return sanitized


def _text_part_view(part: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    text = part.get("text")
    return {"type": TEXT_PART, "text": text} if isinstance(text, str) else None


def _note_part_view(part: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    kind = part["type"]
    value = part.get(kind) if isinstance(part.get(kind), str) else part.get("text")
    return {"type": kind, kind: value} if isinstance(value, str) and value else None


def _receipts_part_view(part: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    raw = part.get("receipts")
    if not isinstance(raw, list):
        return None
    receipts = [r for item in raw if (r := _receipt_view(item)) is not None]
    return {"type": RECEIPTS_PART, "receipts": receipts}


def _marker_part_view(part: Mapping[str, Any]) -> Dict[str, Any]:
    return {"type": part["type"]}


_PART_PROJECTORS = {
    TEXT_PART: _text_part_view,
    REASONING_PART: _note_part_view,
    NARRATION_PART: _note_part_view,
    RECEIPTS_PART: _receipts_part_view,
    REMOVED_PART: _marker_part_view,
    PICTURE_PART: _marker_part_view,
}


def _part_view(part: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(part, Mapping):
        return None
    projector = _PART_PROJECTORS.get(part.get("type"))
    return projector(part) if projector is not None else None


def message_parts_view(parts: Any) -> List[Dict[str, Any]]:
    """A room message's parts projected to public fields only (never leaking private keys)."""
    if not isinstance(parts, list):
        return []
    return [shown for part in parts if (shown := _part_view(part)) is not None]


def parts_text(parts: Any) -> str:
    """The text of a message's text parts (``type == "text"``), joined by spaces."""
    if not isinstance(parts, list):
        return ""
    return " ".join(
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and part.get("type") == TEXT_PART
        and isinstance(part.get("text"), str)
        and part["text"]
    ).strip()


def preview(parts: Any, limit: int = PREVIEW_MAX_CHARS) -> str:
    """A message's text cut to ``limit`` characters."""
    text = parts_text(parts)
    return text if len(text) <= limit else text[: limit - 1] + ELLIPSIS


def author_view(row: Any, user_names: Mapping[int, str], agent_names: Mapping[int, str]) -> Optional[Dict[str, Any]]:
    """A message's author, or None when it names none (gone, or a row from before authors)."""
    user_id, agent_id = getattr(row, "author_user_id", None), getattr(row, "author_agent_id", None)
    if user_id is not None:
        return {"type": MENTION_USER, "id": user_id, "name": user_names.get(user_id) or UNNAMED_PERSON}
    if agent_id is not None:
        return {"type": MENTION_AGENT, "id": agent_id, "name": agent_names.get(agent_id) or UNNAMED_AGENT}
    return None


def message_view(row: Any, user_names: Mapping[int, str], agent_names: Mapping[int, str],
                 ask: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A room message as every room route shows it; ``ask`` is the ask it is, if any."""
    reply_to = getattr(row, "reply_to_message_id", None)
    return {
        "id": str(row.id),
        "role": row.role,
        "author": author_view(row, user_names, agent_names),
        "mentions": list(row.mentions or []),
        "replyTo": str(reply_to) if reply_to is not None else None,
        "parts": message_parts_view(row.parts),
        "attachments": row.attachments or [],
        "source": row.source,
        "createdAt": utc_iso(row.created_at),
        "ask": ask,
    }


def last_message_view(row: Any, user_names: Mapping[int, str], agent_names: Mapping[int, str]) -> Dict[str, Any]:
    """A room's latest message, as its list shows it."""
    return {"id": str(row.id), "author": author_view(row, user_names, agent_names), "text": preview(row.parts),
            "createdAt": utc_iso(row.created_at)}


def member_view(entry: RosterEntry) -> Dict[str, Any]:
    """A shown member."""
    view: Dict[str, Any] = {
        "type": entry.kind,
        "id": entry.id,
        "name": entry.name,
        "role": entry.role,
        "addedAt": utc_iso(entry.added_at),
    }
    if entry.kind == MENTION_AGENT:
        if entry.status is not None:
            view["status"] = entry.status
        if entry.can_answer is not None:
            view["canAnswer"] = entry.can_answer
    return view


def _counts(people: int, agents: int) -> Dict[str, int]:
    return {"memberCount": people + agents, "peopleCount": people, "agentCount": agents}


def room_view(room: Any, roster: Roster, my_role: Optional[str], my_muted: bool = False, *,
              kind_label: str, linked_task: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A room with its members, as the caller sees it (``my_role`` None for a manager who is no member);
    ``kind_label`` is its kind's label; ``linked_task`` is the ticket it was opened from, if any."""
    return {
        "id": str(room.id), "title": room.title, "roomKind": room.room_kind, "roomKindLabel": kind_label,
        "createdAt": utc_iso(room.created_at), "updatedAt": utc_iso(room.updated_at), "myRole": my_role,
        "myMuted": bool(my_muted),
        "members": [member_view(entry) for entry in roster.entries],
        **_counts(len(roster.people), len(roster.agents)),
        "linked_task": linked_task,
    }


def room_summary(room: Any, my_role: str, members: Sequence[Any], last: Optional[Dict[str, Any]],
                 my_muted: bool = False, *, kind_label: str, unread_count: int = 0) -> Dict[str, Any]:
    """A room in the caller's list: its counts (of ``members``, shown memberships), latest message, unread
    count and its kind's label (``kind_label``)."""
    agents = sum(1 for row in members if row.agent_id is not None)
    return {
        "id": str(room.id), "title": room.title, "roomKind": room.room_kind, "roomKindLabel": kind_label,
        "createdAt": utc_iso(room.created_at), "updatedAt": utc_iso(room.updated_at), "myRole": my_role,
        "myMuted": bool(my_muted), "unreadCount": int(unread_count),
        **_counts(len(members) - agents, agents), "lastMessage": last,
    }


def author_ids(rows: Sequence[Any]) -> tuple[List[int], List[int]]:
    """The people and agents who wrote ``rows``."""
    return ([row.author_user_id for row in rows if getattr(row, "author_user_id", None) is not None],
            [row.author_agent_id for row in rows if getattr(row, "author_agent_id", None) is not None])


__all__ = [
    "author_ids",
    "author_view",
    "last_message_view",
    "member_view",
    "message_parts_view",
    "message_view",
    "parts_text",
    "preview",
    "room_summary",
    "room_view",
]
