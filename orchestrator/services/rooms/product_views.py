"""What the product routes answer (PRD-303 §5.3, §5.4): a product room, its members and its messages, as a product's
server key is shown them.

No internal number of core leaves for an end user or an agent: an end user is named by the id their product knows
them by, an agent by its public id.

* A member: ``{type: "end_user", id: <end-user id>, name: <display name>, role, addedAt}`` or ``{type: "agent",
  id: <public id>, name, role, addedAt, status, canAnswer}``.
* A room: ``{id, title, roomKind, createdAt, updatedAt, members, memberCount, endUserCount, agentCount}``.
* A message: ``{id, role, author, mentions, replyTo, parts, source, createdAt}``. ``author`` is a member's shape
  without role and times (``{type, id, name}``), or null when it names no one any more (the end user was erased).
  ``mentions`` name members the same way; one that names no one any more is left out.
* **What leaves core is text** (``shown_parts``, ``shown_source``): a product relays a page to its end users, and an
  agent's saved reply also holds its reasoning, narration and receipts (what its tool calls did), and its
  ``source`` internal ids (the key's, for an agent post). So ``parts`` are the text parts only, each
  ``{type: "text", text}``, the ``{type: "removed"}`` line an erase leaves, and ``{type: "picture"}`` where a
  post carried a picture (PRD-310: the product keeps its own copy, by message id; core keeps none); ``source``
  is ``{origin}`` (for example ``product_post``, or ``turn_error`` for a turn's failure note) or null;
  attachments are not shown.
* A page: ``{messages, hasMore, nextBefore}`` (``services.rooms.reads.page_rows``).

An end user who left the room keeps their id on their messages, with no name: the name lived on the membership.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from core.attachment_refs import PICTURE_PART
from core.models.core import Agent
from core.models.rooms import MENTION_AGENT, MENTION_END_USER, ChatMember
from core.utils.agent_resolver import public_id_text
from core.utils.timestamps import utc_iso
from services.rooms.erasure import MESSAGE_PART_REMOVED
from services.rooms.reads import page_rows
from services.rooms.views import TEXT_PART
from services.rooms.roster import UNNAMED_AGENT, Roster, end_user_ids_of, room_roster


@dataclass(frozen=True)
class Names:
    """How a page's agents and end users are shown: agents' public ids and names by internal id; end users' ids
    by consent record id, and the display names of those who are members now."""

    agent_ids: Mapping[int, Optional[str]]
    agent_names: Mapping[int, str]
    end_user_ids: Mapping[str, str]
    end_user_names: Mapping[str, str]


def _agents(db: Any, agent_ids: Sequence[int]) -> Dict[int, Any]:
    wanted = sorted({int(agent_id) for agent_id in agent_ids})
    if not wanted:
        return {}
    return {row.id: row for row in db.query(Agent.id, Agent.public_id, Agent.name).filter(Agent.id.in_(wanted)).all()}


def agent_public_ids(db: Any, agent_ids: Sequence[int]) -> Dict[int, Optional[str]]:
    """The agents' public ids by internal id: what a product is shown of an agent."""
    return {i: public_id_text(row.public_id) for i, row in _agents(db, agent_ids).items()}


def _display_names(db: Any, room_id: Any) -> Dict[str, str]:
    rows = db.query(ChatMember.end_user_record_id, ChatMember.display_name).filter(
        ChatMember.chat_id == room_id, ChatMember.left_at.is_(None), ChatMember.end_user_record_id.isnot(None)).all()
    return {str(row.end_user_record_id): row.display_name for row in rows if row.display_name}


def _mentioned(rows: Sequence[Any], kind: str) -> List[Any]:
    return [mention.get("id") for row in rows for mention in (row.mentions or [])
            if isinstance(mention, Mapping) and mention.get("type") == kind]


def names_for(db: Any, room_id: Any, rows: Sequence[Any]) -> Names:
    """The names a page of ``rows`` needs: its authors' and the members its mentions name."""
    agent_ids = [r.author_agent_id for r in rows if r.author_agent_id is not None] + [
        i for i in _mentioned(rows, MENTION_AGENT) if isinstance(i, int)]
    records = [r.author_end_user_record_id for r in rows if getattr(r, "author_end_user_record_id", None)] + [
        i for i in _mentioned(rows, MENTION_END_USER) if i]
    agents = _agents(db, agent_ids)
    return Names(agent_ids={i: public_id_text(row.public_id) for i, row in agents.items()},
                 agent_names={i: row.name for i, row in agents.items()},
                 end_user_ids=end_user_ids_of(db, records), end_user_names=_display_names(db, room_id))


def _agent_ref(agent_id: int, names: Names) -> Optional[Dict[str, Any]]:
    public_id = names.agent_ids.get(agent_id)
    if public_id is None:
        return None
    return {"type": MENTION_AGENT, "id": public_id, "name": names.agent_names.get(agent_id) or UNNAMED_AGENT}


def _end_user_ref(record_id: Any, names: Names) -> Optional[Dict[str, Any]]:
    end_user_id = names.end_user_ids.get(str(record_id))
    if end_user_id is None:
        return None
    return {"type": MENTION_END_USER, "id": end_user_id, "name": names.end_user_names.get(str(record_id))}


def author_ref(row: Any, names: Names) -> Optional[Dict[str, Any]]:
    """A message's author as a product sees it, or None when it names no one any more."""
    if row.author_agent_id is not None:
        return _agent_ref(row.author_agent_id, names)
    record = getattr(row, "author_end_user_record_id", None)
    return _end_user_ref(record, names) if record is not None else None


def mention_refs(mentions: Any, names: Names) -> List[Dict[str, Any]]:
    """A message's mentions as a product sees them (``{type, id}``); one that names no one any more is left out."""
    shown = []
    for mention in mentions or []:
        kind = mention.get("type") if isinstance(mention, Mapping) else None
        ref = (_agent_ref(mention.get("id"), names) if kind == MENTION_AGENT
               else _end_user_ref(mention.get("id"), names) if kind == MENTION_END_USER else None)
        if ref is not None:
            shown.append({"type": ref["type"], "id": ref["id"]})
    return shown


def _shown_part(part: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(part, Mapping):
        return None
    if part.get("type") == TEXT_PART and isinstance(part.get("text"), str):
        return {"type": TEXT_PART, "text": part["text"]}
    if part.get("type") == PICTURE_PART:
        return {"type": PICTURE_PART}
    return {"type": MESSAGE_PART_REMOVED} if part.get("type") == MESSAGE_PART_REMOVED else None


def shown_parts(parts: Any) -> List[Dict[str, Any]]:
    """A message's parts as a product is shown them: its text parts (``{type, text}``, nothing else of them), a
    picture's marker as ``{type: "picture"}`` (PRD-310) and the erase's ``removed`` line. An agent's reasoning,
    narration and receipts stay in core."""
    shown = [_shown_part(part) for part in (parts or [])]
    return [part for part in shown if part is not None]


def shown_source(source: Any) -> Optional[Dict[str, str]]:
    """A message's ``source`` as a product is shown it: its origin alone, never a key's or another internal id."""
    origin = source.get("origin") if isinstance(source, Mapping) else None
    return {"origin": origin} if isinstance(origin, str) and origin else None


def message_ref(row: Any, names: Names) -> Dict[str, Any]:
    """One message of a product room."""
    reply_to = getattr(row, "reply_to_message_id", None)
    return {"id": str(row.id), "role": row.role, "author": author_ref(row, names),
            "mentions": mention_refs(row.mentions, names), "replyTo": str(reply_to) if reply_to is not None else None,
            "parts": shown_parts(row.parts), "source": shown_source(row.source), "createdAt": utc_iso(row.created_at)}


def one_message(db: Any, row: Any) -> Dict[str, Any]:
    """One message, in the shape a page answers each."""
    return message_ref(row, names_for(db, row.chat_id, [row]))


def messages_page(db: Any, room: Any, *, before: Any = None, limit: int) -> Dict[str, Any]:
    """A page of the room's messages, oldest first (``reads.page_rows``); ``CursorRefused`` for a bad cursor."""
    page, has_more = page_rows(db, room, before=before, limit=limit)
    names = names_for(db, room.id, page)
    return {"messages": [message_ref(row, names) for row in page], "hasMore": has_more,
            "nextBefore": str(page[0].id) if has_more and page else None}


def _member(entry: Any, public_ids: Mapping[int, Optional[str]]) -> Dict[str, Any]:
    base = {"name": entry.name, "role": entry.role, "addedAt": utc_iso(entry.added_at)}
    if entry.kind == MENTION_END_USER:
        return {"type": MENTION_END_USER, "id": entry.end_user_id, **base}
    return {"type": MENTION_AGENT, "id": public_ids.get(entry.id), **base, "status": entry.status,
            "canAnswer": entry.can_answer}


def room_ref(db: Any, room: Any, roster: Optional[Roster] = None) -> Dict[str, Any]:
    """A product room with its members (people are never members of one, so none is shown)."""
    shown = roster or room_roster(db, room)
    entries = [entry for entry in shown.entries if entry.kind in (MENTION_AGENT, MENTION_END_USER)]
    agents = [entry for entry in entries if entry.kind == MENTION_AGENT]
    public_ids = agent_public_ids(db, [e.id for e in agents])
    members = [_member(entry, public_ids) for entry in entries]
    return {"id": str(room.id), "title": room.title, "roomKind": room.room_kind, "createdAt": utc_iso(room.created_at),
            "updatedAt": utc_iso(room.updated_at), "members": members, "memberCount": len(members),
            "endUserCount": len(entries) - len(agents), "agentCount": len(agents)}


def member_ref(db: Any, room: Any, row: ChatMember) -> Dict[str, Any]:
    """One membership just added or renamed, as the room shows it."""
    from services.rooms.roster import entries_of

    entry = entries_of(db, [row])[0]
    public_ids = {}
    if entry.kind == MENTION_AGENT:
        public_ids = agent_public_ids(db, [entry.id])
    return _member(entry, public_ids)


__all__ = ["Names", "agent_public_ids", "author_ref", "member_ref", "mention_refs", "message_ref", "messages_page",
           "names_for", "one_message", "room_ref", "shown_parts", "shown_source"]
