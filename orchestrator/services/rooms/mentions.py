"""Who a room message may mention (PRD-289 Wave 1, §5.3, D4, US-104).

A mention is data sent beside the text, never the text: the characters ``@name`` in a message do
nothing by themselves. ``room_mentions`` takes the client's list (``[{type: "user" | "agent", id}]``),
checks its shape (``services.rooms.messages.checked_mentions``), and refuses (``MentionRefused``) a
mention of anyone who is not a shown member of the room now (an active membership; for a person, still
active in the workspace: ``services.rooms.roster``). Each member is kept once, in the order first given.

Nothing here starts an agent. A mention of an agent (US-105) is checked further by ``agents_to_answer``:
how many one message may mention (``ROOM_MAX_MENTIONS_PER_MESSAGE``), and that each can answer now. Who
may mention one (``agents:execute``) is the route's check (``api.rooms_turns``).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from config import config
from core.models.rooms import MENTION_AGENT
from services.rooms.eligibility import JoinRefused, check_agent
from services.rooms.messages import checked_mentions
from services.rooms.roster import Roster, room_roster

NOT_A_MEMBER = "Only a member of this room can be mentioned."
TOO_MANY_AGENTS = "A message can mention at most {limit} agents."
CANNOT_ANSWER = "An agent you mentioned can't answer now: it is not active, or it runs as a session."


class MentionRefused(ValueError):
    """A mention of someone who is not a member of the room."""


def room_mentions(db: Any, room: Any, mentions: Optional[Sequence[Any]], *,
                  roster: Optional[Roster] = None) -> Optional[List[Dict[str, Any]]]:
    """The message's mentions as saved (``[{type, id}]``, each member once, in order), or None for none.
    ``RoomMessageRefused`` for a malformed list; ``MentionRefused`` for a mention of a non-member.
    ``roster`` is the room's, when the caller has read it already."""
    checked = checked_mentions(mentions)
    if not checked:
        return None
    shown = roster if roster is not None else room_roster(db, room)
    kept: List[Dict[str, Any]] = []
    for mention in checked:
        if not shown.holds(mention["type"], mention["id"]):
            raise MentionRefused(NOT_A_MEMBER)
        if mention not in kept:
            kept.append(mention)
    return kept


def mentioned_agents(mentions: Optional[Sequence[Mapping[str, Any]]]) -> List[int]:
    """The agents among checked mentions (``room_mentions``' answer), in the order mentioned."""
    return [int(mention["id"]) for mention in mentions or () if mention.get("type") == MENTION_AGENT]


def agents_to_answer(db: Any, room: Any, mentions: Optional[Sequence[Mapping[str, Any]]]) -> List[int]:
    """The agents that answer a message with these checked mentions, in the order mentioned (PRD-289
    US-105). ``MentionRefused`` for more than ``ROOM_MAX_MENTIONS_PER_MESSAGE`` agents (the extra one is
    refused, never dropped), or an agent that cannot answer now: not an active agent of the room's
    workspace, or a session agent. Membership is ``room_mentions``' check, made first."""
    agents = mentioned_agents(mentions)
    if len(agents) > config.ROOM_MAX_MENTIONS_PER_MESSAGE:
        raise MentionRefused(TOO_MANY_AGENTS.format(limit=config.ROOM_MAX_MENTIONS_PER_MESSAGE))
    for agent_id in agents:
        try:
            check_agent(db, room.workspace_id, agent_id)
        except JoinRefused:
            raise MentionRefused(CANNOT_ANSWER) from None
    return agents


__all__ = ["CANNOT_ANSWER", "MentionRefused", "NOT_A_MEMBER", "TOO_MANY_AGENTS", "agents_to_answer",
           "mentioned_agents", "room_mentions"]
