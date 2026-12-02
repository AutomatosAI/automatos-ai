"""Who a room message may mention (PRD-289 Wave 1, §5.3, D4, US-104).

A mention is data sent beside the text, never the text: the characters ``@name`` in a message do
nothing by themselves. ``room_mentions`` takes the client's list (``[{type: "user" | "agent", id}]``),
checks its shape (``services.rooms.messages.checked_mentions``), and refuses (``MentionRefused``) a
mention of anyone who is not a shown member of the room now (an active membership; for a person, still
active in the workspace: ``services.rooms.roster``). Each member is kept once, in the order first given.

Nothing here starts an agent. The turns lane (US-105) extends this check for a mention of an agent: who
may mention one (``agents:execute``), and how many one message may (``ROOM_MAX_MENTIONS_PER_MESSAGE``).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from services.rooms.messages import checked_mentions
from services.rooms.roster import Roster, room_roster

NOT_A_MEMBER = "Only a member of this room can be mentioned."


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


__all__ = ["MentionRefused", "NOT_A_MEMBER", "room_mentions"]
