"""Who may ask whom in a room, and the limits on a chain of asks (PRD-289 Wave 2, §5.5, US-203).

Read fresh from the database, failing closed, each time an ask is made, delivered or answered late; each
answer is one of the reason codes of ``core.models.agent_asks`` (the room shows it), or None:

* ``refusal_now``: the person the chain acts for is still a shown member who may post in the room and still
  holds ``agents:execute`` in the workspace (the later runs' own checks, ``services.rooms.later_runs``:
  ``person_left``); both agents are active members of the room (``not_in_room``); the agent that is to answer
  can answer (``services.rooms.eligibility.check_agent``: ``agent_unavailable``).
* ``past_the_limits``: the new ask's hops (the turn's depth plus one) within ``AGENT_ASK_MAX_HOPS``
  (``hop_limit``); the agent turns the person's message has caused, plus this one, within
  ``AGENT_ASK_MAX_TURNS`` (``chain_limit``). Counted by ``turns_caused`` under the lock on the person's message
  (``lock_the_chain``), so two calls cannot both pass.

* ``refusals_spent``: whether the chain already holds ``AGENT_ASK_MAX_TURNS`` refused asks (read under the same
  lock). A refused ask writes a line in the room, an audit row and an event, so past that a further refusal writes
  nothing: the asking agent is told, and the room is not filled with refusals.

A turn is caused by every ask that was not refused before its turn could run (an ask refused after its turn was
claimed counts: it may have run), and by every late reply that woke its asker (``followed_up_at``).

**One lock order.** Deleting a room (``services.rooms.manage.delete_room``) locks its ``chats`` row, then cascades
to its messages and asks. Every write of an ask that locks a message or an ask's row first takes a KEY SHARE lock
on the room's ``chats`` row (``lock_the_room_row``), so it and a room's delete take their locks in one order, the
room's first, and never wait on each other in a circle. KEY SHARE holds up only a delete (or a key change) of the
room: messages saved and the room's ``updated_at`` written go on.
"""
from __future__ import annotations

from typing import Any, Optional

from sqlalchemy import text

from config import config
from core.models.agent_asks import (REASON_AGENT_UNAVAILABLE, REASON_CHAIN_LIMIT, REASON_HOP_LIMIT,
                                    REASON_NOT_IN_ROOM, REASON_PERSON_LEFT)
from core.models.rooms import MENTION_AGENT
from services.rooms.eligibility import JoinRefused, check_agent
from services.rooms.later_runs import may_run_agents
from services.rooms.roster import asker_may_post, room_roster

_TURNS_CAUSED = text(
    "SELECT count(*) FILTER (WHERE state <> 'refused' OR delivered_at IS NOT NULL) "
    "+ count(*) FILTER (WHERE followed_up_at IS NOT NULL) FROM agent_asks WHERE root_message_id = :root"
)
_REFUSED_SO_FAR = text("SELECT count(*) FROM agent_asks WHERE root_message_id = :root AND state = 'refused'")
# The person's message row, locked against a second ask of the same chain until this transaction ends. NO KEY
# UPDATE: a reply that names the message (its foreign key's KEY SHARE) is never held up by it.
_LOCK_THE_CHAIN = text("SELECT id FROM messages WHERE id = :root AND chat_id = :room FOR NO KEY UPDATE")
# The room's row, against its delete, until this transaction ends (taken before any message or ask row is locked).
_LOCK_THE_ROOM_ROW = text("SELECT id FROM chats WHERE id = CAST(:room AS uuid) FOR KEY SHARE")


def refusal_now(db: Any, room: Any, *, root_user_id: Optional[int], answering_agent_id: int,
                other_agent_id: int) -> Optional[str]:
    """Why ``answering_agent_id`` may not take a turn of this chain in ``room`` now, as a reason code; None when
    it may. ``other_agent_id`` (the agent at the ask's other end) must still be a member too."""
    roster = room_roster(db, room)
    person = int(root_user_id) if root_user_id else None
    if person is None or not asker_may_post(roster, person) or not may_run_agents(db, room.workspace_id, person):
        return REASON_PERSON_LEFT
    if not (roster.holds(MENTION_AGENT, int(answering_agent_id)) and roster.holds(MENTION_AGENT, int(other_agent_id))):
        return REASON_NOT_IN_ROOM
    try:
        check_agent(db, room.workspace_id, int(answering_agent_id))
    except JoinRefused:
        return REASON_AGENT_UNAVAILABLE
    return None


def lock_the_room_row(db: Any, room_id: Any) -> bool:
    """A KEY SHARE lock on the room's ``chats`` row until the caller's transaction ends, taken before any message or
    ask row is locked (see the module docstring); False when the room is gone."""
    return db.execute(_LOCK_THE_ROOM_ROW, {"room": str(room_id)}).first() is not None


def lock_the_chain(db: Any, room_id: Any, root_message_id: Any) -> bool:
    """Lock the person's message that started the chain, in ``room_id``, until the caller's transaction ends;
    False when it is not there (gone, or not this room's)."""
    return db.execute(_LOCK_THE_CHAIN, {"root": root_message_id, "room": room_id}).first() is not None


def turns_caused(db: Any, root_message_id: Any) -> int:
    """The agent turns the person's message has caused through asks so far."""
    return int(db.execute(_TURNS_CAUSED, {"root": root_message_id}).scalar() or 0)


def chain_is_full(db: Any, root_message_id: Any) -> bool:
    """Whether one more turn would pass ``AGENT_ASK_MAX_TURNS`` (read under ``lock_the_chain``)."""
    return turns_caused(db, root_message_id) + 1 > int(config.AGENT_ASK_MAX_TURNS)


def refusals_spent(db: Any, root_message_id: Any) -> bool:
    """Whether the chain under ``root_message_id`` already holds ``AGENT_ASK_MAX_TURNS`` refused asks (read under
    ``lock_the_chain``): a further refused ask is then written nowhere."""
    refused = int(db.execute(_REFUSED_SO_FAR, {"root": root_message_id}).scalar() or 0)
    return refused >= int(config.AGENT_ASK_MAX_TURNS)


def past_the_limits(db: Any, root_message_id: Any, hops: int) -> Optional[str]:
    """``hop_limit`` or ``chain_limit`` for a new ask ``hops`` deep under ``root_message_id``; None within both."""
    if hops > int(config.AGENT_ASK_MAX_HOPS):
        return REASON_HOP_LIMIT
    if chain_is_full(db, root_message_id):
        return REASON_CHAIN_LIMIT
    return None


__all__ = ["chain_is_full", "lock_the_chain", "lock_the_room_row", "past_the_limits", "refusal_now", "refusals_spent",
           "turns_caused"]
