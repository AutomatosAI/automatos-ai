"""A product's posts in its rooms (PRD-303 §5.4, §5.5, §5.6; US-C2, US-C3, US-C4).

* **An end user's message** (``save_end_user_post``) is saved through the one write path for a room message
  (``services.rooms.messages.save_room_message``) with the end user as its author. Its mentions arrive as a key
  names members (an agent by public id, an end user by end-user id) and are saved as core keeps them
  (``{"type": "agent", "id": <agents.id>}``, ``{"type": "end_user", "id": "<end_users.id>"}``), after the same
  checks as a person's: each a member of the room now (``mentions.room_mentions``), at most
  ``ROOM_MAX_MENTIONS_PER_MESSAGE`` agents, each able to answer (``mentions.agents_to_answer``), and here each a
  lean agent: a product's turn runs only the actions it was granted.
* **The turns it starts** (``end_user_turn_plan``) run as a person's post's do (``services.rooms.turns``), for the end
  user, as the key's service user, with the post's app context in each turn's prompt only.
* **A picture** (PRD-310): every agent the post mentions must answer on a model that reads pictures
  (``agents_read_pictures``, 422 otherwise, nothing saved); each gets the picture in its own turn
  (``end_user_turn_plan``'s ``picture``), and the saved message keeps only its marker.
* **An agent post** (``agent_post_plan``): one turn of one agent member, no asker, reads only, the product's
  instruction its request (``services.rooms.product_turn_input``).

App context (``rendered_app_context``) is checked against ``APP_CONTEXT_MAX_CHARS`` before anything is saved, and
is held in the turns' plan only: never in a message, a page, the room's field or a trace (which keeps its size).
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence

from core.models.core import Agent
from core.models.end_users import consent_record_id, record_held
from core.models.rooms import MENTION_AGENT, MENTION_END_USER
from services.rooms.access import EndUserSeat
from services.rooms.mentions import NOT_A_MEMBER, MentionRefused, agents_to_answer, room_mentions
from services.rooms.messages import save_room_message
from services.rooms.roster import UNNAMED_AGENT, names_of, room_roster
from services.rooms.turns import AgentCall, RoomTurnPlan

NOT_LEAN = "An agent you mentioned is not a lean agent, so it can't answer in a product's room."


class SeatGone(LookupError):
    """The end user's erase began after their call was checked: nothing of theirs is saved (the route's 404)."""


class AppContextRefused(ValueError):
    """App context past ``APP_CONTEXT_MAX_CHARS``; the message says by how much."""


def rendered_app_context(app_context: Any) -> Optional[str]:
    """The post's app context as the prompt carries it (``consumers.chatbot.lean_request._rendered``: a string as
    sent, a JSON value as sorted JSON), or None for none. ``AppContextRefused`` past the limit."""
    from consumers.chatbot.lean_request import LeanRequestRefused, _rendered

    try:
        return _rendered(app_context)
    except LeanRequestRefused as refused:
        raise AppContextRefused(str(refused)) from None


def _agent_ids(db: Any, workspace_id: Any, public_ids: Sequence[str]) -> Dict[str, int]:
    if not public_ids:
        return {}
    rows = db.query(Agent.id, Agent.public_id).filter(
        Agent.public_id.in_([uuid.UUID(p) for p in public_ids]), Agent.workspace_id == workspace_id).all()
    return {str(row.public_id): int(row.id) for row in rows}


def _internal(db: Any, room: Any, ref: Mapping[str, Any], agents: Mapping[str, int]) -> Dict[str, Any]:
    """One mention as core keeps it; ``MentionRefused`` for one that names no member it could be."""
    if ref["type"] == MENTION_AGENT and ref["id"] in agents:
        return {"type": MENTION_AGENT, "id": agents[ref["id"]]}
    if ref["type"] == MENTION_END_USER:
        record = consent_record_id(db, room.workspace_id, ref["id"])
        if record is not None:
            return {"type": MENTION_END_USER, "id": record}
    raise MentionRefused(NOT_A_MEMBER)


def internal_mentions(db: Any, room: Any, refs: Sequence[Mapping[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """A key's mentions (``[{type, id}]`` by public id and end-user id) as saved, each a member of the room now
    (``mentions.room_mentions``); None for none. ``MentionRefused`` otherwise."""
    if not refs:
        return None
    agents = _agent_ids(db, room.workspace_id, [r["id"] for r in refs if r["type"] == MENTION_AGENT])
    return room_mentions(db, room, [_internal(db, room, ref, agents) for ref in refs])


def answering_agents(db: Any, room: Any, mentions: Optional[Sequence[Mapping[str, Any]]]) -> List[int]:
    """The agents that answer, in the order mentioned (``mentions.agents_to_answer``), each a lean agent;
    ``MentionRefused`` otherwise."""
    from consumers.chatbot.lean_turn import is_lean

    agent_ids = agents_to_answer(db, room, mentions)
    for agent_id in agent_ids:
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == room.workspace_id).first()
        if agent is None or not is_lean(agent):
            raise MentionRefused(NOT_LEAN)
    return agent_ids


def agents_read_pictures(db: Any, room: Any, agent_ids: Sequence[int]) -> None:
    """Every agent ``agent_ids`` names answers on a model that reads pictures (PRD-310); ``PictureRefused`` (422)
    otherwise, before anything is saved."""
    from modules.attachments.turn_picture import refuse_unless_it_reads_pictures

    for agent_id in agent_ids:
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == room.workspace_id).first()
        refuse_unless_it_reads_pictures(db, agent)


def agent_member(db: Any, room: Any, public_id: Any) -> Optional[int]:
    """The agent ``public_id`` names, for an agent post: its id when it is an active member of the room; None when
    it is not (no such agent in the workspace, or not a member). ``MentionRefused`` when it is a member that
    cannot answer now, or is not a lean agent (``answering_agents``)."""
    row = db.query(Agent.id).filter(Agent.public_id == public_id, Agent.workspace_id == room.workspace_id).first()
    if row is None or not room_roster(db, room).holds(MENTION_AGENT, int(row.id)):
        return None
    mention = [{"type": MENTION_AGENT, "id": int(row.id)}]
    return answering_agents(db, room, mention)[0]


def save_end_user_post(db: Any, seat: EndUserSeat, parts: Sequence[Mapping[str, Any]],
                       mentions: Optional[Sequence[Mapping[str, Any]]], reply_to: Any) -> Any:
    """The end user's message, saved in their room with them as its author; uncommitted (the route commits it
    with the room's event, as a person's post is). Their consent record is read again first, ``FOR SHARE``
    (``record_held``), so an erase that began since the call was checked refuses it (``SeatGone``), and one that
    begins now waits for this transaction: the erase then finds the message and removes its words."""
    if not record_held(db, seat.record_id):
        raise SeatGone(seat.end_user_id)
    return save_room_message(db, seat.room, parts, author_end_user_record_id=seat.record_id, mentions=mentions,
                             reply_to_message_id=reply_to)


def _calls(db: Any, agent_ids: Sequence[int]) -> tuple:
    agent_names = names_of(db, [], list(agent_ids))[1]
    return tuple(AgentCall(agent_id=int(a), name=agent_names.get(a) or UNNAMED_AGENT) for a in agent_ids)


def end_user_turn_plan(db: Any, seat: EndUserSeat, saved: Any, agent_ids: Sequence[int], *, runs_as_user_id: int,
                       app_context: Optional[str], picture: Any = None) -> RoomTurnPlan:
    """The turns an end user's message starts: for them (no person), as the key's service user; ``picture`` (PRD-310)
    for each turn only."""
    return RoomTurnPlan(workspace_id=str(seat.room.workspace_id), room_id=str(seat.room.id), message_id=str(saved.id),
                        asker_id=None, asker_is_super_admin=False, agents=_calls(db, agent_ids),
                        end_user_record_id=str(seat.record_id), runs_as_user_id=runs_as_user_id,
                        app_context=app_context, picture=picture)


def agent_post_plan(db: Any, room: Any, agent_id: int, *, api_key_id: Any, runs_as_user_id: int, instruction: str,
                    app_context: Optional[str], post_marker: Optional[str] = None) -> RoomTurnPlan:
    """One agent's post the key asks for: no asker, no message answered, the instruction its request;
    ``post_marker`` marks the reply it saves (``turns.product_post_source``)."""
    return RoomTurnPlan(workspace_id=str(room.workspace_id), room_id=str(room.id), message_id=None, asker_id=None,
                        asker_is_super_admin=False, agents=_calls(db, [agent_id]), runs_as_user_id=runs_as_user_id,
                        app_context=app_context, product_post=str(api_key_id), instruction=instruction,
                        post_marker=post_marker)


__all__ = ["AppContextRefused", "NOT_LEAN", "SeatGone", "agent_member", "agents_read_pictures", "agent_post_plan", "answering_agents", "end_user_turn_plan",
           "internal_mentions", "rendered_app_context", "save_end_user_post"]
