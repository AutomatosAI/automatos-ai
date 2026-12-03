"""Agents ask agents, in a room (PRD-289 Wave 2, §5.5, US-201).

An agent answering in a room may ask another agent of the same room. The ask is a message in the room,
written by the asking agent (D14: everyone sees it), and a row here, the inbox, which holds its state:

* who asked whom (``from_agent_id``, ``to_agent_id``), in which room (``chat_id``), by which message
  (``message_id``, unique: one ask per message) and, once answered, the reply (``reply_message_id``);
* the chain it belongs to: the person's message that started it (``root_message_id``), the person every
  turn of the chain acts for (``root_user_id``), and how many asks deep it is (``hops``);
* whether the asker waits for the reply inside its own turn (``waits``);
* its state (``waiting``, ``answered``, ``refused``, ``timed_out``) and, when it was refused or timed out,
  a short code (``reason``, one of ``ASK_REASONS``; never free text from an agent);
* when its turn was claimed (``delivered_at``: the delivery runs the asked agent once), answered
  (``answered_at``), and when the asker's follow-up turn was claimed (``followed_up_at``: a late reply
  starts that turn once).

The Alembic revision ``prd289_w2_agent_asks_20261203`` declares the same names.
"""
from __future__ import annotations

from uuid import uuid4

from sqlalchemy import Boolean, CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID

from core.database.base import Base

ASK_WAITING = "waiting"
ASK_ANSWERED = "answered"
ASK_REFUSED = "refused"
ASK_TIMED_OUT = "timed_out"
ASK_STATES = (ASK_WAITING, ASK_ANSWERED, ASK_REFUSED, ASK_TIMED_OUT)
ASK_STATE_CHECK_NAME = "ck_agent_asks_state"
ASK_STATE_CHECK = "state IN ('waiting', 'answered', 'refused', 'timed_out')"
ASK_STATE_MAX = 16
ASK_REASON_MAX = 32

# Why an ask was refused or timed out: the ONE list of codes (Studio maps each to a sentence; an unknown code
# shows no reason). Never free text from an agent.
REASON_HOP_LIMIT = "hop_limit"  # the ask would pass the hop limit
REASON_CHAIN_LIMIT = "chain_limit"  # the person's message has caused the agent turns allowed (also: no follow-up)
REASON_NOT_IN_ROOM = "not_in_room"  # the asked or the asking agent is not an active member of the room
REASON_AGENT_UNAVAILABLE = "agent_unavailable"  # the asked agent cannot answer now
REASON_PERSON_LEFT = "person_left"  # the person the chain acts for may no longer post or run agents here
REASON_COULD_NOT_ANSWER = "could_not_answer"  # the asked agent's turn ended in a failure note
REASON_NO_REPLY = "no_reply"  # no answer in time: the wait ran out, the asker's turn stopped, or it expired
ASK_REASONS = (REASON_HOP_LIMIT, REASON_CHAIN_LIMIT, REASON_NOT_IN_ROOM, REASON_AGENT_UNAVAILABLE,
               REASON_PERSON_LEFT, REASON_COULD_NOT_ANSWER, REASON_NO_REPLY)

ROOM_ASKS_INDEX = "ix_agent_asks_room"
RECEIVED_INDEX = "ix_agent_asks_to_agent"
SENT_INDEX = "ix_agent_asks_from_agent"
CHAIN_INDEX = "ix_agent_asks_root"
REPLY_INDEX = "ix_agent_asks_reply"
PERSON_INDEX = "ix_agent_asks_root_user"
MESSAGE_INDEX = "uq_agent_asks_message"


class AgentAsk(Base):
    """One ask from one agent to another, in a room."""

    __tablename__ = "agent_asks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    from_agent_id = Column(Integer, ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    to_agent_id = Column(Integer, ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id", ondelete="CASCADE"), nullable=False)
    reply_message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id", ondelete="SET NULL"), nullable=True)
    root_message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id", ondelete="CASCADE"), nullable=False)
    root_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    hops = Column(Integer, nullable=False)
    waits = Column(Boolean, nullable=False)
    state = Column(String(ASK_STATE_MAX), nullable=False)
    reason = Column(String(ASK_REASON_MAX), nullable=True)
    delivered_at = Column(DateTime(timezone=True), nullable=True)
    answered_at = Column(DateTime(timezone=True), nullable=True)
    followed_up_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.clock_timestamp())

    __table_args__ = (
        CheckConstraint(ASK_STATE_CHECK, name=ASK_STATE_CHECK_NAME),
        Index(ROOM_ASKS_INDEX, "chat_id", "created_at", "id"),  # a room's asks, in time order
        Index(RECEIVED_INDEX, "to_agent_id", "created_at", "id"),  # an agent's received asks
        Index(SENT_INDEX, "from_agent_id", "created_at", "id"),  # an agent's sent asks
        Index(CHAIN_INDEX, "root_message_id"),  # the asks under one person's message
        Index(REPLY_INDEX, "reply_message_id"),  # the ask a reply answers (a message deleted sets it NULL)
        Index(PERSON_INDEX, "root_user_id"),  # one person's asks (a person deleted sets it NULL)
        Index(MESSAGE_INDEX, "message_id", unique=True),  # the ask of a message
        {"extend_existing": True},
    )


__all__ = [
    "ASK_ANSWERED",
    "ASK_REASONS",
    "ASK_REFUSED",
    "ASK_STATES",
    "ASK_STATE_CHECK",
    "ASK_STATE_CHECK_NAME",
    "ASK_TIMED_OUT",
    "ASK_WAITING",
    "AgentAsk",
    "CHAIN_INDEX",
    "MESSAGE_INDEX",
    "PERSON_INDEX",
    "REASON_AGENT_UNAVAILABLE",
    "REASON_CHAIN_LIMIT",
    "REASON_COULD_NOT_ANSWER",
    "REASON_HOP_LIMIT",
    "REASON_NOT_IN_ROOM",
    "REASON_NO_REPLY",
    "REASON_PERSON_LEFT",
    "RECEIVED_INDEX",
    "REPLY_INDEX",
    "ROOM_ASKS_INDEX",
    "SENT_INDEX",
]
