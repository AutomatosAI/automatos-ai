"""An ask saved in the room and in the inbox (PRD-289 Wave 2, §5.5, US-201, US-203, US-205).

``record_ask`` is how an agent's ask lands, from its live turn in a room (``platform_ask_agent``). The room, the
asking agent and the person the chain acts for come from the turn's mark, never from a parameter:

* **The chain** (``chain_of``): the message the turn answers (the mark's ``message_id``) is the person's message
  (a mention: depth 0, the chain's root), an ask's message (an asked turn: that ask's hops and root), or an
  ask's reply (a turn the late reply started: that ask's hops and root). A turn that follows an approved card
  answers the line that says what the click ran: its chain is the one of the message the card was raised for
  (``services.rooms.approvals.request_behind_the_click``). The mark's person must be the chain's.
* **The checks** (``services.rooms.ask_checks``), under the lock on the person's message (taken after the KEY
  SHARE lock on the room's row, ``lock_the_room_row``: the order a room's delete takes them in): who may ask
  whom, the hop limit, the chain limit.
* **One transaction**: the ask's message (the asking agent's, answering the message its turn answers, one
  text part, ``source`` ``{"origin": "agent_ask", "ask_id", "to_agent_id"}``), the inbox row (``waiting``, or
  ``refused`` with its reason: a refused ask is still a line in the room, "refused out loud"), its audit row
  (ids only, the asking agent as the actor), the room's event for the message and, for an accepted ask, its
  delivery job and its expiry job (``services.rooms.ask_jobs``).

``AskNotMade`` is a refusal that leaves nothing behind (no chain this turn can ask from). ``AskRefusedUnwritten``
is a refused ask of a chain that already holds ``AGENT_ASK_MAX_TURNS`` refused asks (``ask_checks.refusals_spent``,
read under the same lock): nothing is written for it, no line, no row, no audit row and no event; the asking agent
is told the reason.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Optional

from sqlalchemy import or_

from core.models.agent_asks import ASK_REFUSED, ASK_WAITING, AgentAsk
from core.models.core import Message
from services.board_events import notify_room_event
from services.rooms.ask_checks import lock_the_chain, lock_the_room_row, past_the_limits, refusal_now, refusals_spent
from services.rooms.audit import ACTOR_AGENT, ROOM_AGENT_ASKED, ROOM_ASK_REFUSED, audited_unsaved
from services.rooms.messages import save_room_message
from services.rooms.one_transaction import HeldOpen
from services.rooms.turn_input import ASK_ORIGIN

NO_CHAIN = "This turn answers no message an ask can follow from, so nothing was asked."


class AskNotMade(ValueError):
    """An ask refused before anything was saved."""


class AskRefusedUnwritten(ValueError):
    """A refused ask written nowhere: its chain has had all the refused asks it may (``reason``: its code)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Chain:
    """The chain a turn belongs to: the person's message that started it, that person, and how deep it is."""

    root_message_id: uuid.UUID
    root_user_id: Optional[int]
    depth: int


def _uuid(value: Any) -> Optional[uuid.UUID]:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


def ask_of_turn(db: Any, room_id: Any, message_id: Any) -> Optional[AgentAsk]:
    """The ask whose message, or whose reply, ``message_id`` is, in this room; None for any other message."""
    wanted = _uuid(message_id)
    if wanted is None:
        return None
    return db.query(AgentAsk).filter(
        AgentAsk.chat_id == _uuid(room_id),
        or_(AgentAsk.message_id == wanted, AgentAsk.reply_message_id == wanted),
    ).order_by(AgentAsk.created_at.asc()).first()


def _chain_at(db: Any, room_id: Any, message_id: Any, asker_id: int) -> Optional[Chain]:
    """The chain ``message_id`` starts (``asker_id``'s own message) or is part of (an ask's message or its reply, in
    a chain ``asker_id`` started); None for any other message."""
    ask = ask_of_turn(db, room_id, message_id)
    if ask is not None:
        same_person = ask.root_user_id is not None and int(ask.root_user_id) == asker_id
        return Chain(ask.root_message_id, ask.root_user_id, int(ask.hops)) if same_person else None
    row = db.query(Message.id, Message.author_user_id).filter(
        Message.id == _uuid(message_id), Message.chat_id == _uuid(room_id)).first()
    if row is None or row.author_user_id is None or int(row.author_user_id) != asker_id:
        return None
    return Chain(row.id, asker_id, 0)


def chain_from(db: Any, room_id: Any, message_id: Any, asker_id: int) -> Optional[Chain]:
    """The chain of a turn for ``asker_id`` that answers ``message_id``: that message's, or, when it is the line that
    says what an approved card ran, the chain of the message the card was raised for (its limits still hold)."""
    from services.rooms.approvals import request_behind_the_click

    chain = _chain_at(db, room_id, message_id, asker_id)
    if chain is not None:
        return chain
    request = request_behind_the_click(db, room_id, message_id, asker_id)
    return _chain_at(db, room_id, request, asker_id) if request is not None else None


def chain_of(db: Any, mark: Any) -> Optional[Chain]:
    """The chain of the turn ``mark`` marks; None when it answers no message an ask can follow from."""
    if mark is None or mark.later or mark.message_id is None or not mark.asker_id:  # PRD-303: no person, no chain
        return None
    return chain_from(db, mark.room_id, mark.message_id, int(mark.asker_id))


def ask_details(ask: AgentAsk) -> dict:
    """An ask in an audit row: ids, its state and its reason code; never its text."""
    return {
        "askId": str(ask.id), "fromAgentId": ask.from_agent_id, "toAgentId": ask.to_agent_id,
        "roomId": str(ask.chat_id), "rootUserId": ask.root_user_id, "rootMessageId": str(ask.root_message_id),
        "messageId": str(ask.message_id),
        "replyMessageId": str(ask.reply_message_id) if ask.reply_message_id else None,
        "state": ask.state, "reason": ask.reason,
    }


def _reason(db: Any, room: Any, chain: Chain, from_agent_id: int, to_agent_id: int) -> Optional[str]:
    return (refusal_now(db, room, root_user_id=chain.root_user_id, answering_agent_id=to_agent_id,
                        other_agent_id=from_agent_id)
            or past_the_limits(db, chain.root_message_id, chain.depth + 1))


def _saved_message(db: Any, room: Any, mark: Any, ask_id: uuid.UUID, to_agent_id: int, body: str) -> Message:
    source = {"origin": ASK_ORIGIN, "ask_id": str(ask_id), "to_agent_id": int(to_agent_id)}
    return save_room_message(HeldOpen(db), room, [{"type": "text", "text": body}], author_agent_id=int(mark.agent_id),
                             reply_to_message_id=mark.message_id, source=source)


def _row(ask_id: uuid.UUID, room: Any, mark: Any, chain: Chain, message: Message, to_agent_id: int,
         waits: bool, reason: Optional[str]) -> AgentAsk:
    return AgentAsk(
        id=ask_id, workspace_id=room.workspace_id, chat_id=room.id, from_agent_id=int(mark.agent_id),
        to_agent_id=int(to_agent_id), message_id=message.id, root_message_id=chain.root_message_id,
        root_user_id=chain.root_user_id, hops=chain.depth + 1, waits=bool(waits) and reason is None,
        state=ASK_WAITING if reason is None else ASK_REFUSED, reason=reason,
    )


def record_ask(db: Any, room: Any, mark: Any, *, to_agent_id: int, body: str, waits: bool) -> AgentAsk:
    """Save the ask of the turn ``mark`` marks, accepted or refused with its reason, in one transaction (see the
    module docstring); the saved row. ``AskNotMade`` when nothing was saved; ``AskRefusedUnwritten`` for a refusal
    past the chain's refused asks (nothing saved); ``RoomNotSaved`` when its audit row could not be written (nothing
    saved either)."""
    chain = chain_of(db, mark)
    if chain is None or not lock_the_room_row(db, room.id) or not lock_the_chain(db, room.id, chain.root_message_id):
        db.rollback()  # lets the room's row go
        raise AskNotMade(NO_CHAIN)
    reason = _reason(db, room, chain, int(mark.agent_id), int(to_agent_id))
    if reason is not None and refusals_spent(db, chain.root_message_id):
        db.rollback()  # lets the locks go: nothing is written
        raise AskRefusedUnwritten(reason)
    ask_id = uuid.uuid4()
    message = _saved_message(db, room, mark, ask_id, to_agent_id, body)
    ask = _row(ask_id, room, mark, chain, message, to_agent_id, waits, reason)
    db.add(ask)
    db.flush()
    audited_unsaved(db, room, actor_type=ACTOR_AGENT, action=ROOM_AGENT_ASKED if reason is None else ROOM_ASK_REFUSED,
                    details={**ask_details(ask), "actorAgentId": ask.from_agent_id})
    notify_room_event(db, workspace_id=room.workspace_id, chat_id=room.id, message_id=message.id)
    if reason is None:
        from services.rooms.ask_jobs import queue_delivery

        queue_delivery(db, ask)
    db.commit()
    return ask


__all__ = ["ASK_ORIGIN", "AskNotMade", "AskRefusedUnwritten", "Chain", "NO_CHAIN", "ask_details", "ask_of_turn",
           "chain_from", "chain_of", "record_ask"]
