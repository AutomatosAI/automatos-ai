"""An agent answers a mention (PRD-289 Wave 1, §5.3, §5.4, US-105).

A person's message that mentions agents (as data, checked by the route) is answered by one turn for each
agent, in the order mentioned, inside ONE producer (``produce``). Each agent's turn holds the session queue
for ``{workspace}:{room}`` (the queue ``api/chat.py`` keeps a chat's turns in order with) for that turn
alone (``holding_the_room``). So one turn runs in a room at a time, a second post waits for one turn at
most, and the agents of two posts may take turns; each post's own agents answer in the order mentioned.
While a turn holds the lock the room is marked answering (``services.rooms.in_flight``). When the wait for
the lock times out, the stream gets the ``ROOM_BUSY`` error frame and each agent of the post that got no
turn leaves its note saying so.

Each agent's turn:

* starts with a ``room-turn`` data frame, ``{agentId, agentName, replyTo}``, then the frames chat sends
  (``StreamingChatService.stream_response_with_agent``, with ``chat_id`` the room's id and ``user_id`` the
  asker), its reply's id announced on its ``chat-id`` frame (``consumers.chatbot.reply_id``);
* runs under the room's mark (``core.security.room_turn``): reads follow the room, actions follow the asker;
  it may keep a few entries in the room's field, each naming the person's message (``services.rooms.field_turn``);
* is given the room's own input (``services.rooms.turn_input``), never the personal chat's history; a shorter
  window of it when the room's field holds entries (``services.rooms.field.field_has_entries``);
* saves its reply, and a failure's note, as the agent, answering the person's message, in the INSERT
  (``RoomReplies`` over ``services.rooms.messages.agents_chat_service``), and emits the room's event for
  each (``notify_room_event``): every reply emits, the one its asker is watching included;
* does not run when, by the time its turn comes, the agent is no longer an active member of the room or no
  longer able to answer, or the asker can no longer post in it: the room gets the agent's note instead.

A turn that fails leaves its note (the streaming service's own, or ``UNFINISHED`` for a failure outside it)
and the next agent still gets its turn. Stop (``POST /api/rooms/{id}/cancel``, for one post) cancels that
post's producer: the turn running and those after it in the post do not run, and each of them leaves the
``STOPPED`` note (``after_the_turns``). The producer is handed plain values only (``RoomTurnPlan``), never the request's
session; it opens its own.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Optional, Set, Tuple

from consumers.chatbot.streaming import get_streaming_handler
from consumers.chatbot.turn_errors import STOPPED, UNFINISHED, TurnError
from consumers.chatbot.turn_notes import save_turn_note
from core.database.database import SessionLocal
from core.models.core import Chat, Message
from core.models.rooms import MENTION_AGENT
from core.security.room_turn import RoomTurn, room_turn
from core.session_queue import get_session_queue
from services.chat_turns import error_frame, get_turn_registry
from services.rooms.eligibility import JoinRefused, check_agent
from services.rooms.field import field_has_entries
from services.rooms.field_turn import field_turn
from services.rooms.in_flight import clear_answering, mark_answering
from services.rooms.messages import agents_chat_service
from services.rooms.one_transaction import HeldOpen
from services.rooms.roster import Roster, asker_may_post, room_roster
from services.rooms.turn_input import MENTIONED, Asked, new_mark, room_turn_messages

logger = logging.getLogger(__name__)

ROOM_TURN_FRAME = "room-turn"
CODE_AGENT_NOT_IN_ROOM = "room_agent_unavailable"
CODE_ASKER_NOT_IN_ROOM = "room_asker_left"
AGENT_GONE = "{agent} is no longer in this room or can't answer now, so it did not reply."
ASKER_GONE = "{agent} did not reply: the person who asked can no longer post in this room."
CODE_ROOM_BUSY = "room_busy"
ROOM_BUSY = "The room is busy. Try again in a moment."
BUSY_NOTE = "{agent} did not reply: the room was busy. Try again in a moment."


@dataclass(frozen=True)
class AgentCall:
    """One agent a message mentioned, by id and name."""

    agent_id: int
    name: str


@dataclass(frozen=True)
class RoomTurnPlan:
    """What the detached turns need: plain values, never the request's session. ``message_id`` is the message
    the turns answer. For a turn another agent's ask started (PRD-289 Wave 2), ``ask_id`` is that ask and
    ``ask_role`` says how the turn is told of it (``turn_input.ASKED``, or ``turn_input.ANSWERED`` for the
    asker's turn a late reply started); both None for a mention. ``ask_waits``: the ask's asker waits for the
    reply inside its own turn, so the reply is saved only while the ask still waits (``RoomReplies``)."""

    workspace_id: str
    room_id: str
    message_id: str
    asker_id: int
    asker_is_super_admin: bool
    agents: Tuple[AgentCall, ...]
    ask_id: Optional[str] = None
    ask_role: Optional[str] = None
    ask_waits: bool = False
    followup_depth: int = 0


class Progress:
    """Which of a post's agents have a reply or a note saved for it (written as each is saved). It is the
    one piece of state the producer and its ``on_complete`` share."""

    def __init__(self) -> None:
        self._answered: Set[int] = set()

    def answered(self, agent_id: int) -> None:
        self._answered.add(int(agent_id))

    def unanswered(self, plan: RoomTurnPlan) -> Tuple[AgentCall, ...]:
        return tuple(call for call in plan.agents if call.agent_id not in self._answered)


class RoomReplies:
    """The turn's chat service: every message the turn saves (its reply, or its note) is the agent's,
    answers the person's message, and emits the room's event once it is saved.

    For an ask whose asker waits (``plan.ask_waits``) the message is saved only while the ask still waits, in one
    transaction with the ask settled (``_save_while_waited_for``): once the asker has stopped waiting (its wait ran
    out, or its turn was stopped), the turn's reply, or its note, is not saved and nothing is posted for it."""

    def __init__(self, db: Any, room: Any, plan: RoomTurnPlan, call: AgentCall, progress: Progress) -> None:
        self.db = db
        self._room, self._plan, self._call, self._progress = room, plan, call, progress
        self._chats = agents_chat_service(db, room, author_agent_id=call.agent_id,
                                          reply_to_message_id=plan.message_id)
        self._held = (agents_chat_service(HeldOpen(db), room, author_agent_id=call.agent_id,
                                          reply_to_message_id=plan.message_id)
                      if plan.ask_waits and plan.ask_id is not None else None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chats, name)

    def save_message(self, *args: Any, **kwargs: Any) -> Any:
        from services.board_events import notify_room_event

        chat_id = kwargs.get("chat_id", args[0] if args else None)
        if str(chat_id) != str(self._room.id):
            raise ValueError("a room turn saves into its own room only")
        if self._held is not None:
            return self._save_while_waited_for(*args, **kwargs)
        saved = self._chats.save_message(*args, **kwargs)
        self._progress.answered(self._call.agent_id)
        if getattr(saved, "mentions", None):
            from services.notification_events.room_mention import notify_bell_mentions

            notify_bell_mentions(self.db, self._room, saved, commit=False)
        if self._plan.ask_id is not None:
            _settle_the_ask(self.db, self._plan.ask_id, saved)
        notify_room_event(self.db, workspace_id=self._room.workspace_id, chat_id=self._room.id, message_id=saved.id)
        self.db.commit()
        return saved

    def _save_while_waited_for(self, *args: Any, **kwargs: Any) -> Any:
        """The message saved and the ask settled in one transaction, under the ask's row lock, only while the ask
        still waits; None (nothing saved, nothing posted, no note owed) once it no longer does."""
        from services.board_events import notify_room_event
        from services.rooms.ask_states import settle_from_the_turn, still_waited_for

        try:
            if not still_waited_for(self.db, self._room.id, self._plan.ask_id):
                self.db.rollback()
                self._progress.answered(self._call.agent_id)
                logger.info("[rooms] ask %s no longer waits: agent %s's turn posts nothing", self._plan.ask_id,
                            self._call.agent_id)
                return None
            saved = self._held.save_message(*args, **kwargs)
            if getattr(saved, "mentions", None):
                from services.notification_events.room_mention import notify_bell_mentions

                notify_bell_mentions(self.db, self._room, saved, commit=False)
            settle_from_the_turn(self.db, self._plan.ask_id, saved)
            notify_room_event(self.db, workspace_id=self._room.workspace_id, chat_id=self._room.id,
                              message_id=saved.id)
            self.db.commit()
            self._progress.answered(self._call.agent_id)
            return saved
        except Exception:  # noqa: BLE001 — logged and rolled back; the turn's own failure path takes it from here
            logger.exception("[rooms] ask %s: the reply of agent %s could not be saved", self._plan.ask_id,
                             self._call.agent_id)
            self.db.rollback()
            raise


def _settle_the_ask(db: Any, ask_id: str, saved: Any) -> None:
    """The ask an asked turn answers, settled by the message the turn saved (its reply, or its failure note):
    ``services.rooms.ask_states.settle_from_the_turn``. The message is saved whatever happens here: a failure is
    logged and its writes rolled back, and the ask's expiry ends it later."""
    from services.rooms.ask_states import settle_from_the_turn

    try:
        settle_from_the_turn(db, ask_id, saved)
    except Exception:  # noqa: BLE001 — logged; the reply stands, and the ask times out by its expiry
        logger.exception("[rooms] ask %s could not be settled by message %s", ask_id, getattr(saved, "id", None))
        db.rollback()


def streaming_service(db: Any, workspace_id: str) -> Any:
    """A streaming chat service for one agent's turn (one service per turn: it keeps the turn's state)."""
    from consumers.chatbot.service import StreamingChatService

    return StreamingChatService(db, workspace_id=workspace_id)


def save_note(db: Any, room: Any, plan: RoomTurnPlan, call: AgentCall, progress: Progress, err: TurnError) -> bool:
    """The agent's note in the room for a turn that gave no reply, with the room's event. False (logged
    with its trace) when it could not be saved (``turn_notes.save_turn_note``)."""
    try:
        replies = RoomReplies(db, room, plan, call, progress)
    except Exception:  # noqa: BLE001 — the room or the message is gone: logged, and the caller is told
        logger.exception("[rooms] no note for agent %s in room %s", call.agent_id, plan.room_id)
        return False
    return save_turn_note(replies, str(room.id), str(room.workspace_id), err)


def why_not(db: Any, room: Any, plan: RoomTurnPlan, call: AgentCall, roster: Roster) -> Optional[TurnError]:
    """Why the agent does not answer now, read when its turn comes (``roster`` is the room's now); None
    when it does. The asker must still be a member who may post (a shown member: active in the workspace
    too); the agent a shown member, and able to answer (``services.rooms.eligibility.check_agent``)."""
    if not asker_may_post(roster, plan.asker_id):
        return TurnError(CODE_ASKER_NOT_IN_ROOM, ASKER_GONE.format(agent=call.name))
    if not roster.holds(MENTION_AGENT, call.agent_id):
        return TurnError(CODE_AGENT_NOT_IN_ROOM, AGENT_GONE.format(agent=call.name))
    try:
        check_agent(db, room.workspace_id, call.agent_id)
    except JoinRefused:
        return TurnError(CODE_AGENT_NOT_IN_ROOM, AGENT_GONE.format(agent=call.name))
    return None


def asker_is_super_admin_now(db: Any, plan: RoomTurnPlan) -> bool:
    """The asker's super-admin flag, read again when each agent's turn starts (as their membership is): where the
    role is stored (``core.auth.system_role``, the OIDC edition), the stored role must still be the super
    admin's; elsewhere the flag the post was made with (the sign-in's own claim) stands. Never raised from
    false."""
    if not plan.asker_is_super_admin:
        return False
    from core.auth.system_role import stored_system_role, stores_system_role
    from core.security.driving_user import SUPER_ADMIN

    return not stores_system_role() or stored_system_role(db, plan.asker_id) == SUPER_ADMIN


def _room_and_message(db: Any, plan: RoomTurnPlan) -> Tuple[Any, Any]:
    room = db.get(Chat, uuid.UUID(plan.room_id))
    return room, db.get(Message, uuid.UUID(plan.message_id))


async def _answer(db: Any, room: Any, asked: Any, plan: RoomTurnPlan, call: AgentCall, progress: Progress,
                  roster: Roster) -> AsyncIterator[str]:
    """The agent's turn, under the room's mark, its saves the agent's."""
    with_field = await field_has_entries(db, room.id)  # W3 US-303: a shorter window when the field has entries
    turn_mark = new_mark()  # the input's blocks and the entries read back from the field share it
    messages = room_turn_messages(db, room, call.agent_id, Asked(asked, plan.asker_id, plan.ask_role or MENTIONED),
                                  roster, mark=turn_mark, with_field=with_field)
    service = streaming_service(db, plan.workspace_id)
    service.chat_service = RoomReplies(db, room, plan, call, progress)
    mark = RoomTurn(room_id=plan.room_id, workspace_id=plan.workspace_id, asker_id=plan.asker_id,
                    agent_id=call.agent_id, message_id=plan.message_id, followup_depth=plan.followup_depth)
    with room_turn(mark), field_turn(plan.message_id, turn_mark):  # W3: what the turn may keep in the room's field
        async for chunk in service.stream_response_with_agent(
            chat_id=str(room.id), messages=messages, agent_id=call.agent_id, user_id=plan.asker_id,
            is_super_admin=asker_is_super_admin_now(db, plan),
        ):
            yield chunk


async def _turn_or_note(db: Any, plan: RoomTurnPlan, call: AgentCall, progress: Progress) -> AsyncIterator[str]:
    """The agent's turn; or, when it may not answer now, its note and the note's error frame."""
    room, asked = _room_and_message(db, plan)
    roster = room_roster(db, room)
    why = why_not(db, room, plan, call, roster)
    if why is not None:
        save_note(db, room, plan, call, progress, why)
        yield error_frame(str(why.message), why.code)
        return
    async for chunk in _answer(db, room, asked, plan, call, progress, roster):
        yield chunk


async def one_agent(db: Any, plan: RoomTurnPlan, call: AgentCall, progress: Progress) -> AsyncIterator[str]:
    """One agent's frames: the ``room-turn`` frame, then its turn's, or its note's error frame. A failure
    is this agent's alone: it leaves the ``UNFINISHED`` note (unless its turn saved one) and returns."""
    yield get_streaming_handler().format_aisdk_data(
        ROOM_TURN_FRAME, {"agentId": call.agent_id, "agentName": call.name, "replyTo": plan.message_id})
    try:
        async for chunk in _turn_or_note(db, plan, call, progress):
            yield chunk
    except Exception:  # noqa: BLE001 — one agent's failure is its note; the next agent still answers
        logger.exception("[rooms] agent %s's turn failed in room %s", call.agent_id, plan.room_id)
        db.rollback()
        yield error_frame(str(UNFINISHED.message), UNFINISHED.code)
        if call in progress.unanswered(plan):
            save_note(db, db.get(Chat, uuid.UUID(plan.room_id)), plan, call, progress, UNFINISHED)


class RoomBusy(Exception):
    """The wait for the room's lock timed out before an agent's turn."""


@asynccontextmanager
async def holding_the_room(plan: RoomTurnPlan) -> AsyncIterator[None]:
    """The room's lock (the session queue, keyed by the room) for one agent's turn, the room marked answering
    while it is held. ``RoomBusy`` when the wait for it times out."""
    async with AsyncExitStack() as held:
        try:
            await held.enter_async_context(get_session_queue().acquire(f"{plan.workspace_id}:{plan.room_id}"))
        except asyncio.TimeoutError:
            raise RoomBusy() from None
        mark_answering(plan.room_id)
        try:
            await get_turn_registry().mark_inflight(plan.room_id)
            yield
        finally:
            clear_answering(plan.room_id)
            await get_turn_registry().clear_inflight(plan.room_id)


def _busy_notes(db: Any, plan: RoomTurnPlan, progress: Progress) -> None:
    """Each agent of the post that got no turn leaves its note: the room was busy."""
    room = db.get(Chat, uuid.UUID(plan.room_id))
    for call in progress.unanswered(plan):
        save_note(db, room, plan, call, progress, TurnError(CODE_ROOM_BUSY, BUSY_NOTE.format(agent=call.name)))


async def _held_turn(db: Any, plan: RoomTurnPlan, call: AgentCall, progress: Progress) -> AsyncIterator[str]:
    """One agent's frames, the room's lock held for its turn alone."""
    async with holding_the_room(plan):
        async for chunk in one_agent(db, plan, call, progress):
            yield chunk


async def produce(plan: RoomTurnPlan, progress: Progress) -> AsyncIterator[str]:
    """Every mentioned agent's turn, in order, each holding the room's lock for its turn alone. When the wait
    for the lock times out: the ``ROOM_BUSY`` error frame, and the notes of the agents that got no turn."""
    db = SessionLocal()
    try:
        for call in plan.agents:
            try:
                async for chunk in _held_turn(db, plan, call, progress):
                    yield chunk
            except RoomBusy:
                yield error_frame(ROOM_BUSY, CODE_ROOM_BUSY)
                _busy_notes(db, plan, progress)
                return
    finally:
        db.close()


def _note_the_rest(plan: RoomTurnPlan, progress: Progress, cancelled: bool) -> None:
    db = SessionLocal()
    try:
        room = db.get(Chat, uuid.UUID(plan.room_id))
        for call in progress.unanswered(plan):
            save_note(db, room, plan, call, progress, STOPPED if cancelled else UNFINISHED)
    except Exception:  # noqa: BLE001 — after the turn: logged with its trace, never raised into its end
        logger.exception("[rooms] the unanswered turns' notes could not be saved in room %s", plan.room_id)
    finally:
        db.close()


def after_the_turns(plan: RoomTurnPlan, progress: Progress) -> Callable[..., Any]:
    """The producer's ``on_complete``: each agent of the post with neither a reply nor a note (Stop, or a
    failure outside its turn) leaves its note, ``STOPPED`` or ``UNFINISHED``."""
    async def _on_complete(*, completed: bool, cancelled: bool, client_gone: bool) -> None:
        if progress.unanswered(plan):
            await asyncio.to_thread(_note_the_rest, plan, progress, cancelled)
    return _on_complete


__all__ = ["AgentCall", "BUSY_NOTE", "CODE_ROOM_BUSY", "Progress", "ROOM_BUSY", "ROOM_TURN_FRAME", "RoomBusy",
           "RoomReplies", "RoomTurnPlan", "after_the_turns", "asker_is_super_admin_now", "holding_the_room",
           "one_agent", "produce", "save_note", "streaming_service", "why_not"]
