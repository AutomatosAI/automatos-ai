"""An agent answers a mention (PRD-289 Wave 1, §5.3, §5.4, US-105).

A person's message that mentions agents (as data, checked by the route) is answered by one turn for each
agent, in the order mentioned, inside ONE producer (``produce``). Each agent's turn holds the session queue
for ``{workspace}:{room}`` (the queue ``api/chat.py`` keeps a chat's turns in order with), and the room's lock
across workers (``services.rooms.room_lock``), for that turn alone (``holding_the_room``). So one turn runs in
a room at a time, a second post waits for one turn at most, and the agents of two posts may take turns; each
post's own agents answer in the order mentioned.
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

**In a product's room** (PRD-303) the asker may be a product's end user (``end_user_record_id``): the turn runs as
the key's service user (``runs_as_user_id``, which owns the room's row and whose tokens count against the key), for
no person (``core.security.room_turn.turn_person``), as a product's turn (``LeanRequest.server_key``), running reads
only (D4, ``modules.tools.discovery.room_reads``), with the post's app context in its prompt only (``app_context``;
never saved, the field kept closed); its reply is not saved once the end user's erase has begun
(``RoomReplies``), and a product's stream shows only some of its frames (``produce``'s ``shown``,
``services.rooms.product_stream``). A product's agent post
(``product_post``) has no asker at all: it runs as a later run does, reads only, and its one reply carries a
``source`` naming the key (``PRODUCT_POST_ORIGIN``).

A turn that fails leaves its note (the streaming service's own, or ``UNFINISHED`` for a failure outside it)
and the next agent still gets its turn. Stop (``POST /api/rooms/{id}/cancel``, for one post) cancels that
post's producer: the turn running and those after it in the post do not run, and each of them leaves the
``STOPPED`` note (``after_the_turns``). The producer is handed plain values only (``RoomTurnPlan``), never the request's
session; it opens its own.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, Optional, Set, Tuple

from consumers.chatbot.model_history import is_failed_turn_note
from consumers.chatbot.streaming import get_streaming_handler
from consumers.chatbot.turn_errors import STOPPED, UNFINISHED, TurnError
from consumers.chatbot.turn_notes import save_turn_note
from consumers.chatbot.turn_work import ends_its_tasks
from core.database.database import SessionLocal
from core.models.core import Agent, Chat, Message
from core.models.end_users import consent_record_id, record_held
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
from services.rooms.room_lock import across_workers
from services.rooms.roster import Roster, asker_may_post, end_user_may_post, room_roster
from services.rooms.turn_input import MENTIONED, Asked, new_mark, room_turn_messages

logger = logging.getLogger(__name__)

ROOM_TURN_FRAME = "room-turn"
CODE_AGENT_NOT_IN_ROOM = "room_agent_unavailable"
CODE_ASKER_NOT_IN_ROOM = "room_asker_left"
AGENT_GONE = "{agent} is no longer in this room or can't answer now, so it did not reply."
ASKER_GONE = "{agent} did not reply: the person who asked can no longer post in this room."
CODE_ROOM_BUSY = "room_busy"
ROOM_BUSY = "The room is busy. Try again in a moment."
ROOM_WAIT_S = 120.0  # the longest wait for the room, another worker's turns included (the session queue's own wait)
BUSY_NOTE = "{agent} did not reply: the room was busy. Try again in a moment."
PRODUCT_POST_ORIGIN = "product_post"  # PRD-303 §5.6: a reply a product's key asked an agent to post
POST_MARKER_KEY = "post_key"  # in that reply's ``source``: its request's marker (``api.product_rooms_posts``)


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
    message_id: Optional[str]
    asker_id: Optional[int]
    asker_is_super_admin: bool
    agents: Tuple[AgentCall, ...]
    ask_id: Optional[str] = None
    ask_role: Optional[str] = None
    ask_waits: bool = False
    followup_depth: int = 0
    # PRD-303: a product's room. ``end_user_record_id``: the end user who asked (``asker_id`` None);
    # ``runs_as_user_id``: the key's service user the turn runs as; ``app_context``: for each turn's prompt only;
    # ``product_post``: the key's id, for an agent post no one asked in the room (no asker, no message answered),
    # and ``instruction`` the product's words for it (held here only, never saved); ``post_marker``: what marks its
    # reply's ``source`` as that key's and Idempotency-Key's (``api.product_rooms_posts``), never shown to a product.
    end_user_record_id: Optional[str] = None
    runs_as_user_id: Optional[int] = None
    app_context: Optional[str] = field(default=None, repr=False)  # never in a log line either
    product_post: Optional[str] = None
    instruction: Optional[str] = field(default=None, repr=False)
    post_marker: Optional[str] = None
    # PRD-310: the picture an end user's post carried (``modules.attachments.turn_picture.TurnPicture``), for each
    # mentioned agent's turn only; never saved, never in a log line.
    picture: Optional[Any] = field(default=None, repr=False)


class Progress:
    """Which of a post's agents have a reply or a note saved for it (written as each is saved). It is the
    one piece of state the producer and its ``on_complete`` share."""

    def __init__(self) -> None:
        self._answered: Set[int] = set()
        self.saved: Dict[int, str] = {}  # each agent's saved reply or note, by agent id (PRD-303: a product post)

    def answered(self, agent_id: int, message_id: Any = None) -> None:
        self._answered.add(int(agent_id))
        if message_id is not None:
            self.saved = {**self.saved, int(agent_id): str(message_id)}

    def unanswered(self, plan: RoomTurnPlan) -> Tuple[AgentCall, ...]:
        return tuple(call for call in plan.agents if call.agent_id not in self._answered)


class RoomReplies:
    """The turn's chat service: every message the turn saves (its reply, or its note) is the agent's,
    answers the person's message, and emits the room's event once it is saved.

    For an ask whose asker waits (``plan.ask_waits``) the message is saved only while the ask still waits, in one
    transaction with the ask settled (``_save_while_waited_for``): once the asker has stopped waiting (its wait ran
    out, or its turn was stopped), the turn's reply, or its note, is not saved and nothing is posted for it. For a
    turn an end user asked (PRD-303), nothing is saved once their erase has begun (``_askers_erase_began``)."""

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
        if self._plan.product_post is not None:
            if is_failed_turn_note(kwargs.get("source")):  # §5.6: a product post that failed posts nothing
                self._progress.answered(self._call.agent_id)
                return None
            kwargs = {**kwargs, "source": product_post_source(kwargs.get("source"), self._plan.product_post,
                                                              self._plan.post_marker)}
        if self._askers_erase_began():
            return None
        if self._held is not None:
            return self._save_while_waited_for(*args, **kwargs)
        saved = self._chats.save_message(*args, **kwargs)
        self._progress.answered(self._call.agent_id, saved.id)
        if getattr(saved, "mentions", None):
            from services.notification_events.room_mention import notify_bell_mentions

            notify_bell_mentions(self.db, self._room, saved, commit=False)
        if self._plan.ask_id is not None:
            _settle_the_ask(self.db, self._plan.ask_id, saved)
        notify_room_event(self.db, workspace_id=self._room.workspace_id, chat_id=self._room.id, message_id=saved.id)
        self.db.commit()
        return saved

    def _askers_erase_began(self) -> bool:
        """PRD-303: for a turn an end user asked, their consent record is read ``FOR SHARE`` in the transaction
        that saves the reply (``record_held``). Once their erase has begun the reply, or its note, is not saved:
        the erase removes the words it answers. An erase that begins meanwhile waits for this transaction."""
        record = self._plan.end_user_record_id
        if record is None or record_held(self.db, uuid.UUID(str(record))):
            return False
        self.db.rollback()
        self._progress.answered(self._call.agent_id)
        logger.info("[rooms] the asker's erase began: agent %s's turn posts nothing", self._call.agent_id)
        return True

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


def product_post_source(given: Any, api_key_id: str, marker: Optional[str] = None) -> dict:
    """A product post's ``source``: that a product's key asked for it and which (PRD-303 §5.6), and the request's
    ``marker`` (``POST_MARKER_KEY``) when it has one. A failed turn's note keeps its own origin, so it still reads
    as one."""
    kept = dict(given) if isinstance(given, dict) else {}
    marked = {POST_MARKER_KEY: marker} if marker else {}
    return {**kept, "origin": kept.get("origin") or PRODUCT_POST_ORIGIN, "api_key_id": str(api_key_id), **marked}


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
    too; an end user, with their consent still on record); the agent a shown member, and able to answer
    (``services.rooms.eligibility.check_agent``); for a turn a product asked for, still a lean agent (PRD-303:
    checked when the post was made, and the agent may have been changed since). A product's agent post has no
    asker to check."""
    if not _asker_still_posts(db, room, plan, roster):
        return TurnError(CODE_ASKER_NOT_IN_ROOM, ASKER_GONE.format(agent=call.name))
    if not roster.holds(MENTION_AGENT, call.agent_id) or not _still_lean_for(db, room, plan, call):
        return TurnError(CODE_AGENT_NOT_IN_ROOM, AGENT_GONE.format(agent=call.name))
    try:
        check_agent(db, room.workspace_id, call.agent_id)
    except JoinRefused:
        return TurnError(CODE_AGENT_NOT_IN_ROOM, AGENT_GONE.format(agent=call.name))
    return None


def _still_lean_for(db: Any, room: Any, plan: RoomTurnPlan, call: AgentCall) -> bool:
    """True for a person's turn; for a product's, whether the agent is a lean agent now (read again here)."""
    if plan.end_user_record_id is None and plan.product_post is None:
        return True
    from consumers.chatbot.lean_turn import is_lean

    agent = db.query(Agent).filter(Agent.id == call.agent_id, Agent.workspace_id == room.workspace_id).first()
    return agent is not None and is_lean(agent)


def _asker_still_posts(db: Any, room: Any, plan: RoomTurnPlan, roster: Roster) -> bool:
    if plan.product_post is not None:
        return True
    if plan.end_user_record_id is None:
        return asker_may_post(roster, plan.asker_id)
    if not end_user_may_post(roster, plan.end_user_record_id):
        return False
    from core.models.end_users import EndUser

    end_user_id = db.query(EndUser.end_user_id).filter(EndUser.id == plan.end_user_record_id).scalar()
    return end_user_id is not None and consent_record_id(db, room.workspace_id, end_user_id) == plan.end_user_record_id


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
    return room, db.get(Message, uuid.UUID(plan.message_id)) if plan.message_id is not None else None


def _turn_input(db: Any, room: Any, asked: Any, plan: RoomTurnPlan, call: AgentCall, roster: Roster, mark: str,
                with_field: bool) -> list:
    """The turn's input: a product post's (``services.rooms.product_turn_input``), or the room's for a message."""
    if plan.product_post is not None:
        from services.rooms.product_turn_input import product_post_messages

        return product_post_messages(db, room, call.agent_id, roster, plan.instruction or "", mark=mark)
    who = Asked(asked, plan.asker_id, plan.ask_role or MENTIONED, end_user_record_id=plan.end_user_record_id)
    return room_turn_messages(db, room, call.agent_id, who, roster, mark=mark, with_field=with_field)


def _lean_request(plan: RoomTurnPlan) -> Any:
    """A product's room turn is a product's turn (no person's, PRD-303), with the post's app context and picture
    (PRD-310); None for a person's turn, which runs as it always did."""
    if plan.end_user_record_id is None and plan.product_post is None:
        return None
    from consumers.chatbot.lean_request import LeanRequest

    return LeanRequest(app_context=plan.app_context, server_key=True, picture=plan.picture)


def turn_mark_of(plan: RoomTurnPlan, call: AgentCall) -> RoomTurn:
    """The room's mark for ``call``'s turn: the person who asked, the end user who did (PRD-303), or, for a product's
    agent post, no one, as a later run (it reads and posts its one reply)."""
    return RoomTurn(room_id=plan.room_id, workspace_id=plan.workspace_id, asker_id=plan.asker_id,
                    agent_id=call.agent_id, message_id=plan.message_id, followup_depth=plan.followup_depth,
                    later=plan.product_post is not None, end_user_record_id=plan.end_user_record_id)


async def _answer(db: Any, room: Any, asked: Any, plan: RoomTurnPlan, call: AgentCall, progress: Progress,
                  roster: Roster) -> AsyncIterator[str]:
    """The agent's turn, under the room's mark, its saves the agent's."""
    with_field = await field_has_entries(db, room.id)  # W3 US-303: a shorter window when the field has entries
    turn_mark = new_mark()  # the input's blocks and the entries read back from the field share it
    messages = _turn_input(db, room, asked, plan, call, roster, turn_mark, with_field)
    service = streaming_service(db, plan.workspace_id)
    service.chat_service = RoomReplies(db, room, plan, call, progress)
    runs_as = plan.runs_as_user_id if plan.runs_as_user_id is not None else plan.asker_id
    closed = bool(plan.app_context)  # PRD-303: a turn given app context keeps nothing in the room's field
    with room_turn(turn_mark_of(plan, call)), field_turn(plan.message_id, turn_mark, closed=closed):
        async for chunk in service.stream_response_with_agent(
            chat_id=str(room.id), messages=messages, agent_id=call.agent_id, user_id=runs_as,
            is_super_admin=asker_is_super_admin_now(db, plan), lean_request=_lean_request(plan),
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
    """The room's lock for one agent's turn: this process's (the session queue, keyed by the room), then the one
    every worker shares (``room_lock.across_workers``). The room is marked answering while it is held. ``RoomBusy``
    when the wait for it times out. The marker every worker reads is cleared only while no other turn has the room."""
    until = time.monotonic() + ROOM_WAIT_S
    async with AsyncExitStack() as held:
        try:
            await held.enter_async_context(get_session_queue().acquire(f"{plan.workspace_id}:{plan.room_id}"))
            hold = await held.enter_async_context(across_workers(plan.room_id, until))
        except asyncio.TimeoutError:
            raise RoomBusy() from None
        mark_answering(plan.room_id)
        try:
            await get_turn_registry().mark_inflight(plan.room_id)
            yield
        finally:
            clear_answering(plan.room_id)
            if not await hold.is_anothers():
                await get_turn_registry().clear_inflight(plan.room_id)


def _busy_notes(db: Any, plan: RoomTurnPlan, progress: Progress) -> None:
    """Each agent of the post that got no turn leaves its note: the room was busy."""
    room = db.get(Chat, uuid.UUID(plan.room_id))
    for call in progress.unanswered(plan):
        save_note(db, room, plan, call, progress, TurnError(CODE_ROOM_BUSY, BUSY_NOTE.format(agent=call.name)))


async def _held_turn(db: Any, plan: RoomTurnPlan, call: AgentCall, progress: Progress) -> AsyncIterator[str]:
    """One agent's frames, the room's lock held for its turn alone."""
    async with holding_the_room(plan), ends_its_tasks():
        async for chunk in one_agent(db, plan, call, progress):
            yield chunk


Shown = Callable[[AgentCall, AsyncIterator[str]], AsyncIterator[str]]


async def produce(plan: RoomTurnPlan, progress: Progress, shown: Optional[Shown] = None) -> AsyncIterator[str]:
    """Every mentioned agent's turn, in order, each holding the room's lock for its turn alone. When the wait
    for the lock times out: the ``ROOM_BUSY`` error frame, and the notes of the agents that got no turn.
    ``shown``: what each agent's frames become on the stream (PRD-303: a product's, ``product_stream``); as sent
    when None (a person's post)."""
    db = SessionLocal()
    try:
        for call in plan.agents:
            try:
                frames = _held_turn(db, plan, call, progress)
                async for chunk in (shown(call, frames) if shown is not None else frames):
                    yield chunk
            except RoomBusy:
                yield error_frame(ROOM_BUSY, CODE_ROOM_BUSY)
                _busy_notes(db, plan, progress)
                return
    finally:
        db.close()


async def post_once(plan: RoomTurnPlan) -> Optional[str]:
    """A product's agent post (PRD-303 §5.6): the one agent's turn, the room's lock held for it, its frames read
    here and dropped; the id of the reply it saved, or None when it saved none (it may not answer now, or it
    failed: no note is posted for a product's post). ``RoomBusy`` when the room cannot be had in time: nothing
    ran, nothing is posted."""
    db = SessionLocal()
    try:
        async with holding_the_room(plan):
            return await _post_held(db, plan, plan.agents[0])
    finally:
        db.close()


async def _post_held(db: Any, plan: RoomTurnPlan, call: AgentCall) -> Optional[str]:
    """The agent post's turn, the room held: None when the agent may not answer now; a failure is logged, and
    whatever reply was saved before it stands."""
    progress = Progress()
    room = db.get(Chat, uuid.UUID(plan.room_id))
    roster = room_roster(db, room) if room is not None else None
    if roster is None or why_not(db, room, plan, call, roster) is not None:
        return None
    try:
        async for _chunk in _answer(db, room, None, plan, call, progress, roster):
            continue
    except Exception:  # noqa: BLE001 — logged and rolled back; the post answers that nothing was posted
        logger.exception("[rooms] agent %s's post failed in room %s", call.agent_id, plan.room_id)
        db.rollback()
    return progress.saved.get(call.agent_id)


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


__all__ = ["AgentCall", "BUSY_NOTE", "CODE_ROOM_BUSY", "POST_MARKER_KEY", "PRODUCT_POST_ORIGIN", "Progress", "ROOM_BUSY", "ROOM_TURN_FRAME",
           "RoomBusy", "RoomReplies", "RoomTurnPlan", "Shown", "after_the_turns", "asker_is_super_admin_now", "holding_the_room",
           "one_agent", "post_once", "produce", "product_post_source", "save_note", "streaming_service", "turn_mark_of", "why_not"]
