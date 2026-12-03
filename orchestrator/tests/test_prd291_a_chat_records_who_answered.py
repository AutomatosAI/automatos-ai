"""PRD-291 Wave 3 (US-306, D24): a chat records the agents that answered in it (``services.chat_answered_by``).

* **The record** (real Postgres, the schema ``create_all`` built, inside the suite's rolled-back transaction):
  the first agent to answer is the last one and the whole set; a second makes the set both, in order, and is
  the last; the same agent again adds no repeat. Every other field of ``last_context`` is kept. A room is never
  written, nor a chat for an agent that does not exist; a chat whose ``last_context`` is NULL or JSON null
  gets the record.
* **The turn** (DB-free): ``answered_by`` passes every frame through unchanged and records only after the last
  one; a write that fails, or a session that cannot be made, is logged and the turn's frames all arrive; a
  reply that raises or is closed early (Stop) records nothing.
* **The chat route's lanes** (``api.chat._turn_chunks``, DB-free): the agent the person chose and Auto each
  record the lane's agent, typed and spoken; a session agent (it talks in its terminal, never in the chat)
  records nothing.

Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from api.chat_dispatch import TurnLane
from api.chat_models import ChatMessageRequest, MessagePart
from consumers.chatbot.streaming import get_streaming_handler
from core.models.core import Agent, Chat
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_CHANNEL
from services.chat_answered_by import (
    ANSWERED_BY_FIELD, LAST_AGENT_FIELD, LAST_AGENT_NAME_FIELD, answered_by, record_answer,
)

RECORD_LOGGER = "services.chat_answered_by"
WS = "6a0f3c1e-2b4d-4e8f-9a1b-0291c0a70001"
CHAT_ID = "6a0f3c1e-2b4d-4e8f-9a1b-0291c0a7c4a7"
CHOSEN, AUTO = 41, 7
HANDLER = get_streaming_handler()
FRAMES = (HANDLER.format_aisdk_text("Here is the plan."), HANDLER.format_aisdk_finish())


# --------------------------------------------------------------------------- the record (real Postgres)


@pytest.fixture
def world(db_session, seed_workspace):
    db = db_session
    ws = uuid.UUID(seed_workspace())
    analyst, builder = (Agent(name=name, agent_type="custom", workspace_id=ws, status="active")
                        for name in ("Analyst", "Builder"))
    db.add_all([analyst, builder])
    db.flush()
    return NS(db=db, ws=ws, a=analyst, b=builder)


def _chat(world, last_context, *, room=False) -> str:
    tag = uuid.uuid4().hex[:10]
    person = world.db.execute(
        text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
        {"u": f"prd291-rec-{tag}", "e": f"prd291-rec-{tag}@example.invalid"}).scalar_one()
    kind = {"kind": CHAT_KIND_ROOM, "room_kind": ROOM_KIND_CHANNEL} if room else {}
    chat = Chat(user_id=person, workspace_id=world.ws, title=f"Plans {tag}", last_context=last_context, **kind)
    world.db.add(chat)
    world.db.flush()
    return str(chat.id)


def _context(world, chat_id):
    return world.db.execute(text("SELECT last_context FROM chats WHERE id = CAST(:c AS uuid)"),
                            {"c": chat_id}).scalar()


def test_the_first_agent_to_answer_is_the_last_one_and_the_whole_set(world):
    chat = _chat(world, {})

    assert record_answer(world.db, chat, world.a.id) is True

    assert _context(world, chat) == {LAST_AGENT_FIELD: world.a.id, LAST_AGENT_NAME_FIELD: "Analyst",
                                     ANSWERED_BY_FIELD: [world.a.id]}


def test_a_second_agent_joins_the_set_in_order_and_is_the_last(world):
    chat = _chat(world, {})
    record_answer(world.db, chat, world.a.id)

    record_answer(world.db, chat, world.b.id)

    context = _context(world, chat)
    assert context[ANSWERED_BY_FIELD] == [world.a.id, world.b.id]
    assert (context[LAST_AGENT_FIELD], context[LAST_AGENT_NAME_FIELD]) == (world.b.id, "Builder")


def test_the_same_agent_again_adds_no_repeat_and_is_the_last_again(world):
    chat = _chat(world, {})
    for agent in (world.a, world.b, world.a, world.a):
        record_answer(world.db, chat, agent.id)

    context = _context(world, chat)
    assert context[ANSWERED_BY_FIELD] == [world.a.id, world.b.id]
    assert (context[LAST_AGENT_FIELD], context[LAST_AGENT_NAME_FIELD]) == (world.a.id, "Analyst")


def test_every_other_field_of_the_context_is_kept(world):
    kept = {"topic": "launch", "promptTokens": 12, "nested": {"a": [1, 2]}}
    chat = _chat(world, dict(kept))

    record_answer(world.db, chat, world.b.id)

    context = _context(world, chat)
    assert {name: context[name] for name in kept} == kept
    assert set(context) == {*kept, LAST_AGENT_FIELD, LAST_AGENT_NAME_FIELD, ANSWERED_BY_FIELD}


def test_a_room_is_never_written(world):
    before = {"room_field": True}
    room = _chat(world, dict(before), room=True)

    assert record_answer(world.db, room, world.a.id) is False
    assert _context(world, room) == before


def test_an_agent_that_does_not_exist_writes_nothing(world):
    chat = _chat(world, {"topic": "launch"})
    unknown = max(world.a.id, world.b.id) + 100_000

    assert record_answer(world.db, chat, unknown) is False
    assert _context(world, chat) == {"topic": "launch"}


NO_CONTEXT = {
    "SQL NULL": text("UPDATE chats SET last_context = NULL WHERE id = CAST(:c AS uuid)"),
    "JSON null": text("UPDATE chats SET last_context = CAST('null' AS jsonb) WHERE id = CAST(:c AS uuid)"),
}


@pytest.mark.parametrize("stored", sorted(NO_CONTEXT))
def test_a_chat_with_no_context_gets_the_record(world, stored):
    chat = _chat(world, {})
    world.db.execute(NO_CONTEXT[stored], {"c": chat})

    assert record_answer(world.db, chat, world.a.id) is True
    assert _context(world, chat)[ANSWERED_BY_FIELD] == [world.a.id]


def test_a_set_that_is_not_a_list_is_started_again(world):
    chat = _chat(world, {ANSWERED_BY_FIELD: "not a list"})

    record_answer(world.db, chat, world.b.id)

    assert _context(world, chat)[ANSWERED_BY_FIELD] == [world.b.id]


# --------------------------------------------------------------------------- the turn (DB-free)


class _Sessions:
    """``SessionLocal`` as the record sees it: what each session it makes was asked to run, and how it ended."""

    def __init__(self, events=None, fail=None):
        self.events, self.fail = (events if events is not None else []), fail
        self.records, self.ended = [], []

    def __call__(self):
        return _Session(self)


class _Session:
    def __init__(self, made: _Sessions):
        self._made = made

    def execute(self, statement, params=None):
        if self._made.fail is not None:
            raise self._made.fail
        if "agent" in (params or {}):
            self._made.records.append(params)
            self._made.events.append("recorded")
        return NS(first=lambda: ("a chat",))

    def commit(self):
        self._made.ended.append("commit")

    def rollback(self):
        self._made.ended.append("rollback")

    def close(self):
        self._made.ended.append("close")


async def _reply(then=None):
    for frame in FRAMES:
        yield frame
    if then is not None:
        raise then


async def _consume(stream, events):
    got = []
    async for frame in stream:
        events.append(f"sent {len(got)}")
        got.append(frame)
    return got


def test_every_frame_goes_out_unchanged_and_then_the_chat_records_its_agent():
    events = []
    sessions = _Sessions(events)

    got = asyncio.run(_consume(answered_by(_reply(), sessions, CHAT_ID, CHOSEN), events))

    assert tuple(got) == FRAMES
    assert events == ["sent 0", "sent 1", "recorded"]
    (record,) = sessions.records
    assert (record["chat"], record["agent"]) == (CHAT_ID, CHOSEN)
    assert sessions.ended == ["commit", "close"]


def test_a_write_that_fails_is_logged_and_the_turn_ends_as_it_would_have(caplog):
    events = []
    sessions = _Sessions(events, fail=RuntimeError("the database went away"))

    with caplog.at_level(logging.ERROR, logger=RECORD_LOGGER):
        got = asyncio.run(_consume(answered_by(_reply(), sessions, CHAT_ID, CHOSEN), events))

    assert tuple(got) == FRAMES
    assert sessions.ended == ["rollback", "close"]
    (logged,) = [r for r in caplog.records if r.name == RECORD_LOGGER]
    assert logged.levelno == logging.ERROR and str(CHOSEN) in logged.getMessage()


def test_a_session_that_cannot_be_made_is_logged_and_the_turn_ends_as_it_would_have(caplog):
    def _no_session():
        raise RuntimeError("no database")

    with caplog.at_level(logging.ERROR, logger=RECORD_LOGGER):
        got = asyncio.run(_consume(answered_by(_reply(), _no_session, CHAT_ID, AUTO), []))

    assert tuple(got) == FRAMES
    assert [r.name for r in caplog.records if r.name == RECORD_LOGGER] == [RECORD_LOGGER]


def test_a_reply_that_raises_records_nothing_and_raises_as_before():
    sessions = _Sessions()

    with pytest.raises(ValueError):
        asyncio.run(_consume(answered_by(_reply(then=ValueError("the turn failed")), sessions, CHAT_ID, AUTO), []))

    assert sessions.records == []


def test_a_reply_closed_early_records_nothing():
    sessions = _Sessions()

    async def stop_after_the_first_frame():
        stream = answered_by(_reply(), sessions, CHAT_ID, AUTO)
        first = await stream.__anext__()
        await stream.aclose()
        return first

    assert asyncio.run(stop_after_the_first_frame()) == FRAMES[0]
    assert sessions.records == []


# --------------------------------------------------------------------------- the chat route's lanes (DB-free)


def _turn(route, lane, *, spoken=False, chosen=False):
    message = ChatMessageRequest(role="user", parts=[MessagePart(type="text", text="Plan the launch")])
    return route._Turn(workspace_id=WS, chat_id=CHAT_ID, user_id=3, message=message, message_id=uuid.uuid4(),
                       lane=lane, message_text="Plan the launch", mission_mode=False, plan_mode=False,
                       is_super_admin=False, page_context={}, spoken_mode=spoken, agent_chosen=chosen)


class _Streams:
    """The streaming service: a recorded reply, from whichever agent the turn names."""

    def __init__(self):
        self.streaming_handler = HANDLER
        self.asked = []

    async def stream_response_with_agent(self, **kwargs):
        self.asked.append(kwargs["agent_id"])
        for frame in FRAMES:
            yield frame


async def _drain(stream):
    return [frame async for frame in stream]


@pytest.fixture
def lanes(monkeypatch):
    """``api.chat`` with its own ``SessionLocal`` a recording stand-in and the app-name check answered."""
    from api import chat as route

    sessions = _Sessions()

    async def _apps_skipped(lane, **kwargs):
        return False

    monkeypatch.setattr(route, "SessionLocal", sessions)
    monkeypatch.setattr(route, "apps_skipped", _apps_skipped)
    return NS(route=route, sessions=sessions)


@pytest.mark.parametrize("spoken", [False, True])
@pytest.mark.parametrize("agent_id, chosen", [(CHOSEN, True), (AUTO, False)])
def test_the_chosen_agent_and_auto_each_record_the_lanes_agent(lanes, agent_id, chosen, spoken):
    """The chosen-agent lane and Auto's lane both name their answering agent in ``lane.agent_id``; Auto's
    ASSIGN and MISSION lanes are Auto's too (the ticket it files is the named agent's own item in the feed)."""
    service = _Streams()
    turn = _turn(lanes.route, TurnLane(agent_id=agent_id), spoken=spoken, chosen=chosen)

    frames = asyncio.run(_drain(lanes.route._turn_chunks(service, NS(), turn, [])))

    assert frames and service.asked == [agent_id]
    assert [(r["chat"], r["agent"]) for r in lanes.sessions.records] == [(CHAT_ID, agent_id)]


def test_a_session_agents_turn_records_nothing(lanes, monkeypatch):
    """A session agent talks in its terminal: the chat gets the turn's note, never an answer, so no record."""
    import services.cli_ticket_lane as cli_lane

    monkeypatch.setattr(cli_lane, "session_agent_terminal_message", lambda db, agent_id: "Use the terminal.")
    monkeypatch.setattr(lanes.route, "save_turn_note", lambda *args, **kwargs: True)
    monkeypatch.setattr(lanes.route, "ChatService", lambda db: None)
    service = _Streams()
    turn = _turn(lanes.route, TurnLane(agent_id=CHOSEN, session_agent=True), chosen=True)

    (frame,) = asyncio.run(_drain(lanes.route._turn_chunks(service, NS(), turn, [])))

    assert "Use the terminal." in frame
    assert service.asked == [] and lanes.sessions.records == []
