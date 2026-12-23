"""PRD-291 Wave 3 (US-306, D24): a chat records the agents that answered in it (``services.chat_answered_by``).

* **The record** (real Postgres, the schema ``create_all`` built, inside the suite's rolled-back transaction):
  the first agent to answer is the last one and the whole set; a second makes the set both, in order, and is
  the last; the same agent again adds no repeat. Every other field of ``last_context`` is kept. A room is never
  written, nor a chat for an agent that does not exist; a chat whose ``last_context`` is NULL or JSON null
  gets the record. The workspace is part of the statement: another workspace's chat, or another workspace's
  agent, writes nothing; a platform system agent (no workspace) is recorded.
* **The turn** (DB-free): ``answered_by`` passes every frame through unchanged and, after the last one, hands
  the record to the best-effort threads without waiting for it (``best_effort.drain()`` waits before an
  assertion on what was written); a write that fails, or a session that cannot be made, is logged and the
  turn's frames all arrive; a reply that raises, is closed early (Stop) or sent the streaming handler's error
  line records nothing; closing the turn closes the reply it wraps at once. ``is_error_frame`` is True for the
  handler's error line and ``chat_turns.error_frame``, False for its text and finish frames.
* **The chat route's lanes** (``api.chat._turn_chunks``, DB-free): the agent the person chose and Auto each
  record the lane's agent in the turn's workspace, typed and spoken; a session agent (it talks in its terminal,
  never in the chat) records nothing.

Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from api.chat_dispatch import TurnLane
from api.chat_models import ChatMessageRequest, MessagePart
from consumers.chatbot.streaming import get_streaming_handler
from core import best_effort
from core.models.core import Agent, Chat
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_CHANNEL
from services.chat_answered_by import (
    ANSWERED_BY_FIELD, LAST_AGENT_FIELD, LAST_AGENT_NAME_FIELD, answered_by, record_answer,
)
from services.chat_turns import error_frame, is_error_frame

RECORD_LOGGER = "services.chat_answered_by"
WS = "6a0f3c1e-2b4d-4e8f-9a1b-0291c0a70001"
CHAT_ID = "6a0f3c1e-2b4d-4e8f-9a1b-0291c0a7c4a7"
CHOSEN, AUTO = 41, 7
HANDLER = get_streaming_handler()
FRAMES = (HANDLER.format_aisdk_text("Here is the plan."), HANDLER.format_aisdk_finish())
DRAIN_S = 5            # the longest a test waits for the handed-over writes
TURN_BOUND_S = 2.0     # a turn whose record is held up still ends well within this
GATE_WAIT_S = 10.0     # the most a held-up stand-in write waits for its test to let it go


# --------------------------------------------------------------------------- the record (real Postgres)


@pytest.fixture
def world(db_session, seed_workspace):
    db = db_session
    ws, other = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    analyst, builder = (Agent(name=name, agent_type="custom", workspace_id=ws, status="active")
                        for name in ("Analyst", "Builder"))
    db.add_all([analyst, builder])
    db.flush()
    return NS(db=db, ws=ws, other=other, a=analyst, b=builder)


def _agent(world, name, *, workspace_id, system=False) -> Agent:
    agent = Agent(name=name, agent_type="system" if system else "custom", workspace_id=workspace_id,
                  status="active", is_system_agent=system)
    world.db.add(agent)
    world.db.flush()
    return agent


def _chat(world, last_context, *, room=False, workspace_id=None) -> str:
    tag = uuid.uuid4().hex[:10]
    person = world.db.execute(
        text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
        {"u": f"prd291-rec-{tag}", "e": f"prd291-rec-{tag}@example.invalid"}).scalar_one()
    kind = {"kind": CHAT_KIND_ROOM, "room_kind": ROOM_KIND_CHANNEL} if room else {}
    chat = Chat(user_id=person, workspace_id=workspace_id or world.ws, title=f"Plans {tag}",
                last_context=last_context, **kind)
    world.db.add(chat)
    world.db.flush()
    return str(chat.id)


def _context(world, chat_id):
    return world.db.execute(text("SELECT last_context FROM chats WHERE id = CAST(:c AS uuid)"),
                            {"c": chat_id}).scalar()


def test_the_first_agent_to_answer_is_the_last_one_and_the_whole_set(world):
    chat = _chat(world, {})

    assert record_answer(world.db, world.ws, chat, world.a.id) is True

    assert _context(world, chat) == {LAST_AGENT_FIELD: world.a.id, LAST_AGENT_NAME_FIELD: "Analyst",
                                     ANSWERED_BY_FIELD: [world.a.id]}


def test_a_second_agent_joins_the_set_in_order_and_is_the_last(world):
    chat = _chat(world, {})
    record_answer(world.db, world.ws, chat, world.a.id)

    record_answer(world.db, world.ws, chat, world.b.id)

    context = _context(world, chat)
    assert context[ANSWERED_BY_FIELD] == [world.a.id, world.b.id]
    assert (context[LAST_AGENT_FIELD], context[LAST_AGENT_NAME_FIELD]) == (world.b.id, "Builder")


def test_the_same_agent_again_adds_no_repeat_and_is_the_last_again(world):
    chat = _chat(world, {})
    for agent in (world.a, world.b, world.a, world.a):
        record_answer(world.db, world.ws, chat, agent.id)

    context = _context(world, chat)
    assert context[ANSWERED_BY_FIELD] == [world.a.id, world.b.id]
    assert (context[LAST_AGENT_FIELD], context[LAST_AGENT_NAME_FIELD]) == (world.a.id, "Analyst")


def test_every_other_field_of_the_context_is_kept(world):
    kept = {"topic": "launch", "promptTokens": 12, "nested": {"a": [1, 2]}}
    chat = _chat(world, dict(kept))

    record_answer(world.db, world.ws, chat, world.b.id)

    context = _context(world, chat)
    assert {name: context[name] for name in kept} == kept
    assert set(context) == {*kept, LAST_AGENT_FIELD, LAST_AGENT_NAME_FIELD, ANSWERED_BY_FIELD}


def test_a_room_is_never_written(world):
    before = {"room_field": True}
    room = _chat(world, dict(before), room=True)

    assert record_answer(world.db, world.ws, room, world.a.id) is False
    assert _context(world, room) == before


def test_an_agent_that_does_not_exist_writes_nothing(world):
    chat = _chat(world, {"topic": "launch"})
    unknown = max(world.a.id, world.b.id) + 100_000

    assert record_answer(world.db, world.ws, chat, unknown) is False
    assert _context(world, chat) == {"topic": "launch"}


NO_CONTEXT = {
    "SQL NULL": text("UPDATE chats SET last_context = NULL WHERE id = CAST(:c AS uuid)"),
    "JSON null": text("UPDATE chats SET last_context = CAST('null' AS jsonb) WHERE id = CAST(:c AS uuid)"),
}


@pytest.mark.parametrize("stored", sorted(NO_CONTEXT))
def test_a_chat_with_no_context_gets_the_record(world, stored):
    chat = _chat(world, {})
    world.db.execute(NO_CONTEXT[stored], {"c": chat})

    assert record_answer(world.db, world.ws, chat, world.a.id) is True
    assert _context(world, chat)[ANSWERED_BY_FIELD] == [world.a.id]


def test_a_set_that_is_not_a_list_is_started_again(world):
    chat = _chat(world, {ANSWERED_BY_FIELD: "not a list"})

    record_answer(world.db, world.ws, chat, world.b.id)

    assert _context(world, chat)[ANSWERED_BY_FIELD] == [world.b.id]


def test_another_workspaces_chat_writes_nothing(world):
    theirs = _chat(world, {"topic": "launch"}, workspace_id=world.other)

    assert record_answer(world.db, world.ws, theirs, world.a.id) is False
    assert _context(world, theirs) == {"topic": "launch"}


def test_another_workspaces_agent_writes_nothing(world):
    chat = _chat(world, {"topic": "launch"})
    stranger = _agent(world, "Stranger", workspace_id=world.other)

    assert record_answer(world.db, world.ws, chat, stranger.id) is False
    assert _context(world, chat) == {"topic": "launch"}


def test_a_platform_system_agent_is_recorded_in_any_workspace(world):
    chat = _chat(world, {})
    platform = _agent(world, "Platform Helper", workspace_id=None, system=True)

    assert record_answer(world.db, world.ws, chat, platform.id) is True
    assert _context(world, chat) == {LAST_AGENT_FIELD: platform.id, LAST_AGENT_NAME_FIELD: "Platform Helper",
                                     ANSWERED_BY_FIELD: [platform.id]}


# --------------------------------------------------------------------------- the turn (DB-free)


class _Sessions:
    """``SessionLocal`` as the record sees it: what each session it makes was asked to run, and how it ended."""

    def __init__(self, events=None, fail=None, gate=None):
        self.events, self.fail, self.gate = (events if events is not None else []), fail, gate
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
            if self._made.gate is not None:  # a slow write: held until the test lets it go
                self._made.gate.wait(GATE_WAIT_S)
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

    got = asyncio.run(_consume(answered_by(_reply(), sessions, WS, CHAT_ID, CHOSEN), events))

    assert best_effort.drain(DRAIN_S)
    assert tuple(got) == FRAMES
    assert events == ["sent 0", "sent 1", "recorded"]
    (record,) = sessions.records
    assert (record["ws"], record["chat"], record["agent"]) == (WS, CHAT_ID, CHOSEN)
    assert sessions.ended == ["commit", "close"]


def test_a_write_that_fails_is_logged_and_the_turn_ends_as_it_would_have(caplog):
    events = []
    sessions = _Sessions(events, fail=RuntimeError("the database went away"))

    with caplog.at_level(logging.ERROR, logger=RECORD_LOGGER):
        got = asyncio.run(_consume(answered_by(_reply(), sessions, WS, CHAT_ID, CHOSEN), events))
        assert best_effort.drain(DRAIN_S)

    assert tuple(got) == FRAMES
    assert sessions.ended == ["rollback", "close"]
    (logged,) = [r for r in caplog.records if r.name == RECORD_LOGGER]
    assert logged.levelno == logging.ERROR and str(CHOSEN) in logged.getMessage()
    assert logged.exc_info is not None  # logged with its trace


def test_a_session_that_cannot_be_made_is_logged_and_the_turn_ends_as_it_would_have(caplog):
    def _no_session():
        raise RuntimeError("no database")

    with caplog.at_level(logging.ERROR, logger=RECORD_LOGGER):
        got = asyncio.run(_consume(answered_by(_reply(), _no_session, WS, CHAT_ID, AUTO), []))
        assert best_effort.drain(DRAIN_S)

    assert tuple(got) == FRAMES
    assert [r.name for r in caplog.records if r.name == RECORD_LOGGER] == [RECORD_LOGGER]


def test_a_reply_that_raises_records_nothing_and_raises_as_before():
    sessions = _Sessions()

    with pytest.raises(ValueError):
        asyncio.run(_consume(answered_by(_reply(then=ValueError("the turn failed")), sessions, WS, CHAT_ID, AUTO),
                             []))

    assert best_effort.drain(DRAIN_S)
    assert sessions.records == []


def test_a_reply_closed_early_records_nothing():
    sessions = _Sessions()

    async def stop_after_the_first_frame():
        stream = answered_by(_reply(), sessions, WS, CHAT_ID, AUTO)
        first = await stream.__anext__()
        await stream.aclose()
        return first

    assert asyncio.run(stop_after_the_first_frame()) == FRAMES[0]
    assert best_effort.drain(DRAIN_S)
    assert sessions.records == []


def test_closing_the_turn_early_closes_the_reply_it_wraps_at_once_and_records_nothing():
    sessions = _Sessions()
    closed = []

    async def reply():
        try:
            for frame in FRAMES:
                yield frame
        finally:
            closed.append("reply closed")

    async def stop_after_the_first_frame():
        stream = answered_by(reply(), sessions, WS, CHAT_ID, AUTO)
        first = await stream.__anext__()
        await stream.aclose()
        return first, list(closed)  # what had run by the time aclose() returned

    first, closed_by_then = asyncio.run(stop_after_the_first_frame())

    assert first == FRAMES[0] and closed_by_then == ["reply closed"]
    assert best_effort.drain(DRAIN_S)
    assert sessions.records == [] and sessions.ended == []


def test_a_reply_that_sent_the_handlers_error_line_and_ended_normally_records_nothing():
    """The streaming service catches its own failure: one error line (``format_aisdk_error``), then it ends as
    a turn that answered would. That turn did not answer."""
    sessions = _Sessions()

    async def failed_reply():
        yield HANDLER.format_aisdk_text("Let me look.")
        yield HANDLER.format_aisdk_error("The model could not answer.", code="model_error")

    got = asyncio.run(_consume(answered_by(failed_reply(), sessions, WS, CHAT_ID, AUTO), []))

    assert best_effort.drain(DRAIN_S)
    assert len(got) == 2 and got[1].startswith("e:")
    assert sessions.records == [] and sessions.ended == []


def test_the_error_line_test_matches_the_streaming_handlers_own_error_line():
    """``consumers.chatbot.streaming`` writes its own ``e:`` literal; this keeps the two together."""
    assert is_error_frame(HANDLER.format_aisdk_error("x", code="y")) is True
    assert is_error_frame(error_frame("x")) is True
    assert [is_error_frame(frame) for frame in FRAMES] == [False, False]  # the text frame, the finish frame
    assert is_error_frame(None) is False and is_error_frame(b"e:{}") is False


def test_the_turn_ends_without_waiting_for_its_record():
    """The record is handed over, not awaited: a write held up on its own thread does not hold the turn (nor,
    in the route, the chat's session queue)."""
    gate = threading.Event()
    sessions = _Sessions(gate=gate)

    async def the_turn():
        stream = answered_by(_reply(), sessions, WS, CHAT_ID, CHOSEN)
        return await asyncio.wait_for(_consume(stream, []), timeout=TURN_BOUND_S)

    try:
        got = asyncio.run(the_turn())
        assert tuple(got) == FRAMES
        assert sessions.records == []  # the write is still held
    finally:
        gate.set()
    assert best_effort.drain(DRAIN_S)
    (record,) = sessions.records
    assert record["agent"] == CHOSEN and sessions.ended == ["commit", "close"]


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

    assert best_effort.drain(DRAIN_S)
    assert frames and service.asked == [agent_id]
    assert [(r["ws"], r["chat"], r["agent"]) for r in lanes.sessions.records] == [(WS, CHAT_ID, agent_id)]


def test_a_session_agents_turn_records_nothing(lanes, monkeypatch):
    """A session agent talks in its terminal: the chat gets the turn's note, never an answer, so no record."""
    import services.cli_ticket_lane as cli_lane

    monkeypatch.setattr(cli_lane, "session_agent_terminal_message", lambda db, agent_id: "Use the terminal.")
    monkeypatch.setattr(lanes.route, "save_turn_note", lambda *args, **kwargs: True)
    monkeypatch.setattr(lanes.route, "ChatService", lambda db: None)
    service = _Streams()
    turn = _turn(lanes.route, TurnLane(agent_id=CHOSEN, session_agent=True), chosen=True)

    (frame,) = asyncio.run(_drain(lanes.route._turn_chunks(service, NS(), turn, [])))

    assert best_effort.drain(DRAIN_S)
    assert "Use the terminal." in frame
    assert service.asked == [] and lanes.sessions.records == []
