"""A Stop ends the turn it was pressed on: all of it, and no other.

23 Dec 2026, one chat: Stop was pressed on a reply, and the next message, 9 seconds later, got no
answer. The marker a Stop leaves in Redis for the other workers outlived the turn it stopped, and
the next turn's watcher read it as its own. And the stopped turn went on: its tool loop, a task
beside the turn, called more tools and the model for a reply that was thrown away.

The registry, the detached turn, the chat's and the room's producers and the tool loop are the real
ones; Redis is a dict, the model and the tool are fakes.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import pytest

from api import chat
from consumers.chatbot import turn_work
from consumers.chatbot.turn_work import ends_its_tasks, turn_task
from services import chat_turns
from services.chat_turns import TurnRegistry, run_detached_turn
from services.rooms import ask_turns
from services.rooms import turns as room_turns
from tests.test_a_turn_that_did_not_answer_is_a_marker import (  # noqa: F401 — _chat_budgets is a fixture
    CARD_MOVE, CARD_MOVED, TOOLS, WS, _chat_budgets, _round, _service,
)
from tests.test_voice_latency_a2_chat_turn_timing import CHAT_ID, _post, route  # noqa: F401 — route is a fixture

CHAT = "c-stop"
STOPPED = [{"completed": False, "cancelled": True, "client_gone": False}]
ANSWERED = [{"completed": True, "cancelled": False, "client_gone": False}]
POLL = 0.01


class _Redis:
    """The marker operations of one Redis, shared by every registry built on it."""

    def __init__(self) -> None:
        self.kept: dict = {}

    async def set(self, key, value, ex=None):
        self.kept[key] = value
        return True

    async def get(self, key):
        return self.kept.get(key)

    async def exists(self, key):
        return int(key in self.kept)

    async def delete(self, key):
        return int(self.kept.pop(key, None) is not None)


def _worker(redis) -> TurnRegistry:
    """One API process's registry."""
    registry = TurnRegistry()
    registry._redis_resolved, registry._redis = True, redis
    return registry


@pytest.fixture(autouse=True)
def _polls_fast(monkeypatch):
    monkeypatch.setattr(chat_turns, "CANCEL_POLL_S", POLL)


async def _endless():
    while True:
        await asyncio.sleep(POLL / 2)
        yield '0:"tick"\n'


async def _an_answer():
    """Takes many polls of the marker, as a real answer does."""
    for _ in range(3):
        await asyncio.sleep(POLL * 3)
        yield '0:"text"\n'


class _Turn:
    """A turn of ``CHAT`` in one process, read to its end by a client that stays."""

    def __init__(self, registry, produce) -> None:
        self.ended: list = []
        self._over = asyncio.Event()
        self.read = asyncio.create_task(self._reads(registry, produce))

    async def _reads(self, registry, produce):
        async for _chunk in run_detached_turn(chat_id=CHAT, produce=produce, on_complete=self._ends,
                                              registry=registry):
            continue
        await self._over.wait()

    async def _ends(self, **how) -> None:
        self.ended.append(how)
        self._over.set()

    async def outcome(self):
        await asyncio.wait_for(self.read, timeout=3)
        return self.ended


# ── no other turn ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("same_process", [True, False], ids=["one process", "the next turn in another"])
def test_the_message_after_a_stop_is_answered(same_process):
    async def scenario():
        redis = _Redis()
        first, second = _worker(redis), _worker(redis)
        stopped = _Turn(first, _endless)
        await asyncio.sleep(POLL * 3)
        assert await first.request_cancel(CHAT) is True
        return await stopped.outcome(), await _Turn(first if same_process else second, _an_answer).outcome()

    assert asyncio.run(scenario()) == (STOPPED, ANSWERED)


def test_a_later_turn_leaves_the_marker_for_the_turn_it_was_meant_for():
    async def scenario():
        redis = _Redis()
        registry = _worker(redis)
        await registry.request_cancel(CHAT)
        (pressed_at,) = (float(value) for value in redis.kept.values())
        later = await registry.cancel_requested(CHAT, since=pressed_at + 0.001)
        meant = await _worker(redis).cancel_requested(CHAT, since=pressed_at - 0.001)
        return later, meant, redis.kept

    assert asyncio.run(scenario()) == (False, True, {})


# ── its own turn, wherever it runs and however early ────────────────────────

def test_a_stop_reaches_a_turn_of_another_process():
    async def scenario():
        redis = _Redis()
        turn = _Turn(_worker(redis), _endless)
        await asyncio.sleep(POLL * 3)
        assert await _worker(redis).request_cancel(CHAT) is True
        return await turn.outcome()

    assert asyncio.run(scenario()) == STOPPED


def test_a_stop_reaches_the_turn_the_newest_one_is_queued_behind():
    async def scenario():
        registry = _worker(_Redis())
        running = _Turn(registry, _endless)
        await asyncio.sleep(POLL * 3)
        queued = _Turn(registry, _endless)
        await asyncio.sleep(POLL * 3)
        await registry.request_cancel(CHAT)
        return await running.outcome(), await queued.outcome()

    assert asyncio.run(scenario()) == (STOPPED, STOPPED)


@pytest.mark.parametrize("timed", [True, False], ids=["turns timed", "turns not timed"])
def test_a_stop_pressed_while_the_message_is_being_routed_ends_its_turn(route, monkeypatch, timed):  # noqa: F811
    """The route has the message, no turn runs yet: the marker is all there is, and it is for this one."""
    from config import config

    monkeypatch.setattr(type(config), "CHAT_TURN_TIMING_ENABLED", timed)
    registry, routed = _worker(_Redis()), chat._turn_lane
    monkeypatch.setattr(chat_turns, "get_turn_registry", lambda: registry)

    def _stopped_while_routed(*args, **kwargs):
        asyncio.run(registry.request_cancel(CHAT_ID))  # the route's work runs in a thread, which has no loop
        return routed(*args, **kwargs)

    async def _slow(*_args):
        async for chunk in _an_answer():
            yield chunk

    monkeypatch.setattr(chat, "_turn_lane", _stopped_while_routed)
    monkeypatch.setattr(chat, "_turn_chunks", _slow)

    assert _post().status_code == 200
    assert route.noted == [True]  # the turn's end: cancelled


# ── all of it ───────────────────────────────────────────────────────────────

class _Tool:
    """A tool that starts, works until it is let go or cancelled, and takes a moment to stop."""

    def __init__(self, happened, stops_after=0.0) -> None:
        self.started, self.let_go = asyncio.Event(), asyncio.Event()
        self._happened, self._stops_after = happened, stops_after

    async def execute_and_format(self, tool_name, tool_args, **_):
        self.started.set()
        try:
            await self.let_go.wait()
        except asyncio.CancelledError:
            await asyncio.sleep(self._stops_after)
            self._happened.append("tool stopped")
            raise
        self._happened.append("tool finished")
        return CARD_MOVED


class _Model:
    """A model that is asked, and answers once it is let go."""

    def __init__(self, happened) -> None:
        self.started, self.let_go, self._happened = asyncio.Event(), asyncio.Event(), happened

    async def generate_response(self, messages, tools=None, on_delta=None):
        self._happened.append("model asked")
        self.started.set()
        try:
            await self.let_go.wait()
        except asyncio.CancelledError:
            self._happened.append("model stopped")
            raise
        return _round("Done.")


class _Work:
    """The real tool loop, or the real first model call, over a fake tool and a fake model."""

    def __init__(self, stops_after=0.0) -> None:
        self.happened: list = []
        self.tool, self.model = _Tool(self.happened, stops_after), _Model(self.happened)
        self._svc = _service()
        self._svc.tool_router = self.tool

    def session(self):
        return NS(close=lambda: self.happened.append("session closed"), rollback=lambda: None)

    def loop(self):
        runtime = NS(llm_manager=self.model, agent_id=322, workspace_id=WS, metadata=NS(name="Auto"))
        messages = [{"role": "system", "content": "You are Auto."}, {"role": "user", "content": "Move it"}]
        first = _round("", [{"id": "call_1", "type": "function",
                             "function": {"name": "platform_execute", "arguments": json.dumps(CARD_MOVE)}}])
        return self._svc._stream_tool_loop(first, messages, runtime, {}, TOOLS, prefetched=[])

    async def loop_with_the_turn_elsewhere(self):
        """The turn stands between the loop's frames, not in the loop, when Stop lands."""
        async for chunk in self.loop():
            yield chunk
            await self.tool.started.wait()
            await asyncio.Event().wait()

    def first_call(self):
        return self._svc._stream_llm_call(self.model, [], None)


def _in_a_chat(monkeypatch, work, frames):
    @asynccontextmanager
    async def _acquire(_key):
        yield

    monkeypatch.setattr(chat, "SessionLocal", work.session)
    monkeypatch.setattr(chat, "ChatService", lambda db: None)
    monkeypatch.setattr(chat, "StreamingChatService", lambda db, workspace_id=None: None)
    monkeypatch.setattr(chat, "get_session_queue", lambda: NS(acquire=_acquire))
    monkeypatch.setattr(chat, "turn_history", lambda *args, **kwargs: [])
    monkeypatch.setattr(chat, "_turn_chunks", lambda *_args: frames())
    return lambda: chat._produce_turn(NS(workspace_id=WS, chat_id=CHAT, message=None, page_context=None,
                                         message_id=None, spoken_mode=False, lane=NS(awaits_verdict=False)))


def _in_a_room(monkeypatch, work, frames):
    @asynccontextmanager
    async def _held(_plan):
        yield

    monkeypatch.setattr(room_turns, "SessionLocal", work.session)
    monkeypatch.setattr(room_turns, "holding_the_room", _held)
    monkeypatch.setattr(room_turns, "one_agent", lambda *_args: frames())
    return lambda: room_turns.produce(NS(agents=("Auto",)), progress=None)


def _asked_in_a_room(monkeypatch, work, frames):
    async def _ready():
        return True

    _in_a_room(monkeypatch, work, frames)
    return lambda: ask_turns.one_asked_turn(NS(agents=("Auto",)), None, held=True, ready=_ready)


WHERE = pytest.mark.parametrize("where", [_in_a_chat, _in_a_room, _asked_in_a_room])


async def _stopped_once(started, produce, redis=None):
    """How the turn ended, stopped once ``started`` is set, and time enough for anything left running."""
    registry = _worker(redis)
    turn = _Turn(registry, produce)
    await asyncio.wait_for(started.wait(), timeout=3)
    await asyncio.sleep(POLL)
    await registry.request_cancel(CHAT)
    return await turn.outcome()


@WHERE
@pytest.mark.parametrize("frames", ["loop", "loop_with_the_turn_elsewhere"])
@pytest.mark.usefixtures("_chat_budgets")
def test_a_stopped_turns_tool_stops_before_its_session_closes_and_nothing_follows(monkeypatch, where, frames):
    async def scenario():
        work = _Work()
        ended = await _stopped_once(work.tool.started, where(monkeypatch, work, getattr(work, frames)))
        work.tool.let_go.set()
        await asyncio.sleep(POLL * 6)
        return ended, tuple(work.happened)

    assert asyncio.run(scenario()) == (STOPPED, ("tool stopped", "session closed"))


@WHERE
def test_a_stopped_turns_model_call_stops_before_its_session_closes(monkeypatch, where):
    async def scenario():
        work = _Work()
        ended = await _stopped_once(work.model.started, where(monkeypatch, work, work.first_call))
        return ended, tuple(work.happened)

    assert asyncio.run(scenario()) == (STOPPED, ("model asked", "model stopped", "session closed"))


@pytest.mark.usefixtures("_chat_budgets")
def test_the_marker_of_the_same_stop_does_not_cut_the_wait_short(monkeypatch):
    """A tool that takes many polls to stop: the turn is cancelled here, and its watcher finds the marker."""
    async def scenario():
        work = _Work(stops_after=POLL * 10)
        ended = await _stopped_once(work.tool.started, _in_a_chat(monkeypatch, work, work.loop), redis=_Redis())
        return ended, tuple(work.happened)

    assert asyncio.run(scenario()) == (STOPPED, ("tool stopped", "session closed"))


@pytest.mark.usefixtures("_chat_budgets")
def test_a_turn_nobody_opened_for_chat_keeps_its_action(monkeypatch):
    """A voice call: speaking over Auto ends the reply, and the action under way still finishes."""
    async def scenario():
        work = _Work()

        async def _speaks():
            async for _frame in work.loop():
                continue

        speaking = asyncio.create_task(_speaks())
        await asyncio.wait_for(work.tool.started.wait(), timeout=3)
        speaking.cancel()
        await asyncio.wait({speaking})
        work.tool.let_go.set()
        await asyncio.sleep(POLL)
        return work.happened[0]

    assert asyncio.run(scenario()) == "tool finished"


# ── the turn's end, whatever its tasks do ───────────────────────────────────

def test_a_finished_task_is_left_as_it_is_and_the_turn_around_it_goes_on():
    async def scenario():
        async with ends_its_tasks():
            async with ends_its_tasks():  # an agent asked inside another's turn
                asked = turn_task(asyncio.sleep(0, result="the answer"))
                await asked
            later = turn_task(asyncio.Event().wait())
        return asked.result(), later.cancelled()

    assert asyncio.run(scenario()) == ("the answer", True)


def test_a_task_slow_to_stop_never_holds_the_turn_and_is_logged(monkeypatch, caplog):
    monkeypatch.setattr(turn_work, "END_WAIT_SECONDS", POLL)
    caplog.set_level(logging.WARNING, logger=turn_work.__name__)

    async def scenario():
        let_go = asyncio.Event()

        async def _slow_to_stop():
            try:
                await asyncio.Event().wait()
            finally:
                await let_go.wait()

        started = time.monotonic()
        async with ends_its_tasks():
            task = turn_task(_slow_to_stop())
            await asyncio.sleep(0)
        waited, still_running = time.monotonic() - started, not task.done()
        let_go.set()
        await asyncio.wait({task})
        return waited < 1, still_running

    assert asyncio.run(scenario()) == (True, True)
    assert "still stopping" in caplog.text


def test_a_task_that_fails_as_it_stops_is_logged(caplog):
    caplog.set_level(logging.WARNING, logger=turn_work.__name__)

    async def _fails_as_it_stops():
        try:
            await asyncio.Event().wait()
        finally:
            raise RuntimeError("the session was closed")

    async def scenario():
        async with ends_its_tasks():
            turn_task(_fails_as_it_stops())
            await asyncio.sleep(0)

    asyncio.run(scenario())
    assert "the session was closed" in caplog.text
