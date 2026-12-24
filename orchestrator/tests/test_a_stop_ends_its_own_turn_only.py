"""Stop ends the turns asked for before it was pressed, on any worker, and no other.

``services.chat_turns`` tells the workers about a Stop with a marker in Redis. The marker held "1" and
lived for two minutes after the turn it was for had ended, so the next message of the same chat found it
and was cancelled before it said anything. The marker now holds the time Stop was pressed:

* a message asked after a Stop runs to its end, while the marker is still there;
* a Stop pressed after the message arrived ends the turn, also when it lands before the turn starts;
* the marker is read, never taken away: each turn waiting on another worker has to see it;
* a Stop reaches every turn of the chat in this process, not only the newest one;
* a Stop that lands while the turn is still marking itself in flight ends the client's stream;
* a turn that Stop has already reached gets time to clean up before it is cancelled a second time.

No Redis server, database or app: Redis is a dict behind the four calls the registry makes.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from core.monitoring import turn_clock
from services import chat_turns
from services.chat_turns import CANCEL_TTL_S, TurnRegistry, run_detached_turn

CHAT = "c-stop"
CANCEL_KEY = f"chat:turn:cancel:{CHAT}"
SOON_S = 2
STOPPED = {"completed": False, "cancelled": True, "client_gone": False}
ANSWERED = {"completed": True, "cancelled": False, "client_gone": False}


class _Redis:
    """The calls the registry makes, over a dict the workers share."""

    def __init__(self) -> None:
        self.held, self.ttl = {}, {}

    async def set(self, key, value, ex=None):
        self.held, self.ttl = {**self.held, key: value}, {**self.ttl, key: ex}
        return True

    async def get(self, key):
        return self.held.get(key)

    async def exists(self, key):
        return int(key in self.held)

    async def delete(self, key):
        self.held = {name: value for name, value in self.held.items() if name != key}
        return 1


class _Hook:
    def __init__(self) -> None:
        self.calls = []

    async def __call__(self, **kwargs) -> None:
        self.calls.append(kwargs)


@pytest.fixture(autouse=True)
def _polls_fast_and_leaves_no_clock(monkeypatch):
    monkeypatch.setattr(chat_turns, "CANCEL_POLL_S", 0.005)
    turn_clock.leave(None)
    yield
    turn_clock.leave(None)


def _worker(redis) -> TurnRegistry:
    """One worker's registry, on the Redis it shares with the others."""
    registry = TurnRegistry()
    registry._redis_resolved, registry._redis = True, redis
    return registry


async def _short_reply():
    for number in range(4):
        await asyncio.sleep(0.01)
        yield f'0:"{number}"\n'


async def _endless_reply():
    while True:
        await asyncio.sleep(0.005)
        yield '0:"tick"\n'


async def _reply_of(registry, produce, hook):
    """Everything the client got, up to the end of the stream."""
    stream = run_detached_turn(chat_id=CHAT, produce=produce, on_complete=hook, registry=registry)
    frames = [frame async for frame in stream]
    await asyncio.sleep(0.02)  # the hook runs just after the stream's end
    return frames


def test_the_message_after_a_stop_runs_to_its_end():
    async def scenario():
        registry, hook = _worker(_Redis()), _Hook()
        await registry.request_cancel(CHAT)
        await asyncio.sleep(0.01)
        frames = await _reply_of(registry, _short_reply, hook)
        return frames, hook.calls, registry._redis.held, registry._redis.ttl

    frames, calls, held, ttl = asyncio.run(scenario())

    assert len(frames) == 4 and calls == [ANSWERED]
    assert CANCEL_KEY in held, "the marker was still there: the turn ignored it because it is older"
    assert ttl[CANCEL_KEY] == CANCEL_TTL_S


def test_a_stop_on_another_worker_ends_the_turn_it_was_pressed_for():
    async def scenario():
        redis, hook = _Redis(), _Hook()
        here, there = _worker(redis), _worker(redis)
        reply = asyncio.create_task(_reply_of(here, _endless_reply, hook))
        await asyncio.sleep(0.03)
        reached = await there.request_cancel(CHAT)
        await asyncio.wait_for(reply, SOON_S)
        return reached, hook.calls, redis.held

    reached, calls, held = asyncio.run(scenario())

    assert reached is True and calls == [STOPPED]
    assert CANCEL_KEY in held, "a turn waiting on a third worker has to see the same Stop"


def test_a_stop_pressed_while_the_message_was_being_saved_ends_its_turn():
    """The turn's clock starts when the request arrives; the turn itself starts later."""
    async def scenario():
        redis, hook = _Redis(), _Hook()
        turn_clock.begin(turn_clock.ORIGIN_REQUEST)
        await asyncio.sleep(0.01)
        await _worker(redis).request_cancel(CHAT)
        await asyncio.wait_for(_reply_of(_worker(redis), _endless_reply, hook), SOON_S)
        return hook.calls

    assert asyncio.run(scenario()) == [STOPPED]


@pytest.mark.parametrize("held", [None, "1", "", "soon"])
def test_a_marker_that_holds_no_time_after_the_message_stops_nothing(held):
    async def scenario():
        registry = _worker(_Redis())
        if held is not None:
            await registry._redis.set(CANCEL_KEY, held)
        return await registry.cancel_requested(CHAT, time.time())

    assert asyncio.run(scenario()) is False


def test_a_stop_reaches_the_turn_replying_and_the_one_waiting_behind_it():
    async def scenario():
        registry, first, second = _worker(None), _Hook(), _Hook()
        replies = [asyncio.create_task(_reply_of(registry, _endless_reply, hook)) for hook in (first, second)]
        await asyncio.sleep(0.03)
        assert registry.local_turns == 2
        await registry.request_cancel(CHAT)
        await asyncio.wait_for(asyncio.gather(*replies), SOON_S)
        return first.calls, second.calls, registry.local_turns

    assert asyncio.run(scenario()) == ([STOPPED], [STOPPED], 0)


def test_one_turns_end_leaves_the_other_turn_of_the_chat_in_flight():
    async def scenario():
        registry = _worker(None)
        waiting = asyncio.create_task(_reply_of(registry, _endless_reply, _Hook()))
        await asyncio.sleep(0.01)
        await _reply_of(registry, _short_reply, _Hook())
        still = await registry.is_in_flight(CHAT)
        await registry.request_cancel(CHAT)
        await asyncio.wait_for(waiting, SOON_S)
        return still, await registry.is_in_flight(CHAT)

    assert asyncio.run(scenario()) == (True, False)


def test_a_stop_before_the_turn_is_marked_in_flight_still_ends_the_stream():
    class _SlowToMark(TurnRegistry):
        async def mark_inflight(self, chat_id):
            await asyncio.sleep(SOON_S * 10)

    async def scenario():
        registry, hook = _SlowToMark(), _Hook()
        registry._redis_resolved = True
        reply = asyncio.create_task(_reply_of(registry, _short_reply, hook))
        await asyncio.sleep(0.02)
        await registry.request_cancel(CHAT)
        return await asyncio.wait_for(reply, SOON_S), hook.calls

    assert asyncio.run(scenario()) == ([], [STOPPED])


@pytest.mark.parametrize("grace,cleaned", [(SOON_S, ["done"]), (0.0, [])])
def test_a_stopped_turn_has_time_to_clean_up_before_it_is_cancelled_again(monkeypatch, grace, cleaned):
    """The Stop's own worker cancels the turn at once and then finds its own marker."""
    monkeypatch.setattr(chat_turns, "STOP_GRACE_S", grace)
    ended = []

    async def slow_to_close():
        try:
            async for frame in _endless_reply():
                yield frame
        finally:
            await asyncio.sleep(0.1)
            ended.append("done")

    async def scenario():
        registry = _worker(_Redis())
        reply = asyncio.create_task(_reply_of(registry, slow_to_close, _Hook()))
        await asyncio.sleep(0.03)
        await registry.request_cancel(CHAT)
        await asyncio.wait_for(reply, SOON_S)

    asyncio.run(scenario())

    assert ended == cleaned
