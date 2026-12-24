"""``consumers.chatbot.together``: several waits at the same time, answered in the order they were asked."""
from __future__ import annotations

import asyncio

import pytest

from consumers.chatbot.together import together


class _Reads:
    """Reads that wait for one another: ``read(name)`` answers once ``others`` reads have begun."""

    def __init__(self):
        self.running, self.most, self.cancelled = 0, 0, []

    def read(self, name, waits=0.0, error=None):
        async def call():
            self.running += 1
            self.most = max(self.most, self.running)
            try:
                await asyncio.sleep(waits)
                if error is not None:
                    raise error
                return name
            except asyncio.CancelledError:
                self.cancelled.append(name)
                raise
            finally:
                self.running -= 1
        return call


def test_the_answers_are_in_the_order_asked_whichever_comes_first():
    reads = _Reads()
    answers = asyncio.run(together(reads.read("slow", 0.03), reads.read("quick"), reads.read("middling", 0.01)))
    assert answers == ["slow", "quick", "middling"] and reads.most == 3


def test_no_more_run_at_once_than_asked():
    reads = _Reads()
    answers = asyncio.run(together(*(reads.read(n, 0.005) for n in range(6)), at_once=2))
    assert answers == list(range(6)) and reads.most == 2


def test_a_failure_is_raised_as_it_is_and_ends_the_others():
    reads, broke = _Reads(), ValueError("no such table")
    with pytest.raises(ValueError) as raised:
        asyncio.run(together(reads.read("long", 30), reads.read("broken", error=broke)))
    assert raised.value is broke and reads.cancelled == ["long"] and reads.running == 0


def test_a_call_still_waiting_for_room_never_begins_after_a_failure():
    reads = _Reads()
    with pytest.raises(ValueError):
        asyncio.run(together(reads.read("long", 30), reads.read("broken", error=ValueError()),
                             reads.read("waiting", 30), at_once=2))
    assert reads.cancelled == ["long"] and reads.running == 0


def test_a_call_under_way_when_another_fails_may_end_by_itself():
    reads = _Reads()
    with pytest.raises(ValueError):
        asyncio.run(together(reads.read("short", 0.01), reads.read("broken", error=ValueError()),
                             reads.read("waiting", 30), at_once=2, finish_seconds=20))
    assert reads.cancelled == [] and reads.running == 0


def test_a_call_that_takes_longer_than_that_is_ended():
    reads = _Reads()
    with pytest.raises(ValueError):
        asyncio.run(together(reads.read("long", 30), reads.read("broken", error=ValueError()), finish_seconds=0.01))
    assert reads.cancelled == ["long"] and reads.running == 0


def test_a_caller_that_is_stopped_ends_them_all():
    reads = _Reads()

    async def scenario():
        waiting = asyncio.create_task(together(reads.read("a", 30), reads.read("b", 30)))
        while reads.running < 2:
            await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

    asyncio.run(scenario())
    assert sorted(reads.cancelled) == ["a", "b"]


def test_nothing_asked_is_nothing_answered():
    assert asyncio.run(together()) == []
