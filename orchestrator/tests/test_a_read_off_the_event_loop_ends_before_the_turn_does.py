"""``services.off_the_loop``: a turn's blocking read runs in a thread, and Stop waits for that thread.

A turn closes its session when Stop cancels it. ``asyncio.to_thread`` returns at once to a cancelled caller
while its thread runs on, so the session would be closed under the read. ``off_the_loop`` raises the
cancellation once the thread has ended, however often it is cancelled.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from contextvars import ContextVar

import pytest

from services.off_the_loop import off_the_loop

SOON_S = 2
_TURN: ContextVar[str] = ContextVar("the_turn", default="none")


def test_the_read_runs_in_a_thread_with_the_turns_context():
    def read(chat, *, recent):
        return chat, recent, _TURN.get(), threading.get_ident()

    async def scenario():
        _TURN.set("turn 4")
        return await off_the_loop(read, "c-1", recent=12), threading.get_ident()

    (*answered, reads_thread), loops_thread = asyncio.run(scenario())

    assert answered == ["c-1", 12, "turn 4"]
    assert reads_thread != loops_thread


def test_what_the_read_raises_is_raised_to_the_caller():
    def read():
        raise ValueError("no such chat")

    with pytest.raises(ValueError, match="no such chat"):
        asyncio.run(off_the_loop(read))


@pytest.mark.parametrize("stops", [1, 3])
def test_a_stop_is_raised_only_once_the_thread_has_ended(stops):
    let_go, reading, events = threading.Event(), threading.Event(), []

    def read():
        reading.set()
        let_go.wait(SOON_S)
        events.append("read ended")

    async def turn():
        try:
            await off_the_loop(read)
        finally:
            events.append("session closed")

    async def scenario():
        running = asyncio.create_task(turn())
        await asyncio.to_thread(reading.wait, SOON_S)
        for _ in range(stops):
            running.cancel()
            await asyncio.sleep(0.02)
        assert events == [], "the thread still uses the session"
        let_go.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(running, SOON_S)
        return running.cancelled()

    assert asyncio.run(scenario()) is True
    assert events == ["read ended", "session closed"]


def test_a_read_that_fails_after_the_stop_is_logged(caplog):
    let_go, reading = threading.Event(), threading.Event()

    def read():
        reading.set()
        let_go.wait(SOON_S)
        raise ValueError("the connection dropped")

    async def scenario():
        running = asyncio.create_task(off_the_loop(read))
        await asyncio.to_thread(reading.wait, SOON_S)
        running.cancel()
        await asyncio.sleep(0.02)
        let_go.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(running, SOON_S)

    with caplog.at_level(logging.WARNING, logger="services.off_the_loop"):
        asyncio.run(scenario())

    (record,) = caplog.records
    assert "the connection dropped" in str(record.exc_info[1])
