"""The recorder outlives an event loop: on the next one it keeps draining, and it ends when it is told to.

Its queue used to stay bound to the first loop. On another loop each wait raised, once a second, and a
cancel that arrived at that moment was lost, so the loop's shutdown waited for ever.
"""
from __future__ import annotations

import asyncio
from typing import List

import pytest

from modules.tools.discovery import signal_recorder as sr


@pytest.fixture
def recorder(monkeypatch):
    recorder, written, errors = sr.ToolSignalRecorder(), [], []
    monkeypatch.setattr(recorder, "_enabled", lambda: True)
    monkeypatch.setattr(recorder, "_interval_seconds", lambda: 0.02)
    monkeypatch.setattr(recorder, "_record_flush_error", errors.append)

    async def flush(batch: List) -> None:
        written.extend(signal.action_name for signal in batch)

    monkeypatch.setattr(recorder, "_flush", flush)
    return recorder, written, errors


def _signal(name: str) -> sr.ToolSignal:
    return sr.ToolSignal(action_name=name, success=True, agent_id=1, workspace_id="ws")


async def _record(recorder, name: str, seconds: float) -> None:
    recorder.record(_signal(name))
    await asyncio.sleep(seconds)


def test_it_drains_on_each_loop_it_is_used_on(recorder):
    recorder, written, errors = recorder
    for name in ("first", "second", "third"):
        asyncio.run(_record(recorder, name, 0.1))
    assert written == ["first", "second", "third"]
    assert errors == []


def test_what_was_still_queued_is_written_on_the_next_loop(recorder):
    recorder, written, errors = recorder
    asyncio.run(_record(recorder, "first", 0.1))
    recorder._queue.put_nowait(_signal("queued-1"))
    recorder._queue.put_nowait(_signal("queued-2"))
    asyncio.run(_record(recorder, "last", 0.1))
    assert written == ["first", "queued-1", "queued-2", "last"]
    assert errors == []
