"""The wizard's progress stream waits for the next event instead of asking again and again.

redis-py's ``get_message`` answers None at once unless it is given its own timeout, so a loop
that calls it without one runs at full speed for as long as the page is open.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

from modules.intake import progress


class _QuietChannel:
    """A pubsub double: a few empty reads, then the event that ends the run."""

    def __init__(self, empty_reads: int) -> None:
        self.empty_reads = empty_reads
        self.waits: list = []
        self.closed = False

    async def subscribe(self, channel):
        return None

    async def unsubscribe(self, channel):
        return None

    async def close(self):
        self.closed = True

    async def get_message(self, ignore_subscribe_messages=False, timeout=0.0):
        self.waits.append(timeout)
        if len(self.waits) <= self.empty_reads:
            return None
        return {"type": "message", "data": json.dumps({"stage": progress.STAGE_COMPLETE})}


class _Redis:
    def __init__(self, channel: _QuietChannel) -> None:
        self._channel = channel

    async def lrange(self, key, start, end):
        return []

    def pubsub(self):
        return self._channel


def test_every_read_of_the_live_channel_waits(monkeypatch):
    channel = _QuietChannel(empty_reads=3)
    monkeypatch.setattr(progress, "_get_async_redis", AsyncMock(return_value=_Redis(channel)))

    async def scenario():
        return [frame async for frame in progress.stream("profile-1")]

    frames = asyncio.run(scenario())

    assert channel.waits == [progress._LIVE_WAIT_SECONDS] * 4
    assert progress._LIVE_WAIT_SECONDS > 0
    assert frames == ['data: {"stage": "complete"}\n\n']
    assert channel.closed
