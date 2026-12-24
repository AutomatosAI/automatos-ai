"""Who has a live dashboard open, across the API's processes: one sorted set in Redis, scored by when each lease ends.

Every process asks on every telemetry tick (five seconds). It read the whole keyspace to answer; it reads one key now.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

from services.dashboards.telemetry import stream_hub
from services.dashboards.telemetry.stream_hub import DashboardStreamHub


class _SortedSets:
    """The three sorted-set commands the hub uses; any other (a SCAN) is an AttributeError the hub would log."""

    def __init__(self):
        self.scores = {}

    async def zadd(self, key, scores):
        self.scores.setdefault(key, {}).update(scores)

    async def zremrangebyscore(self, key, _low, high):
        self.scores[key] = {m: s for m, s in self.scores.get(key, {}).items() if s > high}

    async def zrangebyscore(self, key, low, _high):
        return [m for m, s in self.scores.get(key, {}).items() if s >= low]

    async def aclose(self):
        return None


@pytest.fixture
def shared(monkeypatch):
    """Two processes' hubs over one Redis, and the clock they read."""
    redis, clock = _SortedSets(), NS(now=1_000_000.0)
    monkeypatch.setattr(stream_hub, "_redis_configured", lambda: True)
    monkeypatch.setattr(stream_hub, "_new_async_redis", lambda: redis)
    monkeypatch.setattr(stream_hub, "time", NS(time=lambda: clock.now, monotonic=lambda: clock.now))
    return NS(one=DashboardStreamHub(grace_seconds=30.0), two=DashboardStreamHub(grace_seconds=30.0),
              redis=redis, clock=clock)


@pytest.mark.asyncio
async def test_a_dashboard_open_on_one_process_is_active_on_every_process(shared):
    watched, unwatched = uuid4(), uuid4()
    await shared.one.refresh_viewer_lease_async(uuid4(), watched)
    active = await shared.two.active_viewer_dashboard_ids_async()
    assert active == {UUID(str(watched))} and unwatched not in active


@pytest.mark.asyncio
async def test_a_lease_nobody_extends_lapses_and_is_removed(shared):
    workspace, closed, still_open = uuid4(), uuid4(), uuid4()
    await shared.one.refresh_viewer_lease_async(workspace, closed)
    shared.clock.now += 40  # the lease is 45 seconds: the 30 of grace and 15 more
    await shared.one.refresh_viewer_lease_async(workspace, still_open)
    assert await shared.two.active_viewer_dashboard_ids_async() == {closed, still_open}
    shared.clock.now += 10
    assert await shared.two.active_viewer_dashboard_ids_async() == {still_open}
    assert len(shared.redis.scores[stream_hub.VIEWERS_KEY]) == 1
