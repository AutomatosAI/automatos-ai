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
    """The sorted-set commands the hub uses, and TIME; any other (a SCAN) is an AttributeError the hub would log."""

    def __init__(self, clock):
        self.scores, self.clock = {}, clock

    async def time(self):
        return int(self.clock.now), 0

    async def zadd(self, key, scores, gt=False):
        held = self.scores.setdefault(key, {})
        held.update({m: max(s, held.get(m, s)) if gt else s for m, s in scores.items()})

    async def zremrangebyscore(self, key, _low, high):
        self.scores[key] = {m: s for m, s in self.scores.get(key, {}).items() if s > high}

    async def zrangebyscore(self, key, low, _high):
        return [m for m, s in self.scores.get(key, {}).items() if s >= low]

    async def aclose(self):
        return None


@pytest.fixture
def shared(monkeypatch):
    """Two processes' hubs over one Redis, Redis's clock (``now``), and how far the host's is ahead of it."""
    clock = NS(now=1_000_000.0, host_ahead=0.0)
    redis = _SortedSets(clock)
    monkeypatch.setattr(stream_hub, "_redis_configured", lambda: True)
    monkeypatch.setattr(stream_hub, "_new_async_redis", lambda: redis)
    monkeypatch.setattr(stream_hub, "time", NS(time=lambda: clock.now + clock.host_ahead,
                                                 monotonic=lambda: clock.now))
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


@pytest.mark.asyncio
async def test_hosts_whose_clocks_differ_agree_on_when_a_lease_ends(shared):
    dashboard = uuid4()
    shared.clock.host_ahead = 60.0  # the host that writes the lease
    await shared.one.refresh_viewer_lease_async(uuid4(), dashboard)
    shared.clock.host_ahead = 300.0  # the host that reads it
    assert await shared.two.active_viewer_dashboard_ids_async() == {dashboard}
    shared.clock.host_ahead = 0.0
    shared.clock.now += 46
    assert await shared.two.active_viewer_dashboard_ids_async() == set()


@pytest.mark.asyncio
async def test_a_write_held_up_on_its_way_does_not_shorten_a_later_lease(shared):
    workspace, dashboard = uuid4(), uuid4()
    await shared.one.refresh_viewer_lease_async(workspace, dashboard)
    shared.clock.now -= 20  # the other process read the time 20 seconds earlier, and its write arrives only now
    await shared.two.refresh_viewer_lease_async(workspace, dashboard)
    shared.clock.now += 50  # past the end of the held-up lease, inside the later one
    assert await shared.one.active_viewer_dashboard_ids_async() == {dashboard}
