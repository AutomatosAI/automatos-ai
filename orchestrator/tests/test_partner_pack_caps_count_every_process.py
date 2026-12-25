"""A pack's caps are what the partner was promised, so they hold for the install, not for each process.

Two processes are two sets of in-process counts over one Redis: ``_another_process`` empties the first,
as a process that has just started has none.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any, Dict, List, Tuple

import pytest

from modules.tools.partner import limits
from modules.tools.partner.limits import CONCURRENCY_LIMITED, RATE_LIMITED_LOCAL, pack_call_slot
from modules.tools.partner.request import PartnerRefusal

WS, OTHER_WS = "ws-1", "ws-2"
PACK = "ticketer"


class _Pipeline:
    """The commands the counts use, run together by ``execute`` as MULTI/EXEC runs them."""

    def __init__(self, store: "_Redis") -> None:
        self._store, self._queued = store, []

    def zadd(self, key: str, scores: Dict[str, float]) -> None:
        self._queued.append(lambda: self._store.sets.setdefault(key, {}).update(scores))

    def zcard(self, key: str) -> None:
        self._queued.append(lambda: len(self._store.sets.get(key, {})))

    def zrem(self, key: str, member: str) -> None:
        self._queued.append(lambda: self._store.sets.get(key, {}).pop(member, None))

    def zremrangebyscore(self, key: str, _low: str, high: float) -> None:
        def drop() -> None:
            self._store.sets[key] = {m: s for m, s in self._store.sets.get(key, {}).items() if s > high}
        self._queued.append(drop)

    def expire(self, key: str, seconds: int) -> None:
        self._queued.append(lambda: self._store.ttls.update({key: seconds}))

    def execute(self) -> List[Any]:
        if self._store.down:
            raise ConnectionError("redis is not answering")
        return [command() for command in self._queued]


class _Redis:
    def __init__(self) -> None:
        self.sets: Dict[str, Dict[str, float]] = {}
        self.ttls: Dict[str, int] = {}
        self.down = False

    def pipeline(self) -> _Pipeline:
        return _Pipeline(self)


@pytest.fixture
def shared(monkeypatch):
    """One Redis and the clock every process reads."""
    redis, clock = _Redis(), NS(now=1_000_000.0)
    monkeypatch.setattr(limits, "_shared_store", lambda: redis)
    monkeypatch.setattr(limits, "time", NS(time=lambda: clock.now, monotonic=lambda: clock.now))
    limits.reset_limits()
    yield NS(redis=redis, clock=clock)
    limits.reset_limits()


def _another_process() -> None:
    limits.reset_limits()


async def _call(workspace: str = WS, **caps: int) -> None:
    async with pack_call_slot(workspace, PACK, **caps):
        pass


async def _refused(**caps: int) -> Tuple[str, int]:
    with pytest.raises(PartnerRefusal) as refusal:
        await _call(**caps)
    return refusal.value.code, refusal.value.status_code


@pytest.mark.asyncio
async def test_the_calls_a_minute_are_counted_across_processes(shared):
    await _call(max_calls_per_minute=2)
    _another_process()
    await _call(max_calls_per_minute=2)
    _another_process()
    assert await _refused(max_calls_per_minute=2) == (RATE_LIMITED_LOCAL, 429)
    await _call(OTHER_WS, max_calls_per_minute=2)  # another workspace's pack has its own count

    shared.clock.now += limits.WINDOW_SECONDS + 1
    await _call(max_calls_per_minute=2)


@pytest.mark.asyncio
async def test_the_calls_in_flight_are_counted_across_processes(shared):
    async with pack_call_slot(WS, PACK, max_concurrency=1):
        _another_process()
        assert await _refused(max_concurrency=1) == (CONCURRENCY_LIMITED, 429)
    await _call(max_concurrency=1)  # the slot came back


@pytest.mark.asyncio
async def test_a_refused_call_uses_up_nothing(shared):
    async with pack_call_slot(WS, PACK, max_concurrency=1, max_calls_per_minute=2):
        for _ in range(3):
            assert (await _refused(max_concurrency=1, max_calls_per_minute=2))[0] == CONCURRENCY_LIMITED
    await _call(max_concurrency=1, max_calls_per_minute=2)


@pytest.mark.asyncio
async def test_the_slot_of_a_process_that_died_lapses(shared):
    slot = pack_call_slot(WS, PACK, max_concurrency=1)
    await slot.__aenter__()  # and the process is gone before it gives the slot back
    _another_process()
    assert (await _refused(max_concurrency=1))[0] == CONCURRENCY_LIMITED
    shared.clock.now += limits.SLOT_SECONDS + 1
    await _call(max_concurrency=1)
    await slot.__aexit__(None, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("without_redis", ["none", "down"])
async def test_without_redis_a_process_still_holds_the_caps_for_itself(shared, monkeypatch, without_redis):
    if without_redis == "none":
        monkeypatch.setattr(limits, "_shared_store", lambda: None)
    shared.redis.down = without_redis == "down"
    async with pack_call_slot(WS, PACK, max_concurrency=1, max_calls_per_minute=2):
        assert (await _refused(max_concurrency=1, max_calls_per_minute=2))[0] == CONCURRENCY_LIMITED
    await _call(max_concurrency=1, max_calls_per_minute=2)
    assert (await _refused(max_concurrency=1, max_calls_per_minute=2))[0] == RATE_LIMITED_LOCAL


@pytest.mark.asyncio
async def test_a_slot_that_cannot_be_given_back_does_not_fail_the_call(shared):
    async with pack_call_slot(WS, PACK, max_concurrency=1):
        shared.redis.down = True
    shared.redis.down = False
    shared.clock.now += limits.SLOT_SECONDS + 1
    await _call(max_concurrency=1)
