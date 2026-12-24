"""``check_rate_limit`` counts the requests it allowed, not the ones it refused.

A caller that kept trying while refused used to push its own window forward and stay locked out;
now it is let in again as soon as its allowed requests have aged out.
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from core.security import rate_limiter


class _FakePipeline:
    def __init__(self, redis):
        self._redis, self._ops = redis, []

    def __getattr__(self, name):
        def queue(*args, **kwargs):
            self._ops.append((name, args, kwargs))
            return self
        return queue

    def execute(self):
        return [getattr(self._redis, name)(*args, **kwargs) for name, args, kwargs in self._ops]


class _FakeRedis:
    """The sorted-set commands the limiter uses, on a dict."""

    def __init__(self):
        self.z = {}

    def zremrangebyscore(self, key, low, high):
        self.z[key] = {m: score for m, score in self.z.get(key, {}).items() if not low <= score <= high}

    def zcard(self, key):
        return len(self.z.get(key, {}))

    def zadd(self, key, mapping):
        self.z.setdefault(key, {}).update(mapping)

    def zrem(self, key, member):
        self.z.get(key, {}).pop(member, None)

    def expire(self, key, ttl):
        return True

    def pipeline(self):
        return _FakePipeline(self)


@pytest.fixture
def clock(monkeypatch):
    now = {"at": 1000.0}
    monkeypatch.setattr(rate_limiter.time, "time", lambda: now["at"])
    return now


@pytest.fixture
def redis(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(rate_limiter, "_get_redis", lambda: fake)
    return fake


def _allowed() -> bool:
    try:
        asyncio.run(rate_limiter.check_rate_limit("ws-1", "git_clone", max_requests=2, window_seconds=60))
    except HTTPException as refused:
        assert refused.status_code == 429 and refused.headers["Retry-After"] == "60"
        assert refused.detail == "Rate limit exceeded for git_clone. Max 2 requests per 60s."
        return False
    return True


def test_a_caller_that_keeps_trying_is_let_in_once_its_allowed_requests_age_out(clock, redis):
    assert [_allowed(), _allowed()] == [True, True]
    for second in range(10, 60, 10):
        clock["at"] = 1000.0 + second
        assert _allowed() is False
    clock["at"] = 1061.0
    assert _allowed() is True


def test_two_requests_at_the_same_instant_count_as_two(clock, redis):
    assert [_allowed(), _allowed(), _allowed()] == [True, True, False]


def test_a_refusal_stands_when_it_cannot_be_taken_out_of_the_window(clock, redis, monkeypatch):
    def broken(key, member):
        raise ConnectionError("redis went away")

    monkeypatch.setattr(redis, "zrem", broken)
    assert [_allowed(), _allowed(), _allowed()] == [True, True, False]
