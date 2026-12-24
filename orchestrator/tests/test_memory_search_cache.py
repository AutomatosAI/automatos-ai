"""Cached long-term searches: a memory added, changed or deleted in one API worker shows in the next
recall of every worker.

Two memory services, each as its own worker would build it, share one vector store and one Redis (both in
memory). The real durable store, service and cache run; nothing real is dialled.
"""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest

from evals.memory_pipeline import offline_service
from modules.memory import search_cache

WS = str(uuid.uuid4())
OTHER_WS = str(uuid.uuid4())
TEA = "likes green tea in the morning"


class _Redis:
    """The Redis calls the cache makes, over a dict; ``down`` makes each of them fail."""

    def __init__(self) -> None:
        self.values: dict = {}
        self.down = False

    def get_redis(self):
        if self.down:
            raise ConnectionError("redis is down")
        return self

    def get(self, key):
        return self.values.get(key)

    def mget(self, keys):
        return [self.values.get(key) for key in keys]

    def set(self, key, value, ex=None, nx=False):
        if not (nx and key in self.values):
            self.values[key] = value

    def setex(self, key, ttl, value):
        self.values[key] = value

    def cached_searches(self) -> list:
        return [key for key in self.values if key.startswith("mem:cache:")]


@pytest.fixture
def workers(monkeypatch):
    """Two workers, and the Redis they share."""
    redis = _Redis()
    monkeypatch.setattr("core.redis.client.get_redis_client", lambda: redis)
    one, two = offline_service(), offline_service()
    two._durable._client = one._durable._client
    one._redis_client_getter = two._redis_client_getter = lambda: redis
    return one, two, redis


def _recalled(service, query=TEA, workspace=WS, **kwargs) -> list:
    return [row["memory"] for row in asyncio.run(service.search_long_term(workspace, query, **kwargs))]


def _kept(service, text, workspace=WS, **kwargs) -> str:
    return asyncio.run(service.store_long_term(workspace, text, **kwargs))["id"]


def _count_searches(monkeypatch, service) -> list:
    asked, search = [], service._durable.search

    async def counted(*args, **kwargs):
        asked.append(args)
        return await search(*args, **kwargs)

    monkeypatch.setattr(service._durable, "search", counted)
    return asked


def test_the_same_search_again_is_answered_from_the_cache_in_any_worker(workers, monkeypatch):
    one, two, _ = workers
    _kept(one, TEA)
    assert _recalled(one) == [TEA]
    asked = _count_searches(monkeypatch, two)
    assert _recalled(two) == [TEA] and asked == []


def test_a_memory_deleted_in_one_worker_is_not_recalled_by_the_other(workers):
    one, two, _ = workers
    memory_id = _kept(one, TEA)
    assert _recalled(two) == [TEA]
    assert asyncio.run(one.delete_memory(memory_id, workspace_id=WS)) is True
    assert _recalled(two) == []


def test_a_memory_added_in_one_worker_is_recalled_by_the_other(workers):
    one, two, _ = workers
    assert _recalled(two) == []
    _kept(one, TEA)
    assert _recalled(two) == [TEA]


@pytest.mark.parametrize("erase", [
    lambda store, ids: store.delete_in_workspace(ids[0], WS),
    lambda store, ids: store.erase_workspace(WS),
    lambda store, ids: store.erase_subject(WS, "user:9"),
    lambda store, ids: store.erase_namespace(f"mem:{WS}"),
    lambda store, ids: store.retire(f"mem:{WS}", [{"id": ids[0], "namespace": f"mem:{WS}", "metadata": {}}], "the-new-one"),
], ids=["by id", "the workspace", "the person", "the namespace", "replaced"])
def test_every_way_a_memory_goes_ends_its_recall(workers, erase):
    one, two, _ = workers
    memory_id = _kept(one, TEA, subject_id="user:9")
    assert _recalled(two) == [TEA]
    asyncio.run(erase(one._durable, [memory_id]))
    assert _recalled(two) == []


def test_an_answer_found_while_a_memory_was_deleted_is_not_kept_for_the_next_search(workers, monkeypatch):
    """The search read the store, then the delete landed, then the search put its answer in the cache."""
    one, two, _ = workers
    memory_id = _kept(one, TEA)
    search = two._durable.search

    async def slow(*args, **kwargs):
        found = await search(*args, **kwargs)
        await one.delete_memory(memory_id, workspace_id=WS)
        return found

    monkeypatch.setattr(two._durable, "search", slow)
    assert _recalled(two) == [TEA]
    monkeypatch.setattr(two._durable, "search", search)
    assert _recalled(two) == []


def test_a_write_that_failed_still_ends_the_cached_answers(workers, monkeypatch):
    """A write that timed out may have landed."""
    one, two, _ = workers
    _kept(one, TEA)
    assert _recalled(two) == [TEA]
    asked = _count_searches(monkeypatch, two)

    async def lost(*args, **kwargs):
        raise ConnectionError("the store did not answer")

    monkeypatch.setattr(one._durable._client, "upsert", lost)
    asyncio.run(one.store_long_term(WS, "prefers trains"))
    assert _recalled(two) == [TEA] and len(asked) == 1


def test_another_workspaces_write_leaves_the_cached_answers(workers, monkeypatch):
    one, two, _ = workers
    _kept(one, TEA)
    assert _recalled(two) == [TEA]
    asked = _count_searches(monkeypatch, two)
    _kept(one, "a fact of the other workspace", workspace=OTHER_WS)
    assert _recalled(two) == [TEA] and asked == []


def test_a_turns_daily_log_and_transcript_leave_the_cached_answers(workers, monkeypatch):
    """Every chat turn writes them, and no cached search reads them."""
    one, two, _ = workers
    _kept(one, TEA)
    assert _recalled(two) == [TEA]
    asked = _count_searches(monkeypatch, two)
    asyncio.run(one.store_daily_log(WS, "[09:10] talked about tea"))
    asyncio.run(one._durable.add([{"role": "user", "content": "User: tea?"}], f"mem:{WS}:l2", workspace_id=WS))
    assert _recalled(two) == [TEA] and asked == []


def test_a_search_for_more_is_not_answered_by_one_for_fewer(workers):
    one, _, _ = workers
    for flavour in ("green", "black", "white"):
        _kept(one, f"{flavour} tea")
    assert len(_recalled(one, "tea", limit=1)) == 1
    assert len(_recalled(one, "tea", limit=3)) == 3


def test_with_redis_down_every_search_asks_the_store(workers):
    one, two, redis = workers
    memory_id = _kept(one, TEA)
    redis.down = True
    assert _recalled(two) == [TEA]
    assert asyncio.run(one.delete_memory(memory_id, workspace_id=WS)) is True
    assert _recalled(two) == []


def test_a_cached_answer_does_not_outlive_the_workspaces_version(workers):
    one, _, redis = workers
    _kept(one, TEA)
    assert _recalled(one) == [TEA]
    [key] = redis.cached_searches()
    stale = json.loads(redis.values[key])
    redis.values[key] = json.dumps({**stale, "rows": [{"id": "gone", "memory": "a deleted memory"}]})
    del redis.values[search_cache.version_key(WS)]  # Redis dropped it
    assert _recalled(one) == [TEA]


def test_a_cached_answer_in_another_shape_is_a_miss(workers):
    """The bare list of rows an older build kept under the same key."""
    one, _, redis = workers
    _kept(one, TEA)
    _recalled(one)
    [key] = redis.cached_searches()
    redis.values[key] = json.dumps([{"id": "old", "memory": "an older build's answer"}])
    assert _recalled(one) == [TEA]
