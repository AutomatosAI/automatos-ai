"""POST /api/memory/consolidate removes the originals it merged.

The handler called ``service.delete_memory(mid)`` without the required
``workspace_id``: the merged memory was stored, then a TypeError gave a 500
and every original stayed — each retry added another merged copy. Agent and
daily memories live under their own namespace, so each original is deleted
under the namespace it was read from. The originals are read by their ids, so
one is found however many newer memories the workspace holds.
"""
from __future__ import annotations

import asyncio
import os
import threading
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from api import memory_stats  # noqa: E402
from evals.memory_pipeline import offline_service  # noqa: E402
from modules.memory.unified_memory_service import UnifiedMemoryService  # noqa: E402

_WS = uuid.uuid4()
_WS_NS = f"mem:{_WS}"
_AGENT_NS = f"mem:{_WS}:agent:7"


def _fake_service() -> MagicMock:
    service = MagicMock()
    service.store_long_term = AsyncMock(return_value={"success": True, "id": "merged"})
    service.delete_memories_scoped = AsyncMock(return_value=True)
    service.read_by_ids = AsyncMock(side_effect=lambda ws, agents, ids: [m for m in _items() if m["id"] in ids])
    return service


def _items():
    return [
        {"id": "a", "memory": "likes tea", "namespace": _WS_NS},
        {"id": "b", "memory": "prefers mornings", "namespace": _AGENT_NS},
        {"id": "c", "memory": "uses metric", "namespace": _AGENT_NS},
    ]


def _consolidate(service, memory_ids, strategy="merge"):
    body = memory_stats.ConsolidateRequest(memory_ids=memory_ids, strategy=strategy)
    ctx = SimpleNamespace(workspace_id=_WS)
    with patch.object(memory_stats, "_get_memory_service", return_value=service), \
         patch.object(memory_stats, "_get_agent_ids", return_value=[7]):
        return asyncio.run(memory_stats.consolidate_memories(body, ctx=ctx, db=MagicMock()))


def test_consolidate_stores_one_merged_memory_and_deletes_every_original():
    service = _fake_service()

    result = _consolidate(service, ["a", "b", "c"])

    assert result["success"] is True
    assert result["deleted_count"] == 3
    service.store_long_term.assert_awaited_once()
    scoped = {call.args[1]: sorted(call.args[0]) for call in service.delete_memories_scoped.await_args_list}
    assert scoped == {_WS_NS: ["a"], _AGENT_NS: ["b", "c"]}
    for call in service.delete_memories_scoped.await_args_list:
        assert call.args[2] == str(_WS)


def test_a_memory_is_found_however_many_newer_ones_there_are():
    """The real service and store, over an in-memory Qdrant."""
    service = offline_service()

    async def scenario():
        old = [(await service.store_long_term(str(_WS), words, agent_id=agent))["id"]
               for words, agent in (("likes tea", None), ("prefers mornings", 7))]
        points = service._durable._client.points
        for point_id in old:
            points[point_id][1]["created_at"] = "2020-01-01T00:00:00+00:00"
        for n in range(2_000):  # newer than both, more than a listing of three scopes ever read
            points[str(uuid.uuid4())] = ([0.0], {"namespace": f"{_WS_NS}:daily", "workspace_id": str(_WS),
                                                 "content": f"turn {n}", "metadata": {},
                                                 "created_at": "2030-01-01T00:00:00+00:00"})
        return old

    old = asyncio.run(scenario())
    result = _consolidate(service, old)

    assert result["success"] is True and result["deleted_count"] == 2
    assert not set(old) & set(service._durable._client.points)


def test_only_the_memories_of_this_workspaces_scopes_are_read_by_id():
    service = offline_service()

    async def scenario():
        mine = (await service.store_long_term(str(_WS), "the workspace's"))["id"]
        others = [(await service.store_long_term(ws, words, agent_id=agent))["id"]
                  for ws, words, agent in ((str(uuid.uuid4()), "another workspace's", None),
                                           (str(_WS), "a deleted agent's", 11))]
        return await service.read_by_ids(str(_WS), [7], [mine, *others, "not-an-id"])

    assert [m["memory"] for m in asyncio.run(scenario())] == ["the workspace's"]


def test_consolidate_counts_only_what_the_store_deleted():
    service = _fake_service()
    service.delete_memories_scoped = AsyncMock(side_effect=lambda ids, ns, ws: ns == _WS_NS)

    result = _consolidate(service, ["a", "b", "c"])

    assert result["deleted_count"] == 1


@pytest.mark.parametrize("not_kept", [
    {"success": False, "error": "the memory store did not answer in time, twice"},
    {"success": False, "skipped": True, "error": "durable memory is off"},
])
def test_no_original_is_deleted_when_the_store_did_not_keep_the_merged_memory(not_kept):
    service = _fake_service()
    service.store_long_term = AsyncMock(return_value=not_kept)

    result = _consolidate(service, ["a", "b", "c"])

    assert result == {"success": False, "error": "Failed to store consolidated memory"}
    service.delete_memories_scoped.assert_not_awaited()


def test_an_original_that_already_is_the_merged_memory_is_kept():
    """Same words, same namespace: the store answers with the id it already has."""
    service = _fake_service()
    service.store_long_term = AsyncMock(return_value={"success": True, "id": "a"})

    result = _consolidate(service, ["a", "b"])

    assert result["deleted_count"] == 1
    service.delete_memories_scoped.assert_awaited_once_with(["b"], _AGENT_NS, str(_WS))


def test_summarise_runs_the_llm_call_off_the_event_loop_thread():
    service = _fake_service()
    seen = {}

    def _create(**kwargs):
        seen["thread"] = threading.current_thread()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="merged"))])

    client = MagicMock()
    client.chat.completions.create.side_effect = _create
    with patch("openai.OpenAI", return_value=client):
        result = _consolidate(service, ["a", "b"], strategy="summarise")

    assert result["success"] is True
    assert seen["thread"] is not threading.main_thread()
    assert service.store_long_term.await_args.kwargs["content"] == "merged"


def _real_service_with_store(store: AsyncMock) -> UnifiedMemoryService:
    service = UnifiedMemoryService.__new__(UnifiedMemoryService)
    service._durable = store
    return service


def test_delete_memories_scoped_refuses_another_workspaces_namespace():
    store = MagicMock()
    store.delete = AsyncMock(return_value=True)
    service = _real_service_with_store(store)

    other = f"mem:{uuid.uuid4()}:agent:7"
    lookalike = f"{_WS_NS}x:agent:7"

    assert asyncio.run(service.delete_memories_scoped(["a"], other, str(_WS))) is False
    assert asyncio.run(service.delete_memories_scoped(["a"], lookalike, str(_WS))) is False
    store.delete.assert_not_awaited()


def test_delete_memories_scoped_deletes_inside_the_workspace():
    store = MagicMock()
    store.delete = AsyncMock(return_value=True)
    service = _real_service_with_store(store)

    assert asyncio.run(service.delete_memories_scoped(["b", "c"], _AGENT_NS, str(_WS))) is True
    store.delete.assert_awaited_once_with(memory_ids=["b", "c"], user_id=_AGENT_NS, workspace_id=str(_WS))
