"""Every worker answers from the Knowledge Graph as it is stored now, whichever worker wrote or deleted it.

A worker used to keep the graph it read for as long as it ran: after a rebuild or a delete elsewhere it went on
answering from its old copy, and a merge started from that copy and stored it over the newer graph. The store is a
dict (tests/helpers_stored_graph.py); each ``GraphifyService()`` stands for one worker.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from core.graph_storage import DbWorkspaceClient
from modules.knowledge import current_graphs
from modules.knowledge.current_graphs import GraphUnreadable
from modules.knowledge.graph_service import GraphifyService
from tests.helpers_stored_graph import GRAPH, fact, links_in, nodes_in, open_store, write

WS = str(uuid.uuid4())


@pytest.fixture
def store(monkeypatch):
    return open_store(monkeypatch)


def _loaded(worker):
    graph = asyncio.run(worker.load_graph(WS))
    return None if graph is None else set(graph.nodes)


def _sent(*node_ids):
    return {"nodes": [fact(n, 9) for n in node_ids], "links": []}


def _store_goes_down(monkeypatch):
    async def down(workspace_id, path):
        raise GraphUnreadable("the store does not answer")

    monkeypatch.setattr(current_graphs, "graph_stored_at", down)


def test_a_worker_sees_what_another_wrote_and_that_another_deleted_it(store):
    worker = GraphifyService()
    assert _loaded(worker) is None
    write(store, WS, [fact("old", 1)])
    assert _loaded(worker) == {"old"}  # the "no graph" before is not remembered
    write(store, WS, [fact("new", 1)])
    assert _loaded(worker) == {"new"}
    del store[(WS, GRAPH)]
    assert _loaded(worker) is None


def test_a_graph_that_did_not_change_is_parsed_once(store):
    write(store, WS, [fact("a", 1)])
    worker = GraphifyService()

    async def twice():
        return await worker.load_graph(WS), await worker.load_graph(WS)

    first, second = asyncio.run(twice())
    assert first is second


def test_an_import_adds_to_the_graph_as_it_is_stored_and_leaves_the_readers_copy_alone(store):
    write(store, WS, [fact("old", 1)])
    worker = GraphifyService()
    shared = asyncio.run(worker.load_graph(WS))
    write(store, WS, [fact("old", 1), fact("added-elsewhere", 2)])
    asyncio.run(worker.import_graph(WS, _sent("imported"), merge=True))
    assert set(nodes_in(store, WS)) == {"old", "added-elsewhere", "imported"}
    assert set(shared.nodes) == {"old"}
    assert _loaded(worker) == {"old", "added-elsewhere", "imported"}


def test_while_the_store_does_not_answer_readers_keep_their_copy_and_a_merge_is_refused(store, monkeypatch):
    write(store, WS, [fact("a", 1)])
    worker = GraphifyService()
    assert _loaded(worker) == {"a"}
    before = dict(store)
    _store_goes_down(monkeypatch)
    assert _loaded(worker) == {"a"}
    assert _loaded(GraphifyService()) is None
    with pytest.raises(GraphUnreadable):
        asyncio.run(worker.import_graph(WS, _sent("b"), merge=True))
    assert store == before


def test_a_changed_graph_that_cannot_be_read_leaves_the_worker_the_copy_it_had(store, monkeypatch):
    write(store, WS, [fact("old", 1)])
    worker = GraphifyService()
    assert _loaded(worker) == {"old"}
    write(store, WS, [fact("new", 1)])

    async def refused(self, path):
        return {"success": False, "error": "connection refused"}

    with monkeypatch.context() as down:
        down.setattr(DbWorkspaceClient, "read_file", refused)
        assert _loaded(worker) == {"old"}
    assert _loaded(worker) == {"new"}


def _update(worker, monkeypatch, meanwhile):
    """An incremental build of document 7, during whose extraction ``meanwhile`` happens in another worker."""
    async def extract(workspace_id, sources):
        meanwhile()
        return [{"source_doc_id": 7, "nodes": [fact("fresh", 7)], "edges": [], "hyperedges": []}]

    source = {"type": "document", "id": 7, "path": "prices.md", "text": "prices", "team_access": []}
    monkeypatch.setattr(worker, "_collect_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(worker, "_extract_all", extract)

    async def run():
        started_from = await worker.load_graph(WS)
        return await worker._incremental_build(WS, started_from, [{"type": "document", "id": 7}])

    return asyncio.run(run())


def test_an_update_keeps_what_another_worker_stored_while_it_read_its_documents(store, monkeypatch):
    write(store, WS, [fact("a", 1), fact("b", 1)], [("a", "b", 1)])
    _update(GraphifyService(), monkeypatch,
            lambda: write(store, WS, [fact("a", 1), fact("b", 1), fact("elsewhere", 2)], [("a", "b", 1)]))
    assert set(nodes_in(store, WS)) == {"a", "b", "elsewhere", "fresh"}
    assert links_in(store, WS) == {frozenset(("a", "b"))}


def test_an_update_does_not_bring_back_a_graph_deleted_while_it_ran(store, monkeypatch):
    write(store, WS, [fact("a", 1)])
    _update(GraphifyService(), monkeypatch, lambda: store.pop((WS, GRAPH)))
    assert (WS, GRAPH) not in store


@pytest.mark.parametrize("pending, builds", [
    ([{"type": "roster", "id": 3, "path": "Scout"}], 0),
    ([{"type": "db_schema", "id": 4, "path": "Shop"}], 0),
    ([{"type": "deleted_document", "id": 7}], 0),
    ([{"type": "document", "id": 7}], 1),
    ([{"type": "roster", "id": 3}, {"type": "document", "id": 7}], 1),
])
def test_with_no_graph_only_something_to_read_starts_a_full_build(store, monkeypatch, pending, builds):
    worker = GraphifyService()
    build = AsyncMock()
    monkeypatch.setattr(worker, "_build_graph_unlocked", build)
    worker._pending_sources[WS] = pending
    asyncio.run(worker._debounced_rebuild(WS))
    assert build.await_count == builds


def test_a_store_that_does_not_answer_is_not_taken_for_no_graph(store, monkeypatch):
    worker = GraphifyService()
    build = AsyncMock()
    monkeypatch.setattr(worker, "_build_graph_unlocked", build)
    worker._pending_sources[WS] = [{"type": "document", "id": 7}]
    _store_goes_down(monkeypatch)
    asyncio.run(worker._debounced_rebuild(WS))
    build.assert_not_awaited()


def test_the_time_is_one_read_of_the_workspaces_own_graph_row(monkeypatch):
    asked = []
    stored_at = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)

    class _Session:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def execute(self, statement, params):
            asked.append((str(statement), params))
            return self

        def scalar(self):
            return stored_at

    monkeypatch.setattr(current_graphs, "get_db_session", _Session)
    assert asyncio.run(current_graphs.graph_stored_at(WS, GRAPH)) == stored_at
    assert asked == [("SELECT updated_at FROM workspace_graphs WHERE workspace_id = :ws AND path = :path",
                      {"ws": WS, "path": GRAPH})]


def test_a_failed_read_of_the_time_is_said_to_be_one(monkeypatch):
    def refused():
        raise ConnectionError("refused")

    monkeypatch.setattr(current_graphs, "get_db_session", refused)
    with pytest.raises(GraphUnreadable):
        asyncio.run(current_graphs.graph_stored_at(WS, GRAPH))


def test_an_import_keeps_the_titles_the_model_wrote(store):
    communities = (WS, "graph/communities.json")
    write(store, WS, [fact("a", 1), fact("b", 1)], [("a", "b", 1)])
    store[communities] = json.dumps([{"community_id": 4, "member_count": 2, "members": ["a", "b"],
                                      "title": "Suppliers", "summary": "Who sells to us", "rank": 0}])
    asyncio.run(GraphifyService().import_graph(WS, _sent("c"), merge=True))
    [kept] = [c for c in json.loads(store[communities]) if "a" in c["members"]]
    assert (kept["title"], kept["summary"], "edited" in kept) == ("Suppliers", "Who sells to us", False)
