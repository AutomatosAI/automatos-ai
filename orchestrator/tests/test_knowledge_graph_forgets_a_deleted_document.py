"""A deleted document leaves the Knowledge Graph: what only it said comes out, without a model call or a full build.

The store is a dict (tests/helpers_stored_graph.py); the ``GraphifyService()`` stands for one worker.
"""
from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from modules.knowledge import graph_turns
from modules.knowledge.graph_service import GraphifyService
from tests.helpers_stored_graph import GRAPH, fact, links_in, nodes_in, open_store, write

WS = str(uuid.uuid4())


@pytest.fixture
def gone():
    """The ids of the documents that no longer exist."""
    return set()


@pytest.fixture
def store(monkeypatch, gone):
    files = open_store(monkeypatch, gone)
    write(files, WS, [fact("blend", 7), fact("price", 7), fact("cafe", 8)], [("blend", "price", 7), ("cafe", "blend", 8)])
    return files


@pytest.fixture
def worker(monkeypatch):
    """A worker whose full build and model calls are stood in for, and which finds no document to read."""
    service = GraphifyService()
    monkeypatch.setattr(service, "_build_graph_unlocked", AsyncMock())
    monkeypatch.setattr(service, "_collect_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(service, "_extract_all", AsyncMock(return_value=[]))
    return service


def _document(doc_id):
    return {"type": "document", "id": doc_id, "path": f"{doc_id}.md", "text": "words", "team_access": []}


def _said(doc_id, *node_ids):
    """What the model drew from the document ``doc_id``."""
    return {"source_doc_id": doc_id, "nodes": [fact(n, doc_id) for n in node_ids], "edges": [], "hyperedges": []}


def _forget(worker, *document_ids, changed=()):
    """Delete the documents, then run the update they wait for without its wait."""
    async def run():
        for document_id in document_ids:
            worker.forget_document(WS, document_id)
        worker.schedule_incremental_update(WS, list(changed))
        worker._debounce_handles[WS].cancel()
        await worker._debounced_rebuild(WS)

    asyncio.run(run())


def test_what_only_the_deleted_document_said_comes_out_and_other_documents_facts_stay(store, worker):
    _forget(worker, 7)
    assert set(nodes_in(store, WS)) == {"blend", "cafe"}  # document 8 still speaks of the blend
    assert links_in(store, WS) == {frozenset(("cafe", "blend"))}
    worker._extract_all.assert_not_awaited()
    worker._build_graph_unlocked.assert_not_awaited()


def test_deleting_every_document_leaves_an_empty_graph(store, worker):
    _forget(worker, 7, 8)  # at once: the blend was kept only by the edge document 8 drew to it
    assert nodes_in(store, WS) == {} and links_in(store, WS) == set()


def test_a_node_kept_for_another_documents_edge_goes_when_that_document_is_deleted_later(store, worker, gone):
    gone.add(7)
    _forget(worker, 7)
    assert "blend" in nodes_in(store, WS)
    gone.add(8)
    _forget(worker, 8)
    assert nodes_in(store, WS) == {}


def test_a_node_kept_for_another_documents_edge_goes_when_that_document_no_longer_says_so(store, worker, gone):
    gone.add(7)
    _forget(worker, 7)
    worker._collect_sources.return_value = [_document(8)]
    worker._extract_all.return_value = [_said(8, "cafe")]
    _forget(worker, changed=[{"type": "document", "id": 8}])
    assert set(nodes_in(store, WS)) == {"cafe"}


def test_a_node_left_alone_stays_while_its_document_is_there(store, worker, gone):
    write(store, WS, [fact("blend", 9), fact("cafe", 8), fact("roster", None)],
          [("cafe", "blend", 8), ("cafe", "roster", 8)])
    gone.add(8)
    _forget(worker, 8)
    assert set(nodes_in(store, WS)) == {"blend", "roster"}


def test_a_document_deleted_while_the_model_read_it_is_not_added_again(store, worker, gone):
    worker._collect_sources.return_value = [_document(7), _document(9)]

    async def read(_workspace_id, _sources):
        gone.add(7)
        return [_said(7, "price", "offer"), _said(9, "hours")]

    worker._extract_all = read
    _forget(worker, changed=[{"type": "document", "id": 7}, {"type": "document", "id": 9}])
    assert set(nodes_in(store, WS)) == {"blend", "cafe", "hours"}


@pytest.mark.parametrize("deleted, left", [((7,), {"hours"}), ((7, 9), None)])
def test_a_full_build_leaves_out_what_was_deleted_while_the_model_read_it(store, monkeypatch, gone, deleted, left):
    del store[(WS, GRAPH)]
    service = GraphifyService()

    async def read(_workspace_id, _sources):
        gone.update(deleted)
        return [_said(7, "price"), _said(9, "hours")]

    monkeypatch.setattr("modules.knowledge.community_reports.generate_community_reports", AsyncMock(return_value={}))
    monkeypatch.setattr(service, "_collect_sources", AsyncMock(return_value=[_document(7), _document(9)]))
    monkeypatch.setattr(service, "_extract_all", read)
    asyncio.run(service._build_graph_unlocked(WS))
    assert (set(nodes_in(store, WS)) if (WS, GRAPH) in store else None) == left


def test_a_deletion_with_no_graph_yet_looks_again_once_the_first_build_is_stored(store, worker, monkeypatch):
    first_graph = store.pop((WS, GRAPH))

    @asynccontextmanager
    async def after_the_other_workers_build(_workspace_id):
        store[(WS, GRAPH)] = first_graph
        yield

    monkeypatch.setattr(graph_turns, "turn_to_change", after_the_other_workers_build)
    _forget(worker, 7)
    assert set(nodes_in(store, WS)) == {"blend", "cafe"}


def test_a_script_forgets_several_documents_before_it_ends(store, worker):
    asyncio.run(worker.forget_documents_now(WS, [7, 8]))
    assert nodes_in(store, WS) == {} and worker._debounce_handles == {}


def test_a_script_that_deleted_nothing_changes_nothing(store, worker):
    before = dict(store)
    asyncio.run(worker.forget_documents_now(WS, []))
    assert store == before


def test_a_deleted_document_goes_even_when_the_document_changed_beside_it_cannot_be_read(store, worker):
    worker._collect_sources.return_value = [_document(9)]
    _forget(worker, 7, changed=[{"type": "document", "id": 9}])
    worker._extract_all.assert_awaited_once()
    assert "price" not in nodes_in(store, WS)


def test_a_document_the_graph_learned_nothing_from_changes_nothing(store, worker):
    before = dict(store)
    _forget(worker, 12)
    assert store == before


def test_with_no_graph_a_deleted_document_builds_none(store, worker):
    del store[(WS, GRAPH)]
    _forget(worker, 7)
    assert (WS, GRAPH) not in store
    worker._build_graph_unlocked.assert_not_awaited()
