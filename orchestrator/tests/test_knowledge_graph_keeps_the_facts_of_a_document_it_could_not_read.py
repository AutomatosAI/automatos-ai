"""A document the model could not read keeps the facts the Knowledge Graph already holds from it.

A call that failed used to count as an extraction with nothing in it: an update then took the document's earlier facts
out, and a full build while the model was down stored little more than the list of agents over a good graph. The store
is a dict (tests/helpers_stored_graph.py) and the model's reading of each document is given by the test.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from modules.knowledge import graph_extraction
from modules.knowledge.graph_service import GraphifyService
from modules.knowledge.unread_documents import NoDocumentRead
from tests.helpers_stored_graph import fact, links_in, nodes_in, open_store, write

WS = str(uuid.uuid4())
ROSTER = {"type": "agents", "rows": [{"id": 1, "name": "Scout"}]}


@pytest.fixture
def store(monkeypatch):
    files = open_store(monkeypatch)
    write(files, WS, [fact("blend", 7), fact("price", 7), fact("cafe", 8)], [("blend", "price", 7), ("cafe", "blend", 8)])
    monkeypatch.setattr("core.llm.create_llm_manager", lambda **_kwargs: MagicMock())
    monkeypatch.setattr("modules.knowledge.community_reports.generate_community_reports", AsyncMock(return_value={}))
    return files


def _document(doc_id, path, teams=()):
    return {"type": "document", "id": doc_id, "path": path, "text": "words", "team_access": list(teams)}


def _worker(monkeypatch, sources, readings):
    """A worker whose workspace holds ``sources``; the model reads each path as ``readings`` says, None = it failed."""
    async def read(*, doc_path, **_kwargs):
        return readings[doc_path]

    worker = GraphifyService()
    monkeypatch.setattr(graph_extraction, "extract_from_document", read)
    monkeypatch.setattr(worker, "_collect_sources", AsyncMock(return_value=sources))
    return worker


def _update(worker, doc_id):
    async def run():
        return await worker._incremental_build(WS, await worker.load_graph(WS), [{"type": "document", "id": doc_id}])

    return asyncio.run(run())


NOTHING = {"nodes": [], "edges": [], "hyperedges": []}


def _reading(*node_ids):
    return {"nodes": [{"id": n, "label": n, "file_type": "concept", "source_file": "cafes.md"} for n in node_ids],
            "edges": [], "hyperedges": []}


@pytest.mark.parametrize("call", [
    lambda llm: graph_extraction.extract_from_document("words", "prices.md", WS, llm=llm),
    lambda llm: graph_extraction.extract_from_report("words", "week.md", "Scout", llm=llm),
])
@pytest.mark.parametrize("answer, extraction, calls", [
    ({"side_effect": RuntimeError("no such key")}, None, 1),
    ({"return_value": NS(content="Here is the graph you asked")}, None, 2),  # no line parses: asked once more
    ({"return_value": NS(content='{"kind": "none"}')}, NOTHING, 1),
])
def test_only_an_answer_that_says_so_is_a_text_with_nothing_in_it(monkeypatch, call, answer, extraction, calls):
    monkeypatch.setattr(graph_extraction, "_extraction_timeout", lambda: 5)
    llm = NS(config=NS(max_tokens=2000), generate_response=AsyncMock(**answer))
    assert asyncio.run(call(llm)) == extraction
    assert llm.generate_response.await_count == calls
    assert '{"kind": "none"}' in llm.generate_response.await_args.args[0][1]["content"]


def test_an_update_whose_document_could_not_be_read_changes_nothing(store, monkeypatch):
    before = dict(store)
    meta = _update(_worker(monkeypatch, [_document(7, "prices.md")], {"prices.md": None}), 7)
    assert store == before
    assert meta == {"node_count": 3, "edge_count": 2}


def test_an_update_whose_document_now_holds_nothing_takes_its_earlier_facts_out(store, monkeypatch):
    _update(_worker(monkeypatch, [_document(7, "prices.md")], {"prices.md": NOTHING}), 7)
    assert set(nodes_in(store, WS)) == {"blend", "cafe"}  # document 8 still speaks of the blend
    assert links_in(store, WS) == {frozenset(("cafe", "blend"))}


def test_the_facts_kept_follow_the_documents_teams_as_they_are_now(store, monkeypatch):
    _update(_worker(monkeypatch, [_document(7, "prices.md", ["finance"])], {"prices.md": None}), 7)
    nodes = nodes_in(store, WS)
    assert nodes["blend"]["team_access"] == nodes["price"]["team_access"] == ["finance"]
    assert nodes["cafe"]["team_access"] == []


def test_a_full_build_keeps_the_facts_of_the_one_document_it_could_not_read(store, monkeypatch):
    sources = [_document(7, "prices.md", ["finance"]), _document(8, "cafes.md"), ROSTER]
    worker = _worker(monkeypatch, sources, {"prices.md": None, "cafes.md": _reading("bakery")})
    asyncio.run(worker._build_graph_unlocked(WS))
    nodes = nodes_in(store, WS)
    assert {"blend", "price", "bakery"} <= set(nodes) and "cafe" not in nodes  # document 8 was read again
    assert nodes["price"]["team_access"] == ["finance"]
    assert frozenset(("blend", "price")) in links_in(store, WS)


def test_a_full_build_that_read_no_document_leaves_the_stored_graph(store, monkeypatch):
    before = dict(store)
    worker = _worker(monkeypatch, [_document(7, "prices.md"), _document(8, "cafes.md"), ROSTER],
                     {"prices.md": None, "cafes.md": None})
    with pytest.raises(NoDocumentRead):
        asyncio.run(worker._build_graph_unlocked(WS))
    assert store == before


@pytest.mark.parametrize("documents", [[], [_document(7, "prices.md")]])
def test_a_workspace_whose_documents_hold_nothing_still_gets_its_agents_graph(store, monkeypatch, documents):
    asyncio.run(_worker(monkeypatch, [*documents, ROSTER], {"prices.md": NOTHING})._build_graph_unlocked(WS))
    assert [node["label"] for node in nodes_in(store, WS).values()] == ["Scout"]
