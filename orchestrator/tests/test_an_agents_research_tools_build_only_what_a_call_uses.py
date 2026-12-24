"""An agent's research tools build the document search and the code search only when a call
needs them, and both names of the document search answer alike.

They were built with the tools, for every turn that held them. Ranking the symbols found
read every relationship of the project; it reads those between the symbols found.

Pure tests: services and sessions are fakes. No database, no model.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

import modules.agents.services.agent_platform_tools as platform_tools

WS = "00000000-0000-0000-0000-0000000000a1"
PASSAGE = {"content": "We open at nine.", "source_file": "tmp8x.md", "similarity": 0.8,
           "metadata": {"external_file_id": "12"}}


@pytest.fixture
def built(monkeypatch):
    """The names of the services built, in order; each is a stand-in."""
    names = []

    def service(name):
        def build(*_args):
            names.append(name)
            return MagicMock(retrieve_context=AsyncMock(return_value=NS(chunks=[dict(PASSAGE)])))
        return build

    monkeypatch.setattr(platform_tools, "RAGService", service("documents"))
    monkeypatch.setattr(platform_tools, "CodeGraphService", service("code"))
    return names


def _db(document_rows=()):
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = NS(workspace_id=WS, team=None)
    db.execute.return_value.fetchall.return_value = list(document_rows)
    return db


def test_the_tools_alone_build_neither_service(built):
    tools = platform_tools.AgentPlatformTools(_db())
    tools.get_available_tools()
    assert built == []


def test_a_document_search_builds_the_document_service_once(built):
    tools = platform_tools.AgentPlatformTools(_db())
    for _ in range(2):
        asyncio.run(tools.execute_tool("semantic_search", {"query": "opening hours"}, 5))
    assert built == ["documents"]


def test_both_names_of_the_search_give_the_same_result_and_one_notes_the_payoff(built, monkeypatch):
    noted = []
    monkeypatch.setattr("services.onboarding_state.note_payoff", lambda workspace_id, why: noted.append(workspace_id))
    tools = platform_tools.AgentPlatformTools(_db([(12, "hours.md", "/uploads/hours.md", None)]))

    semantic = asyncio.run(tools.execute_tool("semantic_search", {"query": "opening hours"}, 5))
    assert noted == []
    knowledge = asyncio.run(tools.execute_tool("search_knowledge", {"query": "opening hours"}, 5))
    assert noted == [WS]

    assert semantic["success"] is knowledge["success"] is True
    assert semantic["results"] == knowledge["results"]
    assert "hours.md" in str(knowledge["results"]) and "tmp8x.md" not in str(knowledge["results"])


def test_each_passage_says_its_place_in_the_searchs_order(built):
    tools = platform_tools.AgentPlatformTools(_db())
    best, next_best = {**PASSAGE, "similarity": 0.51}, {**PASSAGE, "similarity": 0.93, "metadata": None}
    tools.rag_service.retrieve_context.return_value = NS(chunks=[best, next_best])

    found = asyncio.run(tools.execute_tool("semantic_search", {"query": "opening hours"}, 5))["results"]

    assert [(passage["similarity"], passage["metadata"]["search_place"]) for passage in found] == [(0.51, 0), (0.93, 1)]
    assert found[0]["metadata"]["external_file_id"] == "12"
    assert "search_place" not in best["metadata"]


def test_the_documents_names_are_read_for_the_agents_workspace(built):
    db = _db()
    asyncio.run(platform_tools.AgentPlatformTools(db).execute_tool("search_knowledge", {"query": "hours"}, 5))
    [(statement, params)] = [call.args for call in db.execute.call_args_list]
    assert "workspace_id = CAST(:workspace_id AS uuid)" in str(statement)
    assert params == {"ids": [12], "workspace_id": WS}


class _CodeMap:
    """A session holding one project; keeps the relationship reads."""

    def __init__(self, relationships):
        self.relationships, self.reads = relationships, []

    def execute(self, statement, params):
        if "codegraph_relationships" not in str(statement):
            return NS(fetchone=lambda: NS(id=3))
        self.reads.append(params)
        return NS(fetchall=lambda: self.relationships)


def _ranked(session, symbols):
    return platform_tools.AgentPlatformTools(session)._by_importance(symbols, "shop", WS)


def test_ranking_reads_only_the_relationships_between_the_symbols_found():
    session = _CodeMap([NS(from_symbol_id=1, to_symbol_id=2, relationship_type="calls")])
    symbols = [{"id": 1, "name": "caller", "signature": "caller()"}, {"id": 2, "name": "called", "signature": "called()"}]
    assert [symbol["name"] for symbol in _ranked(session, symbols)] == ["called", "caller"]
    assert session.reads == [{"pid": 3, "ids": [1, 2]}]
    assert "ANY(:ids)" in str(platform_tools._RELATIONSHIPS_BETWEEN_SQL)


def test_symbols_without_an_id_read_no_relationships():
    session = _CodeMap([])
    assert [symbol["name"] for symbol in _ranked(session, [{"name": "found"}])] == ["found"]
    assert session.reads == []


def test_a_failed_ranking_keeps_the_order_they_were_found_in():
    session = MagicMock()
    session.execute.side_effect = RuntimeError("the database is away")
    symbols = [{"id": 1, "name": "first"}, {"id": 2, "name": "second"}]
    assert _ranked(session, symbols) == symbols
