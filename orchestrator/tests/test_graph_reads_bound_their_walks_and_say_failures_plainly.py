"""The Knowledge Graph tools bound the numbers they are given and answer a failure in a fixed sentence.

* ``depth``, ``token_budget`` (platform_query_graph) and ``max_depth`` (platform_graph_impact) are read
  as whole numbers from 1 to a named maximum; one that is absent or not a number reads as the default.
* A read that fails answers ``GRAPH_READ_FAILED``; the exception's own text goes to the log only.
* An agent whose team cannot be looked up reads the graph as a room's turn reads it (``ROOM_SCOPE``,
  the room's view), never as an agent no team limits; on a website visitor's turn the key's team lock
  holds. The failed lookup is logged as a warning.

No database: the graph service is a stand-in at its one seam, as the other graph tool tests do.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import networkx as nx
import pytest

from modules.tools.discovery import handlers_graph
from modules.tools.discovery.handlers_graph import (
    GRAPH_READ_FAILED, ROOM_SCOPE, TOKEN_BUDGET_DEFAULT, TOKEN_BUDGET_MAX, WALK_DEPTH_MAX,
)

DETAIL = "relation \"workspace_graphs\" does not exist at db-host-example:5432"


def _graph() -> nx.Graph:
    graph = nx.Graph()
    graph.add_node("cerrado", label="Brazil Cerrado")
    graph.add_node("harbour", label="Harbour Blend")
    graph.add_edge("cerrado", "harbour", relation="part_of")
    return graph


@pytest.fixture
def walked(monkeypatch):
    """A graph service that records the depth and budget each walk was given."""
    seen: dict = {}

    async def _load(workspace_id):
        return _graph()

    async def _score(graph, terms):
        return [{"id": "cerrado"}]

    async def _bfs(graph, start, depth):
        seen["depth"] = depth
        return {"nodes": {start}, "edges": []}

    async def _text(graph, nodes, edges, budget):
        seen["budget"] = budget
        return "Brazil Cerrado"

    def _impact(graph, start, max_depth):
        seen["max_depth"] = max_depth
        return {}

    service = NS(load_graph=_load, score_nodes=_score, bfs=_bfs, subgraph_to_text=_text)
    monkeypatch.setattr(handlers_graph, "_get_service", lambda: service)
    monkeypatch.setattr(handlers_graph, "_get_filtered_graph", lambda whole, team: whole)
    monkeypatch.setattr(handlers_graph, "_impact_depth_groups", _impact)
    return seen


def _query(params):
    return asyncio.run(handlers_graph.handle_query_graph(None, uuid4(), {"question": "cerrado", **params}))


def test_a_query_with_no_number_for_depth_walks_the_default_depth(walked):
    assert _query({"depth": "deep", "token_budget": "lots"})["success"] is True
    assert (walked["depth"], walked["budget"]) == (handlers_graph.QUERY_DEPTH_DEFAULT, TOKEN_BUDGET_DEFAULT)


def test_a_query_walks_no_deeper_and_answers_no_longer_than_the_maximum(walked):
    assert _query({"depth": 10 ** 6, "token_budget": 10 ** 9})["success"] is True
    assert (walked["depth"], walked["budget"]) == (WALK_DEPTH_MAX, TOKEN_BUDGET_MAX)


def test_an_impact_walk_is_bounded_to_the_maximum_depth(walked):
    for asked, walked_to in ((10 ** 6, WALK_DEPTH_MAX), ("far", handlers_graph.IMPACT_DEPTH_DEFAULT), (-3, 1)):
        params = {"concept": "Brazil Cerrado", "max_depth": asked}
        assert asyncio.run(handlers_graph.handle_graph_impact(None, uuid4(), params))["success"] is True
        assert walked["max_depth"] == walked_to


@pytest.fixture
def broken(monkeypatch):
    """A graph store that fails on every read."""
    async def _fail(*_args, **_kwargs):
        raise RuntimeError(DETAIL)

    class _Store:
        def __init__(self, workspace_id):
            pass

        read_file = staticmethod(_fail)

    monkeypatch.setattr(handlers_graph, "_get_service", lambda: NS(load_graph=_fail, get_meta=_fail))
    monkeypatch.setattr("core.graph_storage.DbWorkspaceClient", _Store)


@pytest.mark.parametrize("handler, params", [
    (handlers_graph.handle_query_graph, {"question": "cerrado"}),
    (handlers_graph.handle_graph_neighbors, {"concept": "Brazil Cerrado"}),
    (handlers_graph.handle_graph_communities, {}),
    (handlers_graph.handle_graph_impact, {"concept": "Brazil Cerrado"}),
    (handlers_graph.handle_graph_stats, {}),
    (handlers_graph.handle_graph_path, {"source": "Brazil Cerrado", "target": "Harbour Blend"}),
])
def test_a_failed_graph_read_answers_a_fixed_sentence(broken, caplog, handler, params):
    with caplog.at_level(logging.ERROR, logger=handlers_graph.__name__):
        out = asyncio.run(handler(None, uuid4(), params))
    assert out == {"success": False, "error": GRAPH_READ_FAILED}
    assert DETAIL in caplog.text


def test_an_agent_whose_team_cannot_be_read_reads_the_rooms_view_and_it_is_logged(caplog):
    db = MagicMock()
    db.query.side_effect = RuntimeError(DETAIL)
    with caplog.at_level(logging.WARNING, logger=handlers_graph.__name__):
        assert handlers_graph._resolve_agent_team(db, 7) == ROOM_SCOPE
    assert any(r.levelno == logging.WARNING and "agent_id=7" in r.getMessage() for r in caplog.records)


def test_the_rooms_scope_shows_nothing_a_team_limits_or_no_document_names():
    graph = nx.Graph()
    graph.add_node("roster", label="Roster", source_file="platform://roster")
    graph.add_node("margins", label="Margins", source_file="platform://schema", team_access=["finance"])
    graph.add_node("older", label="An older build's node")
    graph.add_edge("roster", "margins", source_file="platform://schema")

    assert sorted(handlers_graph._get_filtered_graph(graph, ROOM_SCOPE).nodes) == ["roster"]
    assert sorted(handlers_graph._get_filtered_graph(graph, None).nodes) == ["margins", "older", "roster"]


def test_a_visitor_key_keeps_its_team_lock_when_the_agents_team_cannot_be_read():
    from core.security.surface import WIDGET, turn_surface

    db = MagicMock()
    db.query.side_effect = RuntimeError(DETAIL)
    with turn_surface(WIDGET, ("chat", "documents:read"), "Franchise-A"):
        assert handlers_graph._resolve_agent_team(db, 7) == "franchise-a"
