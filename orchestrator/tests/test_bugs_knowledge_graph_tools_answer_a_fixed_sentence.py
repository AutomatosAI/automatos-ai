"""The Knowledge Graph's read tools answer a failure in one fixed sentence.

``handle_query_graph``, ``handle_graph_neighbors``, ``handle_graph_communities``, ``handle_graph_impact``,
``handle_graph_stats`` and ``handle_graph_path`` logged a failure, then answered the exception's own text to
the caller. A graph service and a graph store that raise stand in (as tests/test_prd165_s2_graph.py and
tests/test_f155_widget_scopes.py stand them in); no database is read.
"""
from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

DETAIL = "relation workspace_graphs is locked by pid 4411"  # what stays in the log


class _Service:
    async def load_graph(self, workspace_id):
        raise RuntimeError(DETAIL)

    async def get_meta(self, workspace_id):
        raise RuntimeError(DETAIL)


class _Store:
    def __init__(self, workspace_id):
        raise RuntimeError(DETAIL)


@pytest.mark.parametrize("handler, params", [
    ("handle_query_graph", {"question": "Who buys Harbour Blend?"}),
    ("handle_graph_neighbors", {"concept": "Harbour Blend"}),
    ("handle_graph_communities", {}),
    ("handle_graph_impact", {"concept": "Harbour Blend"}),
    ("handle_graph_stats", {}),
    ("handle_graph_path", {"source": "Kiln Bakehouse", "target": "Harbour Blend"}),
])
def test_a_failed_read_answers_one_sentence_without_the_errors_text(monkeypatch, handler, params):
    import core.graph_storage as graph_storage
    from modules.tools.discovery import handlers_graph

    monkeypatch.setattr(handlers_graph, "_get_service", lambda: _Service())
    monkeypatch.setattr(handlers_graph, "_resolve_agent_team", lambda *_a, **_k: None)
    monkeypatch.setattr(graph_storage, "DbWorkspaceClient", _Store)
    out = asyncio.run(getattr(handlers_graph, handler)(None, uuid4(), params))
    assert out == {"success": False, "error": handlers_graph.GRAPH_READ_FAILED}
