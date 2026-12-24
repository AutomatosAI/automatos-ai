"""A Knowledge Graph store in memory, for tests of several workers over one stored graph.

``open_store`` stands in for the store under ``DbWorkspaceClient`` (tests/helpers_prd299_w4_graph.py) and for the
heartbeat a build writes; every document exists but the ones in its ``gone``; ``write`` stores a graph as another worker would; ``nodes_in`` and ``links_in`` read the
stored graph back. Every ``GraphifyService()`` a test makes is a worker of its own.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, Set, Tuple

from tests.helpers_prd299_w4_graph import Store, stand_in_for_the_store
from tests.helpers_shopify_sync import silence_graph_primitive

GRAPH = "graph/graph.json"


def open_store(monkeypatch: Any, gone: Collection[int] = ()) -> Store:
    """An empty store every worker of the test reads and writes; no page is drawn. ``gone`` holds the ids of the
    documents that no longer exist, read at each question."""
    import core.graph_storage as graph_storage
    from modules.knowledge import deleted_documents, graph_service

    async def list_dir(self, path="."):
        return {"success": True, "entries": []}

    monkeypatch.setattr(graph_storage.DbWorkspaceClient, "list_dir", list_dir)
    monkeypatch.setattr(graph_service, "to_html", lambda graph, communities, path: Path(path).write_text("<html></html>"))
    monkeypatch.setattr(deleted_documents, "documents_kept", lambda _ws, numbers: {n for n in numbers if n not in gone})
    silence_graph_primitive(monkeypatch)
    return stand_in_for_the_store(monkeypatch, {})


def fact(node_id: str, doc_id: Any, **attrs: Any) -> Dict[str, Any]:
    """A node drawn from the document ``doc_id``."""
    return {"id": node_id, "label": node_id, "source_doc_id": doc_id, "team_access": [], **attrs}


def write(files: Store, ws: str, nodes: Iterable[Dict[str, Any]], links: Iterable[Tuple[str, str, Any]] = ()) -> None:
    """Store a graph of ``nodes`` and ``links`` (source, target, document id) for ``ws``, as another worker would."""
    files[(ws, GRAPH)] = json.dumps({
        "directed": False, "multigraph": False, "graph": {}, "nodes": list(nodes),
        "links": [{"source": a, "target": b, "relation": "uses", "confidence": "EXTRACTED", "_src": a, "_tgt": b, "source_doc_id": doc}
                  for a, b, doc in links]})


def nodes_in(files: Store, ws: str) -> Dict[str, Dict[str, Any]]:
    """The stored graph's nodes, by id."""
    return {node["id"]: node for node in json.loads(files[(ws, GRAPH)])["nodes"]}


def links_in(files: Store, ws: str) -> Set[frozenset]:
    """The pairs the stored graph joins."""
    return {frozenset((link["source"], link["target"])) for link in json.loads(files[(ws, GRAPH)])["links"]}


__all__ = ["GRAPH", "fact", "links_in", "nodes_in", "open_store", "write"]
