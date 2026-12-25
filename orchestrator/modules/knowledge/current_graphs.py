"""The Knowledge Graphs one API worker holds in memory, each used only while it is still the stored one.

Several workers serve one workspace, and any of them (or a service object of its own, as the Shopify sync makes) may
write or delete its graph. Parsing a graph is slow, so a worker keeps the ones it read; before it uses one it reads
the stored row's ``updated_at``, one keyed lookup, and compares it with the time its copy was stored at:

- the same: the copy is used;
- another: the graph is read and parsed again;
- no row: there is no graph, whatever this worker holds. Nothing remembers that answer, so a graph another worker
  builds a moment later is seen by the next read.

The time is read before the graph itself. When a write lands between the two reads, the copy carries the older time
and the next read takes the graph again, never the other way round.

A graph handed out by ``current`` is shared by every reader in the worker: it is never changed. A build or an import
that adds to a graph takes ``copy_to_change``.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from typing import Any, Dict, NamedTuple, Optional

import networkx as nx
from cachetools import LRUCache
from sqlalchemy import text

from core.database.database import get_db_session
from core.graph_storage import DbWorkspaceClient

logger = logging.getLogger(__name__)

NOT_FOUND = 404
_STORED_AT = text("SELECT updated_at FROM workspace_graphs WHERE workspace_id = :ws AND path = :path")


class GraphUnreadable(RuntimeError):
    """The stored graph could not be read. It may well exist, so nothing may be written in its place."""


class _Held(NamedTuple):
    stored_at: datetime
    graph: nx.Graph


def _read_stored_at(workspace_id: str, path: str) -> Optional[datetime]:
    with get_db_session() as db:
        return db.execute(_STORED_AT, {"ws": workspace_id, "path": path}).scalar()


async def graph_stored_at(workspace_id: str, path: str) -> Optional[datetime]:
    """When the workspace's graph file at ``path`` was last written, or None when there is none."""
    try:
        return await asyncio.to_thread(_read_stored_at, workspace_id, path)
    except Exception as exc:
        raise GraphUnreadable("The Knowledge Graph's store could not be read.") from exc


def normalize_node_link_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize graph JSON for NetworkX node_link_graph compatibility.

    Handles: 'links' vs 'edges' key, missing 'source'/'target' on edges
    that only have '_src'/'_tgt'.
    """
    if "links" not in data and "edges" in data:
        data["links"] = data.pop("edges")
    for link in data.get("links", []):
        if "source" not in link and "_src" in link:
            link["source"] = link["_src"]
        if "target" not in link and "_tgt" in link:
            link["target"] = link["_tgt"]
    return data


def _parsed(workspace_id: str, content: str) -> Optional[nx.Graph]:
    """The graph ``content`` holds; None, logged, when it is not JSON."""
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        logger.exception("The stored Knowledge Graph of workspace %s is not JSON", workspace_id)
        return None
    return nx.node_link_graph(normalize_node_link_data(data))


class CurrentGraphs:
    """This worker's copies of the graphs stored at ``path``, at most ``maxsize`` (see the module)."""

    def __init__(self, path: str, maxsize: int) -> None:
        self._path = path
        self._held: LRUCache[str, _Held] = LRUCache(maxsize=maxsize)

    async def current(self, workspace_id: Any) -> Optional[nx.Graph]:
        """The workspace's stored graph, to read and never to change; None when it has none. Raises
        ``GraphUnreadable`` when the store does not answer, and then this worker's copy stays (``last_read``)."""
        ws = str(workspace_id)
        stored_at = await graph_stored_at(ws, self._path)
        held = self._held.get(ws)
        if held is not None and held.stored_at == stored_at:
            return held.graph
        content = None if stored_at is None else await self._content(ws)
        graph = await asyncio.to_thread(_parsed, ws, content) if content else None
        if graph is None:
            self.drop(ws)
            return None
        self._held[ws] = _Held(stored_at, graph)
        logger.info("Knowledge Graph of workspace %s read from the store (%d nodes)", ws, graph.number_of_nodes())
        return graph

    async def copy_to_change(self, workspace_id: Any) -> Optional[nx.Graph]:
        """A copy of the workspace's stored graph for a build or an import to add to; None when it has none.
        Raises as ``current`` does."""
        graph = await self.current(workspace_id)
        return None if graph is None else await asyncio.to_thread(graph.copy)

    def last_read(self, workspace_id: Any) -> Optional[nx.Graph]:
        """The copy this worker holds, unchecked: what a reader falls back to while the store does not answer."""
        held = self._held.get(str(workspace_id))
        return None if held is None else held.graph

    def drop(self, workspace_id: Any) -> None:
        """Let go of this worker's copy."""
        self._held.pop(str(workspace_id), None)

    async def _content(self, workspace_id: str) -> Optional[str]:
        stored = await DbWorkspaceClient(workspace_id).read_file(self._path)
        if stored.get("success"):
            return stored.get("content")
        if stored.get("status_code") == NOT_FOUND:  # deleted since its time was read
            return None
        raise GraphUnreadable("The stored Knowledge Graph could not be read.")


__all__ = ["CurrentGraphs", "GraphUnreadable", "graph_stored_at", "normalize_node_link_data"]
