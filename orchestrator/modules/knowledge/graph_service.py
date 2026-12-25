"""
GraphifyService — Knowledge-graph build, cache, and export
===========================================================

Single point of contact for graphify, with leiden_partition.py (its Leiden calls,
PRD-262 US-027): other modules import from here, so graphify changes stay here.

Pipeline:
  collect sources → extract → merge → build_from_json →
  cluster → god_nodes → surprising_connections → export →
  snapshot + diff → build report → prune history

Exports to workspace files under ``/graph/``:
  - graph.json   — NetworkX node_link_data
  - meta.json    — summary stats
  - communities.json — community labels + members
  - graph.html   — interactive vis.js visualization (US-011)
  - latest_diff.json — diff against previous build (US-010)
  - history/{date}_graph.json — daily snapshots (max 30)
  - reports/{date}_build.md  — human-readable build report

Source: PRD-126 US-001, US-010, US-011
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from datetime import date
from functools import partial
from typing import Any, Collection, Dict, List, Optional, Set

import networkx as nx

# ---------------------------------------------------------------------------
# graphify imports — ALL graphify usage funnelled through this module
# ---------------------------------------------------------------------------
from graphify.analyze import god_nodes, graph_diff, surprising_connections
from graphify.build import build_from_json
from graphify.cluster import score_all
from graphify.export import to_html, to_json
from graphify.serve import (
    _bfs,
    _dfs,
    _load_graph,
    _score_nodes,
    _subgraph_to_text,
)

from config import config
from core.graph_storage import DbWorkspaceClient
from core.llm.manager import get_system_setting
from core.utils.background_tasks import on_the_event_loop
from modules.knowledge.community_labels import with_carried_labels
from modules.knowledge.current_graphs import CurrentGraphs, GraphUnreadable, normalize_node_link_data
from modules.knowledge.deleted_documents import documents_gone, drop_abandoned_nodes, without_documents
from modules.knowledge.graph_direction import edge_payload, oriented_pairs
from modules.knowledge.graph_provenance import SOURCE_DOC_ATTR, forget_documents, prune_document_facts, stamp_source_document
from modules.knowledge.graph_turns import in_its_turn
from modules.knowledge.leiden_partition import cluster  # graphify's, Leiden on graspologic-native
from modules.knowledge.pending_sources import DELETED_DOCUMENT, deleted_document_ids, partition_pending_sources
from modules.knowledge.primitive_heartbeat import _emit_graph_primitive
from modules.knowledge.unread_documents import (
    earlier_facts,
    follow_current_teams,
    refuse_if_none_was_read,
    unread_documents,
)
from services.agent_output_scope import graph_pending_without_agent_outputs, graph_skips_agent_outputs  # F305

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_GRAPH_DIR = "graph"
_GRAPH_JSON_PATH = f"{_GRAPH_DIR}/graph.json"
_META_JSON_PATH = f"{_GRAPH_DIR}/meta.json"
_COMMUNITIES_JSON_PATH = f"{_GRAPH_DIR}/communities.json"
_GRAPH_HTML_PATH = f"{_GRAPH_DIR}/graph.html"

# Confidence backfilled onto an exported node that arrived without one
# (e.g. a merged graph.json edge target). Matches _node()'s default in
# graph_extraction.py so the value space stays a single enum.
_DEFAULT_NODE_CONFIDENCE = "EXTRACTED"

_HISTORY_DIR = f"{_GRAPH_DIR}/history"
_REPORTS_DIR = f"{_GRAPH_DIR}/reports"
_LATEST_DIFF_PATH = f"{_GRAPH_DIR}/latest_diff.json"
def _max_history_snapshots() -> int:
    return int(get_system_setting("knowledge_graph", "max_history_snapshots", "30"))

_CACHE_MAX_SIZE = 20
_DEBOUNCE_SECONDS = 60


# ---------------------------------------------------------------------------
# Team scoping (PRD-124 integration)
# ---------------------------------------------------------------------------


def node_is_visible(graph: nx.Graph, node_id: str, agent_team: Optional[str]) -> bool:
    """Check if a node is visible to an agent based on team_access.

    PRD-124 filtering rule:
      - team_access == []  → visible to all agents
      - agent_team is None → agent sees everything (e.g. AUTO/CTO)
      - agent_team in team_access → visible
      - otherwise → hidden

    Returns True if the node should be visible.
    """
    if agent_team is None:
        return True
    attrs = graph.nodes.get(node_id, {})
    team_access = attrs.get("team_access", [])
    if not team_access:
        return True
    return agent_team in team_access


def team_filtered_view(graph: nx.Graph, agent_team: Optional[str]) -> nx.Graph:
    """Return a subgraph containing only nodes visible to *agent_team*.

    If agent_team is None (no team restriction), returns the original graph
    unchanged. Otherwise creates a filtered view that excludes team-blocked
    nodes and all edges touching them. PRD-289 §5.6: in a room's turn, whatever
    the team, the view a room may read (``modules.knowledge.room_graph``).
    """
    from core.security.surface import reads_only_the_shared

    if reads_only_the_shared():
        from modules.knowledge.room_graph import room_view

        return room_view(graph)
    if agent_team is None:
        return graph
    visible = [
        n for n in graph.nodes
        if node_is_visible(graph, n, agent_team)
    ]
    return graph.subgraph(visible).copy()


# ---------------------------------------------------------------------------
# GraphifyService
# ---------------------------------------------------------------------------


class GraphifyService:
    """Manages knowledge-graph lifecycle per workspace.

    - Builds NetworkX graphs via graphify from extracted sources
    - Keeps the graphs it read (max 20 workspaces), each used only while it is
      still the stored one (``current_graphs``)
    - Exports artefacts to workspace files
    - Provides debounced incremental rebuild scheduling
    """

    def __init__(self) -> None:
        self._graphs = CurrentGraphs(_GRAPH_JSON_PATH, _CACHE_MAX_SIZE)
        self._debounce_handles: Dict[str, asyncio.TimerHandle] = {}
        # Accumulate changed source IDs across debounce window
        self._pending_sources: Dict[str, List[Dict[str, Any]]] = {}
        # Per-workspace build lock: one build at a time in this worker. Among workers, ``graph_turns``
        self._build_locks: Dict[str, asyncio.Lock] = {}

    def _lock_for(self, workspace_id: str) -> asyncio.Lock:
        """Return (or create) the per-workspace build lock."""
        if workspace_id not in self._build_locks:
            self._build_locks[workspace_id] = asyncio.Lock()
        return self._build_locks[workspace_id]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def build_graph(self, workspace_id: str) -> Dict[str, Any]:
        """Full graph build pipeline for a workspace.

        Returns a meta dict on success, or raises on failure.
        Pipeline-level timeout of 10 minutes prevents silent hangs.
        """
        async with self._lock_for(workspace_id):
            build_timeout = int(get_system_setting("knowledge_graph", "build_timeout", "1800"))
            try:
                meta = await asyncio.wait_for(
                    self._build_graph_unlocked(workspace_id),
                    timeout=build_timeout,
                )
            except asyncio.TimeoutError:
                logger.error(
                    "build_graph: TIMED OUT after %ds for workspace %s",
                    build_timeout,
                    workspace_id,
                )
                _emit_graph_primitive(
                    workspace_id, success=False, detail=f"timeout:{build_timeout}s"
                )
                raise TimeoutError(
                    f"Graph build timed out after {build_timeout}s for workspace {workspace_id}"
                )
            except Exception as exc:  # noqa: BLE001 — emit then re-raise unchanged
                _emit_graph_primitive(
                    workspace_id, success=False, detail=str(exc)[:200]
                )
                raise
            _emit_graph_primitive(
                workspace_id,
                success=True,
                detail=(
                    f"nodes={meta.get('node_count', 0)} "
                    f"edges={meta.get('edge_count', 0)}"
                ),
            )
            return meta

    async def _build_graph_unlocked(self, workspace_id: str) -> Dict[str, Any]:
        """Full graph build (caller must hold the workspace lock)."""
        logger.info("build_graph: starting for workspace %s", workspace_id)

        # 1. Collect sources from the extraction module
        sources = await self._collect_sources(workspace_id)
        if not sources:
            logger.warning("build_graph: no sources found for workspace %s", workspace_id)
            return {"node_count": 0, "edge_count": 0, "community_count": 0}

        # 2. Extract and merge
        extractions = await self._extract_all(workspace_id, sources)
        return await self._publish_build(workspace_id, sources, extractions)

    @in_its_turn
    async def _publish_build(
        self, workspace_id: str, sources: List[Dict[str, Any]], extractions: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Build steps 2-10: the graph of what the model read, without the documents deleted while it read them."""
        ws = DbWorkspaceClient(str(workspace_id))
        gone = await documents_gone(workspace_id, [s.get("id") for s in sources if s.get("type") == "document"])
        sources, extractions = without_documents(gone, sources, extractions)
        if not sources:
            logger.info("build_graph: every source of workspace %s was deleted meanwhile", workspace_id)
            return {"node_count": 0, "edge_count": 0, "community_count": 0}
        kept = await self._facts_of_unread_documents(workspace_id, sources, extractions)
        merged = self._merge_extractions([*kept, *extractions])

        # 3. Build graph (sync graphify call → executor)
        loop = asyncio.get_running_loop()
        graph: nx.Graph = await loop.run_in_executor(
            None, partial(build_from_json, merged)
        )
        logger.info(
            "build_graph: built graph with %d nodes, %d edges",
            graph.number_of_nodes(),
            graph.number_of_edges(),
        )

        # 4. Cluster — returns {community_id: [node_ids]} (does NOT mutate graph)
        communities = await loop.run_in_executor(None, partial(cluster, graph))
        community_scores = await loop.run_in_executor(
            None, partial(score_all, graph, communities)
        )

        # 5. Analyze
        top_gods = await loop.run_in_executor(None, partial(god_nodes, graph))
        surprises = await loop.run_in_executor(
            None, partial(surprising_connections, graph, communities)
        )

        # 5b. Build-time community reports (PRD-165 S3): cheap-LLM titles +
        # summaries for the top-N communities, ranked by size. Degrades to
        # ranks-only on any LLM failure — never fails the build.
        from modules.knowledge.community_reports import generate_community_reports
        community_reports = await generate_community_reports(graph, communities)

        # 6-10. Export, meta, snapshot + diff, build report, prune
        meta = await self._publish_graph(
            workspace_id, ws, graph, communities, top_gods,
            community_reports=community_reports,
        )

        logger.info("build_graph: completed for workspace %s", workspace_id)
        return meta

    async def _facts_of_unread_documents(
        self, workspace_id: str, sources: List[Dict[str, Any]], extractions: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """What the stored graph holds from the documents the model could not
        read this time, for a full build to keep. Raises when it read none."""
        unread = unread_documents(sources, extractions)
        refuse_if_none_was_read(sources, unread)
        stored = await self._graphs.current(workspace_id) if unread else None
        if stored is None:
            return []
        logger.warning(
            "build_graph: %d document(s) could not be read for workspace %s; their earlier facts are kept",
            len(unread), workspace_id,
        )
        return [earlier_facts(stored, source) for source in unread]

    async def _publish_graph(
        self,
        workspace_id: str,
        ws: DbWorkspaceClient,
        graph: nx.Graph,
        communities: Dict[int, List[str]],
        top_gods: List[Any],
        *,
        community_reports: Optional[Dict[int, Dict[str, Any]]] = None,
        source: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build steps 6-10, shared by the full, import and incremental builds.

        The stored graph is the only one: nothing is cached here, so this worker
        reads it back as every other worker does."""
        # 6. Export artefacts
        await self._export_graph(ws, graph, communities, top_gods, community_reports)

        # 7. Build and save meta
        meta = self._build_meta(graph, communities, top_gods)
        if source is not None:
            meta["source"] = source
        await self._write_json(ws, _META_JSON_PATH, meta)

        # 8. Save history snapshot + compute diff (US-010)
        loop = asyncio.get_running_loop()
        graph_data = await loop.run_in_executor(
            None, partial(nx.node_link_data, graph)
        )
        diff_result = await self._snapshot_and_diff(ws, graph, graph_data, loop)
        if diff_result is not None:
            meta["diff_summary"] = diff_result.get("summary", "")

        # 9. Generate build report
        today = date.today().isoformat()
        await self._write_build_report(ws, today, meta, diff_result)

        # 10. Prune old history snapshots
        await self._prune_history(ws)
        return meta

    async def load_graph(self, workspace_id: str) -> Optional[nx.Graph]:
        """The workspace's graph as it is stored now, to read and never to change.

        Returns None if no graph has been built yet. While the store does not
        answer, the copy this worker read last, if it has one.
        """
        try:
            return await self._graphs.current(workspace_id)
        except GraphUnreadable:
            logger.exception("load_graph: the stored graph of workspace %s could not be read", workspace_id)
            return self._graphs.last_read(workspace_id)

    def invalidate_cache(self, workspace_id: str) -> None:
        """Let go of this worker's copy of a workspace graph."""
        self._graphs.drop(workspace_id)
        logger.debug("invalidate_cache: cleared workspace %s", workspace_id)

    async def import_graph(
        self, workspace_id: str, graph_data: Dict[str, Any], *, merge: bool = False
    ) -> Dict[str, Any]:
        """Import a graphify graph.json into a workspace.

        Accepts NetworkX node_link_data format (same as graphify's graph.json).
        Re-runs clustering, analysis, and exports all derived artefacts.

        Args:
            workspace_id: Target workspace.
            graph_data: Parsed JSON from a graphify graph.json file.
            merge: If True, merge into existing workspace graph instead of replacing.

        Returns:
            Meta dict with node_count, edge_count, community_count.
        """
        async with self._lock_for(workspace_id):
            try:
                meta = await self._import_graph_unlocked(
                    workspace_id, graph_data, merge=merge
                )
            except Exception as exc:  # noqa: BLE001 — emit then re-raise unchanged
                _emit_graph_primitive(
                    workspace_id, success=False, detail=str(exc)[:200]
                )
                raise
            _emit_graph_primitive(
                workspace_id,
                success=True,
                detail=(
                    f"import nodes={meta.get('node_count', 0)} "
                    f"edges={meta.get('edge_count', 0)}"
                ),
            )
            return meta

    @in_its_turn
    async def _import_graph_unlocked(
        self, workspace_id: str, graph_data: Dict[str, Any], *, merge: bool = False
    ) -> Dict[str, Any]:
        """Import graph (caller must hold the workspace lock)."""
        logger.info(
            "import_graph: importing for workspace %s (merge=%s, nodes=%d)",
            workspace_id, merge, len(graph_data.get("nodes", [])),
        )
        ws = DbWorkspaceClient(str(workspace_id))
        loop = asyncio.get_running_loop()

        # Normalize edge format for NetworkX 3.1 compatibility
        graph_data = normalize_node_link_data(graph_data)
        imported: nx.Graph = await loop.run_in_executor(
            None, partial(nx.node_link_graph, graph_data)
        )

        if imported.number_of_nodes() == 0:
            raise ValueError("Imported graph.json contains no nodes")

        # Merge with existing graph if requested
        if merge:
            # A store that does not answer raises: importing over a graph that
            # could not be read would replace it.
            existing = await self._graphs.copy_to_change(workspace_id)
            if existing is not None:
                # Add new nodes/edges into the copy
                for node, attrs in imported.nodes(data=True):
                    if node not in existing:
                        existing.add_node(node, **attrs)
                for u, v, attrs in imported.edges(data=True):
                    if not existing.has_edge(u, v):
                        existing.add_edge(u, v, **attrs)
                graph = existing
                logger.info(
                    "import_graph: merged — %d nodes, %d edges",
                    graph.number_of_nodes(), graph.number_of_edges(),
                )
            else:
                graph = imported
        else:
            graph = imported

        # Re-run the same pipeline as build_graph (steps 4-10)
        communities = await loop.run_in_executor(None, partial(cluster, graph))
        await loop.run_in_executor(None, partial(score_all, graph, communities))
        top_gods = await loop.run_in_executor(None, partial(god_nodes, graph))
        meta = await self._publish_graph(
            workspace_id, ws, graph, communities, top_gods, source="import"
        )

        logger.info("import_graph: completed for workspace %s", workspace_id)
        return meta

    def schedule_incremental_update(
        self, workspace_id: str, changed_sources: List[Dict[str, Any]]
    ) -> None:
        """Schedule a debounced rebuild.

        Multiple calls within ``_DEBOUNCE_SECONDS`` reset the timer so only
        one rebuild fires per window.  Changed source metadata is accumulated
        so the rebuild can run incrementally instead of re-extracting every
        document. The timer belongs to the event loop, so this runs on the
        loop's thread whichever thread asks: a threadpool route's call no
        longer raises "no running event loop" (F105).
        """
        on_the_event_loop(partial(self._debounce_rebuild, workspace_id, changed_sources))

    def forget_document(self, workspace_id: str, document_id: int) -> None:
        """Have the next update drop what the graph learned only from the document ``document_id``, which is deleted.

        Called where ``schedule_incremental_update`` can be, and waits as it does: many documents deleted through one
        worker publish the graph once. The update calls no model for it, and builds no graph where there is none."""
        self.schedule_incremental_update(workspace_id, [{"type": DELETED_DOCUMENT, "id": document_id}])

    async def forget_documents_now(self, workspace_id: str, document_ids: Collection[int]) -> None:
        """``forget_document`` for several deleted documents at once, done when this returns. For a script, whose
        event loop ends before an update that waits would run."""
        deleted = [{"type": DELETED_DOCUMENT, "id": document_id} for document_id in document_ids]
        if not deleted:
            return
        async with self._lock_for(workspace_id):
            await self._incremental_build(workspace_id, None, deleted)

    def _debounce_rebuild(self, workspace_id: str, changed_sources: List[Dict[str, Any]]) -> None:
        """``schedule_incremental_update`` on the loop's thread: re-arm the window."""
        # Accumulate changed sources across the debounce window
        if workspace_id not in self._pending_sources:
            self._pending_sources[workspace_id] = []
        self._pending_sources[workspace_id].extend(changed_sources)

        # Cancel existing timer if present
        existing = self._debounce_handles.pop(workspace_id, None)
        if existing is not None:
            existing.cancel()
            logger.debug(
                "schedule_incremental_update: reset debounce timer for workspace %s",
                workspace_id,
            )

        loop = asyncio.get_running_loop()
        handle = loop.call_later(
            _DEBOUNCE_SECONDS,
            lambda: asyncio.ensure_future(self._debounced_rebuild(workspace_id)),
        )
        self._debounce_handles[workspace_id] = handle
        logger.info(
            "schedule_incremental_update: rebuild scheduled in %ds for workspace %s "
            "(%d changed sources)",
            _DEBOUNCE_SECONDS,
            workspace_id,
            len(changed_sources),
        )

    async def get_meta(self, workspace_id: str) -> Optional[Dict[str, Any]]:
        """Read ``/graph/meta.json`` without loading the full graph."""
        ws = DbWorkspaceClient(str(workspace_id))
        result = await ws.read_file(_META_JSON_PATH)
        if not result.get("success"):
            return None

        content = result.get("content", "")
        if not content:
            return None

        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError) as exc:
            logger.error("get_meta: corrupt meta.json for workspace %s: %s", workspace_id, exc)
            return None

    # ------------------------------------------------------------------
    # Graph query helpers (thin wrappers around graphify.serve)
    # ------------------------------------------------------------------

    async def score_nodes(
        self, graph: nx.Graph, terms: List[str]
    ) -> List[Dict[str, Any]]:
        """Return scored node list via graphify.

        Args:
            graph: NetworkX graph to score.
            terms: Search terms to score nodes against.

        Returns list of dicts with ``score``, ``id``, and ``label`` keys,
        sorted highest-score first.
        """
        loop = asyncio.get_running_loop()
        # _score_nodes returns list[tuple[float, str]]
        raw: List = await loop.run_in_executor(
            None, partial(_score_nodes, graph, terms)
        )
        return [
            {
                "score": score,
                "id": node_id,
                "label": graph.nodes[node_id].get("label", node_id)
                if node_id in graph
                else node_id,
            }
            for score, node_id in raw
        ]

    async def bfs(
        self, graph: nx.Graph, start: str, depth: int = 2
    ) -> Dict[str, Any]:
        """BFS traversal from a starting node.

        Returns dict with ``nodes`` (set[str]) and ``edges`` (list[tuple]).
        """
        loop = asyncio.get_running_loop()
        # _bfs expects start_nodes as a list
        nodes, edges = await loop.run_in_executor(
            None, partial(_bfs, graph, [start], depth)
        )
        return {"nodes": nodes, "edges": edges}

    async def dfs(
        self, graph: nx.Graph, start: str, depth: int = 2
    ) -> Dict[str, Any]:
        """DFS traversal from a starting node.

        Returns dict with ``nodes`` (set[str]) and ``edges`` (list[tuple]).
        """
        loop = asyncio.get_running_loop()
        # _dfs expects start_nodes as a list
        nodes, edges = await loop.run_in_executor(
            None, partial(_dfs, graph, [start], depth)
        )
        return {"nodes": nodes, "edges": edges}

    async def subgraph_to_text(
        self,
        graph: nx.Graph,
        nodes: set,
        edges: list,
        token_budget: int = 2000,
    ) -> str:
        """Convert a subgraph (nodes + edges) to a text summary. F312: each EDGE
        line reads source -> target as extracted, not in the walk's order."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, lambda: _subgraph_to_text(graph, nodes, oriented_pairs(graph, edges), token_budget)
        )

    # ------------------------------------------------------------------
    # PRD-165 S2: cluster-first drill-in + path-finding
    # Server-side subgraph extraction so the client never downloads the full
    # graph.json (Q28 — ends full-graph downloads, LightRAG pattern).
    # ------------------------------------------------------------------

    @staticmethod
    def _node_payload(graph: "nx.Graph", node_id: Any) -> Dict[str, Any]:
        """A single node in the {id,label,file_type,community,source_file}
        shape the force renderer + node side-panel consume."""
        attrs = graph.nodes.get(node_id, {})
        return {
            "id": str(node_id),
            "label": attrs.get("label", str(node_id)),
            "file_type": attrs.get("file_type"),
            "kind": attrs.get("kind"),
            "community": attrs.get("community"),
            "source_file": attrs.get("source_file"),
            "confidence": attrs.get("confidence"),
        }

    @staticmethod
    def _edge_payload(u: Any, v: Any, data: Dict[str, Any]) -> Dict[str, Any]:
        """A single link in the renderer's edge shape, read from ``_src``/``_tgt``
        (F312: storage order showed "Harbour Blend buys Crane Kitchen")."""
        return edge_payload(u, v, data)

    def _serialize_subgraph(self, graph: "nx.Graph", node_ids: List[Any]) -> Dict[str, Any]:
        """Induced subgraph: the given nodes + every edge between them, in
        {nodes, links} form. Pure/sync — callers run it in an executor."""
        present = [n for n in node_ids if n in graph]
        present_set = set(present)
        nodes = [self._node_payload(graph, n) for n in present]
        links = [
            self._edge_payload(u, v, data)
            for u, v, data in graph.edges(present, data=True)
            if u in present_set and v in present_set
        ]
        return {"nodes": nodes, "links": links}

    async def community_subgraph(
        self, graph: "nx.Graph", member_ids: List[str], max_nodes: int = 300,
    ) -> Dict[str, Any]:
        """Induced subgraph for a community's members, capped at ``max_nodes``
        (highest-degree first so the cap keeps the structurally important
        nodes). Sets ``truncated`` honestly when the cap bites."""
        members = [n for n in member_ids if n in graph]
        truncated = False
        if len(members) > max_nodes:
            members.sort(key=lambda n: graph.degree(n), reverse=True)
            members = members[:max_nodes]
            truncated = True
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(
            None, partial(self._serialize_subgraph, graph, members)
        )
        data["truncated"] = truncated
        return data

    async def node_neighbors_subgraph(
        self, graph: "nx.Graph", node_id: str, max_nodes: int = 150,
    ) -> Optional[Dict[str, Any]]:
        """The node + its 1-hop neighbourhood as a {nodes, links} subgraph
        ('expand from here'). ``None`` when the node is absent."""
        if node_id not in graph:
            return None
        neighbours = list(graph.neighbors(node_id))
        if len(neighbours) > max_nodes:
            neighbours.sort(key=lambda n: graph.degree(n), reverse=True)
            neighbours = neighbours[:max_nodes]
        ids = [node_id, *neighbours]
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, partial(self._serialize_subgraph, graph, ids)
        )

    async def shortest_path(
        self, graph: "nx.Graph", source: str, target: str,
    ) -> Dict[str, Any]:
        """Shortest path between two nodes: an ordered node list + the
        {nodes, links} subgraph along it. Powers platform_graph_path + the UI
        path-finding mode."""
        if source not in graph:
            return {"found": False, "error": f"Node '{source}' not found in the graph."}
        if target not in graph:
            return {"found": False, "error": f"Node '{target}' not found in the graph."}

        loop = asyncio.get_running_loop()

        def _compute():
            try:
                return nx.shortest_path(graph, source, target)
            except nx.NetworkXNoPath:
                return None

        path = await loop.run_in_executor(None, _compute)
        if path is None:
            return {"found": False, "error": "No path connects the two nodes."}

        sub = self._serialize_subgraph(graph, path)
        return {
            "found": True,
            "length": len(path) - 1,
            "path": [self._node_payload(graph, n) for n in path],
            "nodes": sub["nodes"],
            "links": sub["links"],
        }

    async def search_nodes(
        self, graph: "nx.Graph", query: str, limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """Label search for search-to-focus. Ranked exact > prefix > substring,
        ties broken by degree (the more-connected node first)."""
        q = (query or "").strip().lower()
        if not q:
            return []

        def _search():
            scored = []
            for nid, attrs in graph.nodes(data=True):
                label = str(attrs.get("label", nid))
                ll = label.lower()
                if q == ll:
                    rank = 0
                elif ll.startswith(q):
                    rank = 1
                elif q in ll:
                    rank = 2
                else:
                    continue
                scored.append((rank, -graph.degree(nid), nid, label, attrs))
            scored.sort(key=lambda t: (t[0], t[1]))
            return [
                {
                    "id": str(nid),
                    "label": label,
                    "file_type": attrs.get("file_type"),
                    "community": attrs.get("community"),
                }
                for _rank, _negdeg, nid, label, attrs in scored[:limit]
            ]

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _search)

    async def set_community_label(
        self,
        workspace_id: str,
        community_id: int,
        title: str,
        summary: Optional[str] = None,
    ) -> bool:
        """Persist a hand-set title/summary into communities.json (PRD-165 S3); ``edited`` makes each rebuild carry it
        over (community_labels). The caller checks the text (label_text_refusal). False if the community is missing."""
        ws = DbWorkspaceClient(str(workspace_id))
        result = await ws.read_file(_COMMUNITIES_JSON_PATH)
        if not result.get("success") or not result.get("content"):
            return False
        try:
            communities = json.loads(result["content"])
        except (json.JSONDecodeError, TypeError):
            return False

        found = False
        for c in communities:
            if c.get("community_id") == community_id:
                c["title"] = title.strip()
                if summary is not None:
                    c["summary"] = summary.strip()
                c["edited"] = True
                found = True
                break
        if not found:
            return False

        await self._write_json(ws, _COMMUNITIES_JSON_PATH, communities)
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @graph_skips_agent_outputs  # F305 (night 9): an agent's writing is not the business's facts
    async def _collect_sources(
        self,
        workspace_id: str,
        doc_ids: Optional[set] = None,
    ) -> List[Dict[str, Any]]:
        """Collect indexable sources for a workspace.

        Args:
            workspace_id: Target workspace.
            doc_ids: If provided, only collect these document IDs
                (incremental mode).  ``None`` means collect everything
                (full rebuild).

        Source types returned:
          - ``document`` — text content assembled from document_chunks
          - ``agents``   — agent roster rows for deterministic mapping
        """
        from sqlalchemy import text as sa_text

        from core.database.database import get_db_session
        from core.models.core import Agent, Document
        from services.knowledge_flywheel import title_is_telemetry

        _MAX_DOC_CHARS = 8000  # cap text sent to LLM extraction

        sources: List[Dict[str, Any]] = []

        try:
            with get_db_session() as db:
                # --- Documents with chunk content -------------------------
                query = db.query(Document).filter(
                    Document.workspace_id == workspace_id,
                    Document.status.in_(["completed", "processed"]),
                )
                if doc_ids is not None:
                    query = query.filter(Document.id.in_(doc_ids))
                docs = query.all()

                for doc in docs:
                    # Assemble full text from chunks (ordered by chunk_index)
                    rows = db.execute(
                        sa_text(
                            "SELECT content FROM document_chunks "
                            "WHERE document_id = :doc_id "
                            "ORDER BY chunk_index"
                        ),
                        {"doc_id": doc.id},
                    ).fetchall()
                    full_text = "\n\n".join(r[0] for r in rows if r[0])
                    if not full_text.strip():
                        logger.debug(
                            "_collect_sources: skipping doc %s (no chunk text)",
                            doc.id,
                        )
                        continue

                    # Cap text to avoid LLM truncation on large docs
                    if len(full_text) > _MAX_DOC_CHARS:
                        logger.debug(
                            "_collect_sources: capping doc %s from %d to %d chars",
                            doc.id,
                            len(full_text),
                            _MAX_DOC_CHARS,
                        )
                        full_text = full_text[:_MAX_DOC_CHARS]

                    doc_path = doc.original_filename or doc.filename or f"doc_{doc.id}"
                    # F024: the platform's own copies of CLI tickets, heartbeat
                    # logs and no-op passes are telemetry, not business
                    # knowledge. They are still retrievable via RAG; they just
                    # do not earn an LLM extraction pass on a full rebuild.
                    if title_is_telemetry(doc_path):
                        logger.debug(
                            "_collect_sources: skipping telemetry doc %s (%s)", doc.id, doc_path,
                        )
                        continue

                    sources.append({
                        "type": "document",
                        "id": doc.id,
                        "path": doc_path,
                        "text": full_text,
                        "team_access": list(doc.team_access or []),
                        # F104: a replaced document (F087) owns the facts
                        # filed under its name before they carried its id
                        "replaced": bool((doc.doc_metadata or {}).get("versions")),
                    })

                # --- Agent roster (only on full rebuild) ------------------
                if doc_ids is None:
                    agents = (
                        db.query(Agent)
                        .filter(
                            Agent.workspace_id == workspace_id,
                            Agent.status == "active",
                        )
                        .all()
                    )
                    if agents:
                        agent_rows = [
                            {
                                "id": a.id,
                                "name": a.name,
                                "role": a.agent_type,
                                "reports_to": (a.configuration or {}).get("reports_to"),
                            }
                            for a in agents
                        ]
                        sources.append({"type": "agents", "rows": agent_rows})

        except Exception:
            logger.exception(
                "_collect_sources: failed to query DB for workspace %s",
                workspace_id,
            )
            return []

        logger.info(
            "_collect_sources: found %d sources for workspace %s "
            "(docs=%d, agent_roster=%s)",
            len(sources),
            workspace_id,
            sum(1 for s in sources if s["type"] == "document"),
            "yes" if any(s["type"] == "agents" for s in sources) else "no",
        )
        return sources

    async def _extract_all(
        self, workspace_id: str, sources: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Run entity/relation extraction on each source — in parallel.

        Dispatches each source to the appropriate extractor:
          - ``document`` → LLM-based ``extract_from_document`` (parallel, max 5 concurrent)
          - ``report``   → LLM-based ``extract_from_report`` (PRD-164 S3 — agent-attributed)
          - ``agents``   → deterministic ``map_agent_roster``

        Returns a list of extraction dicts (each with nodes/edges keys).
        """
        from core.llm import create_llm_manager
        from modules.knowledge.graph_extraction import (
            _get_graph_extraction_model,
            map_agent_roster,
        )

        extractions: List[Dict[str, Any]] = []

        # Separate deterministic sources (instant) from LLM sources (parallel)
        doc_sources: List[Dict[str, Any]] = []
        for source in sources:
            src_type = source.get("type", "")
            if src_type == "agents":
                try:
                    extraction = map_agent_roster(source["rows"])
                    extractions.append(extraction)
                    logger.debug(
                        "_extract_all: agent roster → %d nodes, %d edges",
                        len(extraction.get("nodes", [])),
                        len(extraction.get("edges", [])),
                    )
                except Exception:
                    logger.exception("_extract_all: agent roster mapping failed")
            elif src_type in ("document", "report"):
                doc_sources.append(source)
            else:
                logger.warning("_extract_all: unknown source type '%s', skipping", src_type)

        if not doc_sources:
            return extractions

        # Create ONE shared LLM client for all documents
        extraction_model = _get_graph_extraction_model()
        llm = create_llm_manager(
            service_name="graph_extraction",
            model=extraction_model,
        )

        max_concurrent = int(get_system_setting("knowledge_graph", "max_concurrent_extractions", "5"))
        sem = asyncio.Semaphore(max_concurrent)

        async def _extract_one(source: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            async with sem:
                try:
                    return await self._read_with_the_model(workspace_id, source, llm)
                except Exception:
                    logger.exception(
                        "_extract_all: extraction failed for '%s'",
                        source.get("path", "unknown"),
                    )
                    return None

        logger.info(
            "_extract_all: extracting %d documents in parallel (max %d concurrent) "
            "using %s for workspace %s",
            len(doc_sources),
            max_concurrent,
            extraction_model,
            workspace_id,
        )
        t0 = time.time()
        results = await asyncio.gather(*[_extract_one(s) for s in doc_sources])
        elapsed = time.time() - t0

        for result in results:
            if result is not None:
                extractions.append(result)

        logger.info(
            "_extract_all: completed %d/%d extractions for workspace %s in %.1fs",
            len(extractions),
            len(sources),
            workspace_id,
            elapsed,
        )
        return extractions

    @staticmethod
    async def _read_with_the_model(workspace_id: str, source: Dict[str, Any], llm: Any) -> Optional[Dict[str, Any]]:
        """One document's or report's extraction, a document's naming it; None,
        logged, when the model could not read it (``unread_documents``)."""
        from modules.knowledge.graph_extraction import extract_from_document, extract_from_report

        if source.get("type") == "report":
            # PRD-164 S3: agent-attributed report extraction — the source type
            # the incremental build used to drop.
            extraction = await extract_from_report(
                report_text=source["text"],
                report_path=source["path"],
                agent_name=source.get("agent_name") or "unknown",
                llm=llm,
            )
        else:
            extraction = await extract_from_document(
                doc_text=source["text"],
                doc_path=source["path"],
                workspace_id=str(workspace_id),
                team_access=source.get("team_access"),
                llm=llm,
            )
        if extraction is None:
            logger.warning("_extract_all: '%s' could not be read by the model", source["path"])
            return None
        logger.debug(
            "_extract_all: %s '%s' → %d nodes, %d edges",
            source.get("type", "document"),
            source["path"],
            len(extraction.get("nodes", [])),
            len(extraction.get("edges", [])),
        )
        if source.get("type") == "report" or source.get("id") is None:
            return extraction
        return stamp_source_document(extraction, source["id"])

    @staticmethod
    def _merge_extractions(extractions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge multiple extraction results into a single graph-ready dict.

        Combines nodes and edges from all extractions, deduplicating by id.
        """
        nodes: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []

        for extraction in extractions:
            for node in extraction.get("nodes", []):
                node_id = node.get("id", "")
                if node_id:
                    # Later extraction wins on conflict — last-write-wins merge
                    nodes[node_id] = node
            edges.extend(extraction.get("edges", []))

        return {"nodes": list(nodes.values()), "edges": edges}

    async def _export_graph(
        self,
        ws: DbWorkspaceClient,
        graph: nx.Graph,
        communities: Dict[int, List[str]],
        god_node_list: List[Any],
        community_reports: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> None:
        """Export graph artefacts to workspace files."""
        loop = asyncio.get_running_loop()

        # graph.json — NetworkX node_link_data (in-memory, not graphify's to_json).
        # node_link_data carries only node *attributes*; community membership
        # lives in the separate `communities` map and confidence may be absent
        # on merged-in targets — annotate both onto each node so the UI's
        # default community colouring (and confidence) has something to read.
        graph_data = await loop.run_in_executor(
            None, partial(nx.node_link_data, graph)
        )
        graph_data = self._annotate_export_nodes(graph_data, communities)
        await self._write_json(ws, _GRAPH_JSON_PATH, graph_data)

        # communities.json, with the earlier titles and summaries carried over (community_labels)
        community_data = await with_carried_labels(
            ws, _COMMUNITIES_JSON_PATH, self._format_communities(communities, community_reports))
        await self._write_json(ws, _COMMUNITIES_JSON_PATH, community_data)

        # graph.html — use graphify's to_html (writes to temp file, then upload)
        # Guard: to_html divides by max_degree — if graph has nodes but no
        # edges (all degrees 0), patch the graph with self-loops temporarily
        # so the visualiser doesn't crash with ZeroDivisionError.
        if graph.number_of_nodes() > 0 and graph.number_of_edges() == 0:
            logger.warning("_export_graph: graph has nodes but no edges — skipping HTML export")
        else:
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    html_path = os.path.join(tmpdir, "graph.html")
                    await loop.run_in_executor(
                        None, partial(to_html, graph, communities, html_path)
                    )
                    with open(html_path, "r", encoding="utf-8") as f:
                        html_content = f.read()
                await ws.write_file(_GRAPH_HTML_PATH, html_content)
            except ValueError:
                logger.info(
                    "_export_graph: graph too large for HTML viz (%d nodes) — skipping, JSON still exported",
                    graph.number_of_nodes(),
                )

    @staticmethod
    def _annotate_export_nodes(
        graph_data: Dict[str, Any],
        communities: Dict[int, List[str]],
    ) -> Dict[str, Any]:
        """Attach ``community`` + a backfilled ``confidence`` to each node.

        ``nx.node_link_data`` serialises only node attributes; the community a
        node belongs to lives in the separate ``communities`` map (community_id
        → member node_ids) and never reaches the node. The React panel's
        default colour mode reads ``node.community``, so without this the whole
        graph renders the neutral fallback colour. Confidence is likewise
        absent on any node that arrived without one (merged graph.json edge
        targets) — backfill it so every node carries a value.

        Returns a NEW dict; the caller's ``graph_data`` is never mutated.
        """
        node_to_community: Dict[str, int] = {
            nid: cid for cid, members in communities.items() for nid in members
        }
        nodes = [
            {
                **node,
                "community": node_to_community.get(node.get("id")),
                "confidence": node.get("confidence") or _DEFAULT_NODE_CONFIDENCE,
            }
            for node in graph_data.get("nodes", [])
        ]
        return {**graph_data, "nodes": nodes}

    @staticmethod
    def _format_communities(
        communities: Dict[int, List[str]],
        reports: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Format community data for export.

        Takes the communities dict from ``cluster()`` (maps community_id → member
        list) and merges in any PRD-165 S3 report (``title``/``summary``/``rank``).
        """
        reports = reports or {}
        out: List[Dict[str, Any]] = []
        for cid, members in sorted(communities.items()):
            entry: Dict[str, Any] = {
                "community_id": cid,
                "member_count": len(members),
                "members": members,
            }
            report = reports.get(cid)
            if report:
                if report.get("title"):
                    entry["title"] = report["title"]
                if report.get("summary"):
                    entry["summary"] = report["summary"]
                if report.get("rank") is not None:
                    entry["rank"] = report["rank"]
            out.append(entry)
        return out

    @staticmethod
    def _build_meta(
        graph: nx.Graph,
        communities: Dict[int, List[str]],
        god_node_list: List[Any],
    ) -> Dict[str, Any]:
        """Build the meta.json payload."""
        return {
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "community_count": len(communities),
            "last_built": time.time(),
            "god_nodes": [
                str(g) if not isinstance(g, dict) else g
                for g in (god_node_list or [])
            ],
        }

    async def _snapshot_and_diff(
        self,
        ws: DbWorkspaceClient,
        graph: nx.Graph,
        graph_data: Any,
        loop: asyncio.AbstractEventLoop,
    ) -> Optional[Dict[str, Any]]:
        """Save today's graph snapshot and compute diff against previous.

        Returns the diff dict, or None on first build / error.
        """
        today = date.today().isoformat()
        history_path = f"{_HISTORY_DIR}/{today}_graph.json"

        # Save today's snapshot
        await self._write_json(ws, history_path, graph_data)

        # Find most recent previous snapshot (not today's)
        prev_data = await self._load_previous_snapshot(ws, today)
        if prev_data is None:
            logger.info("_snapshot_and_diff: first build — no previous snapshot")
            return None

        # Reconstruct previous graph and compute diff
        try:
            prev_data = normalize_node_link_data(prev_data)
            prev_graph: nx.Graph = await loop.run_in_executor(
                None, partial(nx.node_link_graph, prev_data)
            )
            diff: Dict[str, Any] = await loop.run_in_executor(
                None, partial(graph_diff, prev_graph, graph)
            )
        except Exception:
            logger.exception("_snapshot_and_diff: diff computation failed")
            return None

        await self._write_json(ws, _LATEST_DIFF_PATH, diff)
        logger.info(
            "_snapshot_and_diff: diff saved — %s",
            diff.get("summary", "no summary"),
        )
        return diff

    async def _load_previous_snapshot(
        self, ws: DbWorkspaceClient, exclude_date: str
    ) -> Optional[Dict[str, Any]]:
        """Find and load the most recent history snapshot before *exclude_date*."""
        dir_result = await ws.list_dir(_HISTORY_DIR)
        entries = dir_result.get("entries", [])
        if not entries:
            return None

        # Filter to *_graph.json files, excluding today's
        snapshot_names = sorted(
            [
                e.get("name", "") if isinstance(e, dict) else str(e)
                for e in entries
                if (
                    (e.get("name", "") if isinstance(e, dict) else str(e))
                    .endswith("_graph.json")
                    and not (e.get("name", "") if isinstance(e, dict) else str(e))
                    .startswith(exclude_date)
                )
            ],
            reverse=True,
        )

        if not snapshot_names:
            return None

        # Load the most recent
        prev_path = f"{_HISTORY_DIR}/{snapshot_names[0]}"
        result = await ws.read_file(prev_path)
        if not result.get("success"):
            return None

        content = result.get("content", "")
        if not content:
            return None

        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError):
            logger.error("_load_previous_snapshot: corrupt snapshot %s", prev_path)
            return None

    async def _write_build_report(
        self,
        ws: DbWorkspaceClient,
        today: str,
        meta: Dict[str, Any],
        diff: Optional[Dict[str, Any]],
    ) -> None:
        """Write a human-readable markdown build report."""
        report_path = f"{_REPORTS_DIR}/{today}_build.md"

        lines = [
            "# Graph Build Report",
            f"**Date:** {today}",
            "",
            "## Graph Stats",
            f"- Nodes: {meta.get('node_count', 0)}",
            f"- Edges: {meta.get('edge_count', 0)}",
            f"- Communities: {meta.get('community_count', 0)}",
            "",
        ]

        if diff is not None:
            new_nodes = diff.get("new_nodes", [])
            removed_nodes = diff.get("removed_nodes", [])
            new_edges = diff.get("new_edges", [])
            removed_edges = diff.get("removed_edges", [])
            lines.extend([
                "## Changes",
                f"- {len(new_nodes)} new node(s)",
                f"- {len(removed_nodes)} removed node(s)",
                f"- {len(new_edges)} new edge(s)",
                f"- {len(removed_edges)} removed edge(s)",
                "",
            ])
            summary = diff.get("summary", "")
            if summary:
                lines.extend(["## Summary", summary, ""])
        else:
            lines.extend(["## Changes", "First build — no previous snapshot to compare.", ""])

        await ws.write_file(report_path, "\n".join(lines))

    async def _prune_history(self, ws: DbWorkspaceClient) -> None:
        """Keep at most ``_max_history_snapshots()`` in /graph/history/.

        Deletes oldest snapshots first.  If WorkspaceClient lacks a
        delete_file method the excess files are logged but not removed.
        """
        dir_result = await ws.list_dir(_HISTORY_DIR)
        entries = dir_result.get("entries", [])
        if not entries:
            return

        snapshot_names = sorted(
            e.get("name", "") if isinstance(e, dict) else str(e)
            for e in entries
            if (e.get("name", "") if isinstance(e, dict) else str(e)).endswith("_graph.json")
        )

        excess_count = len(snapshot_names) - _max_history_snapshots()
        if excess_count <= 0:
            return

        to_delete = snapshot_names[:excess_count]

        if hasattr(ws, "delete_file"):
            for name in to_delete:
                await ws.delete_file(f"{_HISTORY_DIR}/{name}")  # type: ignore[attr-defined]
            logger.info("_prune_history: deleted %d old snapshot(s)", len(to_delete))
        else:
            logger.warning(
                "_prune_history: %d snapshot(s) exceed limit but "
                "WorkspaceClient.delete_file() is not available: %s",
                len(to_delete),
                to_delete,
            )

    async def _debounced_rebuild(self, workspace_id: str) -> None:
        """Execute the deferred rebuild after debounce window expires.

        Acquires the per-workspace build lock so concurrent rebuilds cannot
        clobber each other.  If a graph already exists, runs incremental;
        otherwise a full build. Pending sources that hold nothing to read start
        no full build, which pays to read every document, and an incremental one
        only to drop the facts of a deleted document.
        """
        self._debounce_handles.pop(workspace_id, None)
        pending = self._pending_sources.pop(workspace_id, [])
        logger.info(
            "_debounced_rebuild: executing for workspace %s (%d pending sources)",
            workspace_id,
            len(pending),
        )
        to_read = any(partition_pending_sources(pending))
        if not to_read and not deleted_document_ids(pending):
            logger.info("_debounced_rebuild: nothing to read or drop in the pending sources, skipping")
            return
        try:
            async with self._lock_for(workspace_id):
                # A store that does not answer raises here, so it is never
                # taken for a workspace with no graph.
                existing_graph = await self._graphs.current(workspace_id)
                if existing_graph is None and to_read:
                    await self._build_graph_unlocked(workspace_id)
                else:
                    # With no graph and only deletions: another worker may be storing the first one now, so the
                    # update looks again once it has its turn.
                    await self._incremental_build(workspace_id, existing_graph, pending)
        except Exception:
            logger.exception(
                "_debounced_rebuild: failed for workspace %s", workspace_id
            )

    @graph_pending_without_agent_outputs  # F305: nor its reports' or missions' pendings
    async def _incremental_build(
        self,
        workspace_id: str,
        existing_graph: Optional[nx.Graph],
        pending: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Incremental graph update — only extracts changed documents.

        1. Collect ONLY the documents referenced in *pending*
        2. Extract entities/relations from those docs
        3. Merge the new nodes/edges into a copy of the graph as it is stored
           once the extraction is done, which can take minutes: what another
           worker stored meanwhile stays. The facts of the documents deleted
           since come out of that copy first
        4. Re-cluster, re-export
        """
        logger.info(
            "_incremental_build: %d changed sources for workspace %s",
            len(pending),
            workspace_id,
        )
        sources = await self._changed_sources(workspace_id, pending)
        deleted = deleted_document_ids(pending)
        if not sources and not deleted:
            return self._counts(existing_graph)

        extractions = await self._extract_all(workspace_id, sources) if sources else []
        return await self._publish_update(workspace_id, sources, extractions, deleted)

    @in_its_turn
    async def _publish_update(
        self, workspace_id: str, sources: List[Dict[str, Any]], extractions: List[Dict[str, Any]], deleted: Set[Any],
    ) -> Dict[str, Any]:
        """Steps 3 and 4 of an incremental build. A document deleted while the model read it counts as *deleted*."""
        graph = await self._graphs.copy_to_change(workspace_id)
        if graph is None:
            logger.info("_incremental_build: workspace %s has no graph any more, skipping", workspace_id)
            return {"node_count": 0, "edge_count": 0}
        gone = await documents_gone(workspace_id, [s.get("id") for s in sources if s.get("type") == "document"])
        sources, extractions = without_documents(gone, sources, extractions)
        alone_before = set(nx.isolates(graph))
        forgotten = await asyncio.to_thread(forget_documents, graph, {*deleted, *gone})
        if not self._apply_extractions(graph, sources, extractions) and not forgotten:
            logger.info("_incremental_build: nothing changed for workspace %s, the graph stays as it is", workspace_id)
            return self._counts(graph)
        await drop_abandoned_nodes(workspace_id, graph, alone_before)

        # Re-cluster and re-export (same as full build steps 4-10)
        loop = asyncio.get_running_loop()
        communities = await loop.run_in_executor(None, partial(cluster, graph))
        top_gods = await loop.run_in_executor(None, partial(god_nodes, graph))
        ws = DbWorkspaceClient(str(workspace_id))
        meta = await self._publish_graph(workspace_id, ws, graph, communities, top_gods)

        logger.info(
            "_incremental_build: completed for workspace %s "
            "(+%d sources, %d total nodes)",
            workspace_id,
            len(sources),
            graph.number_of_nodes(),
        )
        return meta

    @staticmethod
    def _counts(graph: nx.Graph) -> Dict[str, Any]:
        """The answer of an incremental build that changed nothing."""
        return {"node_count": graph.number_of_nodes(), "edge_count": graph.number_of_edges()}

    async def _changed_sources(self, workspace_id: str, pending: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """What an incremental build reads for *pending*; empty, logged, when there is nothing.

        PRD-164 S3: documents (incl. flywheel-ingested mission syntheses and
        generated documents) resolve to doc IDs; report pendings carry their
        text and go straight to the report extractor.
        """
        changed_doc_ids, text_sources = partition_pending_sources(pending)
        if not changed_doc_ids and not text_sources:
            logger.info("_incremental_build: no extractable sources in pending")
            return []
        documents = await self._collect_sources(workspace_id, doc_ids=changed_doc_ids) if changed_doc_ids else []
        sources = [*documents, *text_sources]
        if not sources:
            logger.info("_incremental_build: changed docs not found in DB, skipping")
        return sources

    @classmethod
    def _apply_extractions(
        cls,
        graph: nx.Graph,
        sources: List[Dict[str, Any]],
        extractions: List[Dict[str, Any]],
    ) -> bool:
        """Fold an incremental extraction into *graph* (the build's own copy),
        in place. Returns whether there is anything to publish."""
        # A document the model could not read keeps its earlier facts, under
        # the teams it has now.
        moved = sum(follow_current_teams(graph, source) for source in unread_documents(sources, extractions))

        # F104: a changed document's earlier facts come out before its new
        # ones go in — only for a document whose extraction came back.
        replaced_names = {s["id"]: s["path"] for s in sources if s.get("type") == "document" and s.get("replaced")}
        for extraction in extractions:
            doc_id = extraction.get(SOURCE_DOC_ATTR)
            if doc_id is None:
                continue
            removed_edges, removed_nodes = prune_document_facts(
                graph, doc_id, legacy_source_file=replaced_names.get(doc_id))
            if removed_edges or removed_nodes:
                logger.info(
                    "_incremental_build: document %s's earlier facts removed (%d edges, %d nodes)",
                    doc_id, removed_edges, removed_nodes,
                )

        cls._add_facts(graph, cls._merge_extractions(extractions))
        logger.info(
            "_incremental_build: graph now has %d nodes, %d edges",
            graph.number_of_nodes(),
            graph.number_of_edges(),
        )
        return bool(extractions) or moved > 0

    @staticmethod
    def _add_facts(graph: nx.Graph, merged: Dict[str, Any]) -> None:
        """Add an extraction's nodes, then the edges whose two ends *graph* holds."""
        for node in merged["nodes"]:
            graph.add_node(node["id"], **node)
        for edge in merged["edges"]:
            src = edge.get("source", edge.get("_src", ""))
            tgt = edge.get("target", edge.get("_tgt", ""))
            if src and tgt and src in graph and tgt in graph:
                graph.add_edge(src, tgt, **edge)

    @staticmethod
    async def _write_json(
        ws: DbWorkspaceClient, path: str, data: Any
    ) -> None:
        """Serialize data to JSON and write to workspace.

        Raises RuntimeError if the workspace worker rejects the write so
        callers know the export failed instead of silently losing data.
        """
        content = json.dumps(data, default=str, indent=2)
        result = await ws.write_file(path, content)
        if not result.get("success"):
            error_msg = result.get("error", "unknown")
            logger.error("_write_json: failed to write %s: %s", path, error_msg)
            raise RuntimeError(f"Failed to write {path}: {error_msg}")


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_service: Optional[GraphifyService] = None


def get_graph_service() -> GraphifyService:
    """Return the module-level GraphifyService singleton."""
    global _service
    if _service is None:
        _service = GraphifyService()
    return _service
