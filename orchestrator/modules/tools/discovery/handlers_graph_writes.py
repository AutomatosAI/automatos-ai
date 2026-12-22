"""PRD-299 Wave 4: the Knowledge Graph's writes as platform actions, each calling the function its REST route calls.

- ``platform_label_graph_community``: ``GraphifyService.set_community_label`` (``PATCH .../community/{id}/label``);
- ``platform_build_knowledge_graph``: ``GraphifyService.build_graph`` (``POST /api/knowledge/graph/build``), started
  in the background (``graph_lifecycle.start_build``) as the workspace's own work, since a build outlasts a call;
- ``platform_delete_knowledge_graph``: ``graph_lifecycle.delete_workspace_graph`` (``DELETE /api/knowledge/graph``);
- ``platform_import_knowledge_graph``: ``graph_lifecycle.import_shape_problem`` then ``GraphifyService.import_graph``
  (``POST /api/knowledge/graph/import``).

What each call may do, and what a server key reads back, is ``graph_key_writes``. A failure names no internals: the
detail goes to the log.
"""
from __future__ import annotations

import copy
import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery import graph_key_writes as rules

logger = logging.getLogger(__name__)

LABEL_FAILED = "The community's label could not be changed. Try again later."
BUILD_STARTED = ("The Knowledge Graph's build started. It reads every source with a model and can take many "
                 "minutes; platform_graph_stats gives last_built once it has finished.")
BUILD_NOT_STARTED = "The Knowledge Graph's build could not be started. Try again later."
GRAPH_DELETED = "Graph deleted"  # the route's own words
DELETE_INCOMPLETE = ("The Knowledge Graph could not be deleted whole: part of it is still stored. Try again "
                     "later.")
NOT_READ = ("The graph could not be imported: the import could not read it as node_link_data with nodes and "
            "links. Nothing was changed.")
IMPORT_FAILED = "The graph could not be imported. Try again later."
IMPORTED = "Graph imported — {nodes} nodes, {edges} edges, {communities} communities"  # the route's own words


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


async def handle_label_graph_community(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Rename a community of the Knowledge Graph and, optionally, rewrite its summary (see ``graph_key_writes``)."""
    from modules.knowledge.graph_service import get_graph_service

    said = rules.label_text_refusal(params)
    if said is not None:
        return _failed(said)
    community_id, title = params["community_id"], params["title"].strip()
    summary = params.get("summary")
    try:
        said = await rules.community_out_of_view(db, workspace_id, params)
        if said is not None:
            return _failed(said)
        done = await get_graph_service().set_community_label(str(workspace_id), community_id, title, summary)
    except Exception:
        logger.exception("label_graph_community failed for community %s in workspace %s", community_id, workspace_id)
        return _failed(LABEL_FAILED)
    if not done:
        return _failed(rules.COMMUNITY_NOT_FOUND.format(community_id=community_id))
    return {"success": True, "community_id": community_id, "title": title}


@rules.held_to_the_keys_rule(rules.BUILD)  # PRD-299: a key's call meets its rule again; a failure reads R1
async def handle_build_knowledge_graph(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Start a rebuild of the workspace's Knowledge Graph from its documents; answers at once. A second build while
    a build or an import runs is refused."""
    from core.security.surface import as_the_workspaces_own
    from modules.knowledge.graph_lifecycle import start_build

    try:
        with as_the_workspaces_own():  # PRD-299: the build a key's turn starts is the workspace's own work
            started = start_build(workspace_id)
    except Exception:
        logger.exception("build_knowledge_graph could not start a build for workspace %s", workspace_id)
        return _failed(BUILD_NOT_STARTED)
    if not started:
        return _failed(rules.WORK_RUNS)
    return {"success": True, "started": True, "message": BUILD_STARTED}


@rules.held_to_the_keys_rule(rules.DELETE)  # PRD-299: a key's call meets its rule again; a failure reads R1
async def handle_delete_knowledge_graph(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Delete the workspace's whole Knowledge Graph (its graph, meta, communities and picture). A room's or a
    widget visitor's turn may not."""
    from modules.knowledge.graph_lifecycle import delete_workspace_graph

    if rules.not_deleted_from_here():
        return _failed(rules.NOT_FROM_HERE)
    try:
        kept = await delete_workspace_graph(workspace_id)
    except Exception:
        logger.exception("delete_knowledge_graph failed for workspace %s", workspace_id)
        return _failed(DELETE_INCOMPLETE)
    if kept:
        return _failed(DELETE_INCOMPLETE)
    return {"success": True, "message": GRAPH_DELETED}


async def _view_counts(workspace_id: UUID) -> Dict[str, Any]:
    """The node and edge counts of this turn's view of the graph, as ``platform_graph_stats`` counts a key's; none
    when they cannot be read. Read after the import is stored, so a failure here is logged and never answers as an
    import that did not happen."""
    from modules.knowledge.graph_service import get_graph_service, team_filtered_view

    try:
        graph = await get_graph_service().load_graph(str(workspace_id))
        if graph is None:
            return {"node_count": 0, "edge_count": 0}
        view = team_filtered_view(graph, None)
        return {"node_count": view.number_of_nodes(), "edge_count": view.number_of_edges()}
    except Exception:
        logger.exception("import_knowledge_graph stored the graph for workspace %s but could not count its view",
                         workspace_id)
        return {}


def _imported_answer(meta: Dict[str, Any]) -> Dict[str, Any]:
    message = IMPORTED.format(nodes=meta.get("node_count", 0), edges=meta.get("edge_count", 0),
                              communities=meta.get("community_count", 0))
    return {"success": True, "message": message, "meta": meta}


@rules.held_to_the_keys_rule(rules.IMPORT)  # PRD-299: a key's call meets its rule again; a failure reads R1
async def handle_import_knowledge_graph(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Import a graphify graph (node_link_data) into the workspace's Knowledge Graph, replacing it, or with merge
    true merging it in. A key's import is stored without any node's team_access, and a key reads the counts of its
    own view after it (R4)."""
    from core.security.surface import server_key_turn
    from modules.knowledge.graph_lifecycle import import_shape_problem
    from modules.knowledge.graph_service import get_graph_service

    graph, merge = params.get(rules.GRAPH), params.get(rules.MERGE)
    merge = False if merge is None else merge
    said = import_shape_problem(graph) or (rules.MERGE_REFUSED if not isinstance(merge, bool) else None)
    if said is not None:
        return _failed(said)
    sent = rules.as_a_key_imports_it(graph) if server_key_turn() else graph
    try:
        meta = await get_graph_service().import_graph(str(workspace_id), copy.deepcopy(sent), merge=merge)
    except (ValueError, TypeError, KeyError):
        logger.exception("import_knowledge_graph could not read the graph for workspace %s", workspace_id)
        return _failed(NOT_READ)
    except Exception:
        logger.exception("import_knowledge_graph failed for workspace %s", workspace_id)
        return _failed(IMPORT_FAILED)
    if server_key_turn():
        return {"success": True, "merged": merge, **await _view_counts(workspace_id)}
    return _imported_answer(meta if isinstance(meta, dict) else {})


__all__ = ["BUILD_NOT_STARTED", "BUILD_STARTED", "DELETE_INCOMPLETE", "GRAPH_DELETED", "IMPORT_FAILED", "LABEL_FAILED",
           "NOT_READ", "handle_build_knowledge_graph", "handle_delete_knowledge_graph", "handle_import_knowledge_graph",
           "handle_label_graph_community"]
