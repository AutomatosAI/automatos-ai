"""The workspace Knowledge Graph's lifecycle outside a build's own code: delete it, check an import's shape, and
start a build that answers at once (PRD-299 wave 4).

The REST routes (``api/knowledge_graph.py``) and the platform actions (``handlers_graph_writes``) call these same
functions, so a route and an action never hold two copies of one rule:

- ``delete_workspace_graph`` deletes the four artefacts a build publishes (the graph, its meta, its communities and
  its picture) and drops the cached graph. Each artefact it could not delete is logged and returned, never passed
  over in silence.
- ``import_shape_problem`` says why parsed JSON is not a graphify graph (``node_link_data``: an object with
  ``nodes``), in the sentence the import route answers.
- ``graph_work_runs`` says whether a build or an import of the workspace's graph runs now in this process (the
  service's per-workspace lock is held, or a build was started here and has not taken it yet).
- ``start_build`` starts ``GraphifyService.build_graph`` as a guarded background task and returns at once; it
  refuses a second build while one runs. A build reads every source with a model and can take many minutes, longer
  than a tool call waits.
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional, Set

logger = logging.getLogger(__name__)

NOT_A_GRAPH = "Invalid graph format — expected NetworkX node_link_data with 'nodes' and 'links' keys"
NODES = "nodes"
BUILD_SUBSYSTEM, BUILD_OPERATION = "knowledge_graph", "build_graph"
# Builds started by ``start_build`` that have not finished, by workspace id. Checked and set with no await between,
# so two calls at once on the event loop cannot both start one.
_STARTED: Set[str] = set()


def graph_artefacts() -> tuple:
    """The paths a build publishes and a delete removes, in the order the delete removes them."""
    from modules.knowledge.graph_service import (
        _COMMUNITIES_JSON_PATH,
        _GRAPH_HTML_PATH,
        _GRAPH_JSON_PATH,
        _META_JSON_PATH,
    )

    return (_GRAPH_JSON_PATH, _META_JSON_PATH, _COMMUNITIES_JSON_PATH, _GRAPH_HTML_PATH)


async def _deleted(store: Any, workspace_id: str, path: str) -> bool:
    """Whether ``path`` was deleted from ``store``; a failure is logged."""
    try:
        answer = await store.delete_file(path)
    except Exception:  # noqa: BLE001 — logged; the caller is told which artefact stayed
        logger.exception("[graph-lifecycle] could not delete %s for workspace %s", path, workspace_id)
        return False
    if not isinstance(answer, dict) or answer.get("success") is not True:
        logger.error("[graph-lifecycle] could not delete %s for workspace %s", path, workspace_id)
        return False
    return True


async def delete_workspace_graph(workspace_id: Any) -> List[str]:
    """Delete the workspace's Knowledge Graph (``graph_artefacts``) and drop its cached copy. Returns the paths it
    could not delete (empty when every one went)."""
    from core.graph_storage import DbWorkspaceClient
    from modules.knowledge.graph_service import get_graph_service

    ws = str(workspace_id)
    store = DbWorkspaceClient(ws)
    kept = [path for path in graph_artefacts() if not await _deleted(store, ws, path)]
    get_graph_service().invalidate_cache(ws)
    return kept


def import_shape_problem(graph_data: Any) -> Optional[str]:
    """Why ``graph_data`` (parsed JSON) is not a graph the import reads, or None: it must be an object with
    ``nodes``."""
    if not isinstance(graph_data, dict) or NODES not in graph_data:
        return NOT_A_GRAPH
    return None


def graph_work_runs(workspace_id: Any) -> bool:
    """Whether a build or an import of the workspace's graph runs now in this process."""
    from modules.knowledge.graph_service import get_graph_service

    ws = str(workspace_id)
    lock = get_graph_service()._build_locks.get(ws)
    return ws in _STARTED or (lock is not None and lock.locked())


async def _build(workspace_id: str) -> None:
    """The build ``start_build`` launched; the workspace is released when it ends, however it ends."""
    from modules.knowledge.graph_service import get_graph_service

    try:
        await get_graph_service().build_graph(workspace_id)
    finally:
        _STARTED.discard(workspace_id)


def _launch(workspace_id: str) -> Any:
    """Launch the build as a guarded background task (``core.utils.background_tasks.launch_guarded``)."""
    from core.utils.background_tasks import launch_guarded

    return launch_guarded(_build(workspace_id), subsystem=BUILD_SUBSYSTEM, operation=BUILD_OPERATION)


def start_build(workspace_id: Any) -> bool:
    """Start a build of the workspace's graph in the background: True when it started, False when a build or an
    import already runs (nothing is started)."""
    ws = str(workspace_id)
    if graph_work_runs(ws):
        return False
    _STARTED.add(ws)
    try:
        _launch(ws)
    except Exception:
        _STARTED.discard(ws)
        raise
    return True


__all__ = ["NOT_A_GRAPH", "delete_workspace_graph", "graph_artefacts", "graph_work_runs", "import_shape_problem",
           "start_build"]
