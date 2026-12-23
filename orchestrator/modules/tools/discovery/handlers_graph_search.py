"""PRD-299 Wave 4: ``platform_graph_search_nodes``, the Knowledge Graph's label search as a platform action.

It calls the function ``GET /api/knowledge/graph/search`` calls (``GraphifyService.search_nodes``: exact matches
first, then those that start with the text, then those that contain it, the better connected first), over the
caller's view of the graph, as every other graph read is filtered (``handlers_graph._get_filtered_graph``): an agent
with a team searches its team's view, a room's or a server key's turn the shared view (``graph_key_view``), and Auto
the whole graph. The graph is filtered before the search, so the ranking never counts a node outside the view.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

QUERY_MAX = 200
LIMIT_DEFAULT, LIMIT_MOST = 25, 100
QUERY_REFUSED = f"query is required: text of 1 to {QUERY_MAX} characters."
NO_GRAPH = "No knowledge graph built for this workspace yet."  # the graph reads' own words
SEARCH_FAILED = "The Knowledge Graph could not be searched just now. Try again later."


def _limit(params: Dict[str, Any]) -> int:
    """``limit`` held to 1..100; the route's default of 25 when it is not a whole number."""
    raw = params.get("limit")
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        return LIMIT_DEFAULT
    try:
        return max(1, min(LIMIT_MOST, int(raw)))
    except ValueError:
        return LIMIT_DEFAULT


async def handle_graph_search_nodes(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Knowledge Graph concepts whose label matches ``query``, within the caller's view: each with its id, label,
    file type and community id."""
    from modules.tools.discovery.handlers_graph import _get_filtered_graph, _get_service, _resolve_agent_team

    raw = params.get("query")
    query = raw.strip() if isinstance(raw, str) else ""
    if not query or len(query) > QUERY_MAX:
        return {"success": False, "error": QUERY_REFUSED}
    try:
        service = _get_service()
        graph = await service.load_graph(str(workspace_id))
        if graph is None:
            return {"success": False, "error": NO_GRAPH}
        view = _get_filtered_graph(graph, _resolve_agent_team(db, params.get("_agent_id")))
        matches = await service.search_nodes(view, query, limit=_limit(params))
    except Exception:
        logger.exception("graph_search_nodes failed for workspace %s", workspace_id)
        return {"success": False, "error": SEARCH_FAILED}
    return {"success": True, "query": query, "match_count": len(matches), "matches": matches}


__all__ = ["NO_GRAPH", "QUERY_REFUSED", "SEARCH_FAILED", "handle_graph_search_nodes"]
