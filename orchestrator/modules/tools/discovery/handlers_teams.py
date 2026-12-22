"""PRD-299 wave 4: ``platform_list_teams``, the workspace's teams as ``GET /api/teams`` lists them.

The one function both read is ``core.team_access.list_teams``: every Team row of the workspace, by canonical
name, each with its id, name and canonical name. A row names no person and no document, so every caller reads
it whole, a server key holding ``team:read`` included. A listing that fails is logged and answered with one
sentence.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

TEAMS_UNREAD = "The workspace's teams could not be read just now. Try again later."


def _teams(db: Any, workspace_id: Any) -> List[Dict[str, Any]]:
    from core.team_access import list_teams

    return [{"id": team.id, "name": team.name, "normalized_name": team.normalized_name}
            for team in list_teams(db, workspace_id)]


async def list_teams(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's teams: ``{"teams": [{id, name, normalized_name}], "count"}``."""
    try:
        teams = await run_in_threadpool(_teams, db, workspace_id)
    except Exception:  # noqa: BLE001 — logged; answered with one sentence
        logger.exception("[teams] the teams of workspace %s could not be read", workspace_id)
        return {"success": False, "error": TEAMS_UNREAD}
    return {"success": True, "teams": teams, "count": len(teams)}


__all__ = ["TEAMS_UNREAD", "list_teams"]
