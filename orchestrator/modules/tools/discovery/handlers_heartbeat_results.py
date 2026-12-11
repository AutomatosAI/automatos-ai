"""PRD-299 wave 4: ``platform_list_heartbeat_results`` (``GET /api/activity/agent-reports``).

The latest heartbeat run of each agent, as the Command Center's panel reads it, through the route's own function
(``services.activity_service.ActivityService.get_agent_reports``): the agents the call names by ``agent_ids``, or
those that ran most recently. Only the workspace's own agents are read. A server key's turn reads the answer
through ``heartbeat_results_key_view``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.heartbeat_results_key_view import (AGENT_IDS_REFUSED, MOST_AGENTS, RESULTS_UNREAD,
                                                                reads_as_a_key)

logger = logging.getLogger(__name__)


def _agent_id(said: Any) -> Optional[int]:
    """A whole number of at least 1 (an integer, or one written in digits); None for anything else."""
    if isinstance(said, bool):
        return None
    if isinstance(said, int):
        return said if said >= 1 else None
    text = str(said).strip() if isinstance(said, str) else ""
    return int(text) if text.isdigit() and int(text) >= 1 else None


def agent_ids_said(said: Any) -> Tuple[Optional[List[int]], bool]:
    """(the agent ids the call names, or None for none named; whether the call is refused for them)."""
    if said is None or said == []:
        return None, False
    if not isinstance(said, list) or len(said) > MOST_AGENTS:
        return None, True
    ids = [_agent_id(each) for each in said]
    if any(found is None for found in ids):
        return None, True
    return list(dict.fromkeys(ids)), False


@reads_as_a_key  # PRD-299 wave 4: no file path, and a failed run's words as one sentence, for a key
async def list_heartbeat_results(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Each agent's latest heartbeat run (see the module)."""
    from services.activity_service import ActivityService

    ids, refused = agent_ids_said(params.get("agent_ids"))
    if refused:
        return {"success": False, "error": AGENT_IDS_REFUSED}
    try:
        found = ActivityService(db, workspace_id).get_agent_reports(agent_ids=ids)
    except Exception:  # noqa: BLE001 — logged; the caller reads one fixed sentence
        logger.exception("[platform_list_heartbeat_results] could not read the runs of %s", workspace_id)
        return {"success": False, "error": RESULTS_UNREAD}
    results = list(found.get("reports") or [])
    return {"success": True, "results": results, "count": len(results)}


__all__ = ["agent_ids_said", "list_heartbeat_results"]
