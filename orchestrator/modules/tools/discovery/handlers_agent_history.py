"""PRD-299 wave 4: the agents' org chart, an agent's Mission history and an agent's usage, for every caller.

Each reads what its REST route reads, through the same function:

- ``get_agent_org_chart``: ``services.agent_org_chart.org_chart`` (``GET /api/agents/org-chart``);
- ``get_agent_mission_history``: ``services.agent_mission_history.mission_history``
  (``GET /api/agents/{id}/mission-history``), with the latest ``limit`` steps (1 to 10, 10 by default);
- ``get_agent_usage``: ``services.agent_usage_view`` (``GET /api/agents/{id}/model-usage`` and
  ``GET /api/agents/{id}/performance``, in one answer). An agent with no stored figures answers no score
  (``overall_score`` None), where the performance route answers 85. The in-process runtime status is read as
  the route reads it, off a server key's turn only.

The database work runs in the threadpool. A read that fails is logged and answered with one sentence. On a server
key's turn the Mission history and the usage are read as its key reads them (``mission_history_key_view``,
``agent_usage_key_view``); the org chart is ``agents:read``'s own record and is read whole.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery import agent_usage_key_view, mission_history_key_view
from modules.tools.discovery.agent_read_args import AGENT_ID, NOT_FOUND, agent_number, agent_of, bounded_limit

logger = logging.getLogger(__name__)

CHART_UNREAD = "The org chart could not be read just now. Try again later."
HISTORY_UNREAD = "The agent's Mission history could not be read just now. Try again later."
USAGE_UNREAD = "The agent's usage could not be read just now. Try again later."
RECENT_MOST = 10


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


async def get_agent_org_chart(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's active agents as an org chart: nodes, reporting lines and teams."""
    from services.agent_org_chart import org_chart

    try:
        chart = await run_in_threadpool(org_chart, db, workspace_id)
    except Exception:  # noqa: BLE001 — logged; answered with one sentence
        logger.exception("[agent-history] the org chart of workspace %s could not be read", workspace_id)
        return _failed(CHART_UNREAD)
    return {"success": True, **chart}


def _history(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    from services.agent_mission_history import RECENT_DEFAULT, mission_history

    agent_id, refusal = agent_number(params.get(AGENT_ID))
    limit, too_many = bounded_limit(params.get("limit"), RECENT_DEFAULT, RECENT_MOST)
    if refusal or too_many:
        return _failed(refusal or too_many)
    agent = agent_of(db, workspace_id, agent_id)
    if agent is None:
        return _failed(NOT_FOUND)
    return {"success": True, "agent_name": agent.name, **mission_history(db, workspace_id, agent_id, limit)}


@mission_history_key_view.reads_as_a_key  # PRD-299: a key reads names and tokens only with their scopes
async def get_agent_mission_history(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """One agent's Mission figures and its latest Mission steps."""
    try:
        return await run_in_threadpool(_history, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; answered with one sentence
        logger.exception("[agent-history] an agent's Mission history could not be read")
        return _failed(HISTORY_UNREAD)


def _usage_agent(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Any:
    """(the agent, None) or (None, the refusal's sentence)."""
    agent_id, refusal = agent_number(params.get(AGENT_ID))
    if refusal:
        return None, refusal
    agent = agent_of(db, workspace_id, agent_id)
    return (agent, None) if agent is not None else (None, NOT_FOUND)


async def _runtime_status(agent: Any) -> Optional[Dict[str, Any]]:
    """The agent's in-process runtime status as the performance route reads it; on a server key's turn none is
    read (the runtime is not the key's to read). A status that cannot be read is the row's own."""
    from core.security.surface import server_key_turn

    if server_key_turn():
        return {}
    from api.agent_endpoints import get_agent_factory

    try:
        return await get_agent_factory().get_agent_status(agent.id) or {}
    except Exception:  # noqa: BLE001 — logged; the row's status stands in, as on the route
        logger.exception("[agent-history] the runtime status of agent %s could not be read", agent.id)
        return {"status": agent.status}


@agent_usage_key_view.reads_as_a_key  # PRD-299: a key reads the documented totals and figures only
async def get_agent_usage(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """One agent's stored usage totals and performance figures, in one answer."""
    from services.agent_usage_view import model_usage_of, performance_of

    try:
        agent, refusal = await run_in_threadpool(_usage_agent, db, workspace_id, dict(params or {}))
        if refusal:
            return _failed(refusal)
        status = await _runtime_status(agent)
    except Exception:  # noqa: BLE001 — logged; answered with one sentence
        logger.exception("[agent-history] an agent's usage could not be read")
        return _failed(USAGE_UNREAD)
    return {"success": True, **model_usage_of(agent.id, agent),
            **performance_of(agent.id, agent, status, no_metrics_score=None)}


__all__ = ["CHART_UNREAD", "HISTORY_UNREAD", "RECENT_MOST", "USAGE_UNREAD", "get_agent_mission_history",
           "get_agent_org_chart", "get_agent_usage"]
