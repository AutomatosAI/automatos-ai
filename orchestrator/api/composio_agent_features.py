"""Composio: an agent's action switches for one app (PRD-36), on the caller's own agents only.

``/api/composio/agents/{agent_id}/apps/{app_name}/...``: read the switches, set some, or switch
every action of the app on or off. The switches (``agent_app_features``) are keyed by the agent
alone, so before anything is read or written the agent must be one of the caller's workspace's
(``core.auth.workspace_agent.workspace_agent_or_404``, the rule ``api/agents.py`` loads an agent
by): another workspace's agent, a marketplace or global one and one that does not exist all
answer the same 404. Reading takes the request context, as ``api/agents.py``'s agent reads do;
changing takes ``agents:update``. Plain ``def`` handlers over the synchronous session.
"""
from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from api.composio import ActionResponse
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_agent import workspace_agent_or_404
from core.auth.workspace_permission import require_workspace_permission
from core.composio.client import get_composio_client
from core.composio.gate import require_composio_allowed
from core.composio.models import BatchFeatureToggleRequest
from core.composio.tool_executor import ComposioToolExecutor
from core.database.database import get_db
from core.models.composio import AgentAppFeature

router = APIRouter(
    prefix="/api/composio",
    tags=["Composio"],
    dependencies=[Depends(require_composio_allowed)],
)

AGENTS_UPDATE = [Depends(require_workspace_permission("agents:update"))]


def _set_every_action(db: Session, ctx: RequestContext, agent_id: int, app_name: str, enabled: bool) -> int:
    """Switch every action the app offers on or off for one of the caller's agents; the count set."""
    workspace_agent_or_404(db, agent_id, ctx.workspace_id)
    actions = get_composio_client().get_app_actions(app_name.upper())
    updates = [{"action_name": a["name"], "enabled": enabled} for a in actions]
    return ComposioToolExecutor(db).batch_set_agent_actions(agent_id, app_name.upper(), updates)


@router.get("/agents/{agent_id}/apps/{app_name}/features", response_model=List[ActionResponse])
def get_agent_app_features(
    agent_id: int,
    app_name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> List[ActionResponse]:
    """The app's actions, each with whether this agent may use it (all of them until any is set)."""
    workspace_agent_or_404(db, agent_id, ctx.workspace_id)
    app = app_name.upper()
    actions = get_composio_client().get_app_actions(app)
    enabled_actions = set(ComposioToolExecutor(db).get_agent_enabled_actions(agent_id, app))
    has_config = db.query(AgentAppFeature).filter(
        AgentAppFeature.agent_id == agent_id,
        AgentAppFeature.app_name == app,
    ).count() > 0
    return [
        ActionResponse(
            name=action["name"],
            display_name=action.get("display_name", action["name"]),
            description=action.get("description"),
            app_name=app,
            parameters=action.get("parameters", {}),
            enabled=action["name"] in enabled_actions if has_config else True,
        )
        for action in actions
    ]


@router.put("/agents/{agent_id}/apps/{app_name}/features", dependencies=AGENTS_UPDATE)
def update_agent_app_features(
    agent_id: int,
    app_name: str,
    request: BatchFeatureToggleRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Set the named actions on or off for one of the caller's agents."""
    workspace_agent_or_404(db, agent_id, ctx.workspace_id)
    updates = [{"action_name": f.action_name, "enabled": f.enabled} for f in request.features]
    count = ComposioToolExecutor(db).batch_set_agent_actions(agent_id, app_name.upper(), updates)
    return {"updated": count, "app_name": app_name.upper()}


@router.post("/agents/{agent_id}/apps/{app_name}/enable-all", dependencies=AGENTS_UPDATE)
def enable_all_features(
    agent_id: int,
    app_name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Switch on every action of the app for one of the caller's agents."""
    count = _set_every_action(db, ctx, agent_id, app_name, enabled=True)
    return {"enabled": count, "app_name": app_name.upper()}


@router.post("/agents/{agent_id}/apps/{app_name}/disable-all", dependencies=AGENTS_UPDATE)
def disable_all_features(
    agent_id: int,
    app_name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Switch off every action of the app for one of the caller's agents."""
    count = _set_every_action(db, ctx, agent_id, app_name, enabled=False)
    return {"disabled": count, "app_name": app_name.upper()}


__all__ = ["router"]
