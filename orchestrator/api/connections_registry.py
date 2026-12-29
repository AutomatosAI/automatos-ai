"""PRD-322 Wave 1 (US-103) — Read-only unified connections registry route (``GET /api/v1/connections``)."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.connections.policy import AgentConnectionsResponse, list_effective_agent_connections
from core.connections.registry import ConnectionsListResponse, list_workspace_connections
from core.database.database import get_db
from core.models.core import Agent
from services.dashboards.telemetry.cluster_proxy import get_cluster_proxy_defaults_async

router = APIRouter(prefix="/api/v1/connections", tags=["connections"])


def _reject_sdk_key(ctx: RequestContext = Depends(get_request_context_hybrid)) -> None:
    if getattr(ctx, "auth_type", None) == "sdk_key":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Connections registry is for signed-in users, not API keys.",
        )


_READ_DEPS = [Depends(_reject_sdk_key), Depends(require_workspace_permission("playbooks:read"))]


async def _probe_cluster_defaults(workspace_id: Any) -> Optional[Dict[str, Any]]:
    if not (config.DASHBOARDS_ENABLED and config.DASHBOARD_TELEMETRY_ENABLED):
        return None
    try:
        return await get_cluster_proxy_defaults_async(workspace_id)
    except (OSError, RuntimeError, ValueError):
        return None


@router.get("", response_model=ConnectionsListResponse, dependencies=_READ_DEPS)
async def get_workspace_connections(
    category: Optional[str] = Query(None, max_length=64, description="Filter by domain_category"),
    capability: Optional[str] = Query(None, max_length=64, description="Filter by capability"),
    provider: Optional[str] = Query(None, max_length=64, description="Filter by provider_kind"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> ConnectionsListResponse:
    """List all non-LLM external connections for the caller's workspace (read-only, role-redacted)."""
    def _resolve_caller() -> tuple[bool, Optional[int]]:
        try:
            return (
                workspace_permission_granted(db, ctx, "workspace:manage"),
                resolve_user_pk(db, ctx),
            )
        finally:
            db.rollback()

    can_manage, viewer_user_id = await asyncio.to_thread(_resolve_caller)
    cluster_probe_result = await _probe_cluster_defaults(ctx.workspace_id) if can_manage else None

    return await asyncio.to_thread(
        list_workspace_connections,
        db,
        ctx.workspace_id,
        viewer_user_id=viewer_user_id,
        can_manage=can_manage,
        category=category,
        capability=capability,
        provider=provider,
        cluster_proxy_probe=(lambda: cluster_probe_result) if can_manage else None,
    )


@router.get("/agent/{agent_id}", response_model=AgentConnectionsResponse, dependencies=_READ_DEPS)
async def get_agent_connections(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> AgentConnectionsResponse:
    """List effective connections usable by ``agent_id`` in the caller's workspace (read-only, role-redacted)."""
    def _load() -> Optional[AgentConnectionsResponse]:
        try:
            owned = (
                db.query(Agent.id)
                .filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id)
                .first()
            )
            if owned is None:
                return None
            connections = list_effective_agent_connections(db, ctx.workspace_id, agent_id)
            return AgentConnectionsResponse(
                workspace_id=str(ctx.workspace_id),
                agent_id=agent_id,
                total=len(connections),
                connections=connections,
            )
        finally:
            db.rollback()

    result = await asyncio.to_thread(_load)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent not found")
    return result
