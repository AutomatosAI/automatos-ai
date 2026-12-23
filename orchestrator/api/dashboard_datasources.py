"""PRD-308 §5.1: workspace-scoped read-only telemetry datasource CRUD & probe routes.

Registered in ``router_manifest.py`` BEFORE ``api.dashboards`` so static
``/api/dashboards/datasources`` routes match before ``/api/dashboards/{dashboard_id}``.
All routes enforce ``DASHBOARDS_ENABLED`` + ``DASHBOARD_TELEMETRY_ENABLED`` (404 when off)
and ``NO_KEY`` (refusing server keys). Credential mutations additionally require
``require_step_up`` (PRD-277/PRD-295). A change or a delete that clears the feeds reading a datasource pushes
their cleared state to open dashboards after it commits (``purge_push.publish_purge``).
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from api.dashboards_common import MANAGE, MEMBER, NO_KEY, answered, caller_of, committed
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.dashboards.telemetry.cluster_proxy import get_cluster_proxy_defaults_async
from services.dashboards.telemetry.datasources import (
    DatasourceInUseError,
    NewDatasource,
    create_datasource,
    delete_datasource,
    list_datasources,
    load_datasource_snapshot,
    materialize_target_async,
    test_datasource_async,
    update_datasource,
)
from services.dashboards.telemetry.purge_push import publish_purge
from services.module_host.module_pages import PageProblem


def telemetry_enabled() -> None:
    """404 unless BOTH DASHBOARDS_ENABLED and DASHBOARD_TELEMETRY_ENABLED are on (D12)."""
    if not (config.DASHBOARDS_ENABLED and config.DASHBOARD_TELEMETRY_ENABLED):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")


STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
MEMBERS = [NO_KEY, Depends(require_workspace_permission(MEMBER))]
MANAGERS = [NO_KEY, Depends(require_workspace_permission(MANAGE))]
MANAGERS_STEP_UP = [NO_KEY, Depends(require_workspace_permission(MANAGE)), Depends(STEP_UP)]

router = APIRouter(
    prefix="/api/dashboards/datasources",
    tags=["dashboards"],
    dependencies=[Depends(telemetry_enabled)],
)


class CreateDatasourceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    engine: str
    base_url: str
    tenant_label: str
    tenant_values: List[str]
    auth_mode: str = "none"
    credential: Optional[str] = None
    credential_id: Optional[int] = None
    min_interval_seconds: Optional[int] = None
    is_enabled: bool = True
    allow_agent_read: Optional[bool] = None


class UpdateDatasourceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    base_url: Optional[str] = None
    auth_mode: Optional[str] = None
    credential: Optional[str] = None
    credential_id: Optional[int] = None
    tenant_label: Optional[str] = None
    tenant_values: Optional[List[str]] = None
    min_interval_seconds: Optional[int] = None
    is_enabled: Optional[bool] = None
    allow_agent_read: Optional[bool] = None


@router.get("/cluster-defaults", dependencies=MANAGERS)
async def get_telemetry_cluster_defaults(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return server-locked Enterprise cluster Prometheus defaults for this workspace (PRD-309 D5)."""
    def _caller():
        try:
            return caller_of(db, ctx)
        finally:
            db.rollback()

    caller = await asyncio.to_thread(_caller)
    return await get_cluster_proxy_defaults_async(caller.workspace_id)


@router.get("", dependencies=MEMBERS)
def get_telemetry_datasources(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List workspace telemetry datasources (credentials always redacted)."""
    caller = caller_of(db, ctx)
    return answered(lambda: {"datasources": list_datasources(db, caller.workspace_id)})


async def _prefetch_cluster_defaults(
    db: Session,
    ctx: RequestContext,
    *,
    requested_mode: Optional[str],
    datasource_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if requested_mode not in (None, "cluster_proxy"):
        return None

    def _read_context():
        try:
            caller = caller_of(db, ctx)
            if requested_mode == "cluster_proxy":
                return caller, True
            if datasource_id is None:
                return caller, False
            snap = load_datasource_snapshot(db, caller.workspace_id, datasource_id)
            return caller, snap.auth_mode == "cluster_proxy"
        except PageProblem:
            return None, False
        finally:
            db.rollback()

    caller, needs_cluster = await asyncio.to_thread(_read_context)
    if caller is None or not needs_cluster:
        return None
    return await get_cluster_proxy_defaults_async(caller.workspace_id)


@router.post("", status_code=status.HTTP_201_CREATED, dependencies=MANAGERS_STEP_UP)
async def post_telemetry_datasource(
    body: CreateDatasourceBody,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Create a workspace-scoped telemetry datasource (requires workspace:manage + step-up)."""
    spec = NewDatasource(
        name=body.name,
        engine=body.engine,
        base_url=body.base_url,
        tenant_label=body.tenant_label,
        tenant_values=body.tenant_values,
        auth_mode=body.auth_mode,
        credential=body.credential,
        credential_id=body.credential_id,
        min_interval_seconds=body.min_interval_seconds,
        is_enabled=body.is_enabled,
        allow_agent_read=body.allow_agent_read,
    )
    mode = (body.auth_mode or "").strip().lower()
    cluster_defaults = await _prefetch_cluster_defaults(db, ctx, requested_mode=mode)
    return await asyncio.to_thread(
        lambda: committed(db, lambda: create_datasource(db, caller_of(db, ctx), spec, cluster_defaults=cluster_defaults))
    )


@router.patch("/{datasource_id}", dependencies=MANAGERS_STEP_UP)
async def patch_telemetry_datasource(
    datasource_id: str,
    body: UpdateDatasourceBody,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Update a telemetry datasource; omitted credential keeps existing secret, explicit null clears it."""
    patch = body.model_dump(exclude_unset=True)
    requested_mode = (patch.get("auth_mode") or "").strip().lower() if patch.get("auth_mode") else None
    cluster_defaults = await _prefetch_cluster_defaults(
        db, ctx, requested_mode=requested_mode, datasource_id=datasource_id
    )
    caller = await asyncio.to_thread(caller_of, db, ctx)
    answer = await asyncio.to_thread(
        lambda: committed(
            db,
            lambda: update_datasource(db, caller, datasource_id, patch, cluster_defaults=cluster_defaults),
        )
    )
    await publish_purge(caller.workspace_id, answer["id"])
    return answer


def _deleted(db: Session, ctx: RequestContext, datasource_id: str, force: bool) -> Tuple[Dict[str, Any], Any]:
    """Delete the datasource and commit: its answer and the caller's workspace; 409 listing dependent dashboards
    unless ``force``, and a ``PageProblem``'s status and sentence, both rolled back."""
    try:
        caller = caller_of(db, ctx)
        result = delete_datasource(db, caller, datasource_id, force=force)
        db.commit()
        return result, caller.workspace_id
    except DatasourceInUseError as conflict:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": str(conflict),
                "dependent_dashboards": conflict.dependent_dashboards,
            },
        ) from None
    except PageProblem as problem:
        db.rollback()
        raise HTTPException(status_code=problem.status, detail=problem.message) from None


@router.delete("/{datasource_id}", dependencies=MANAGERS_STEP_UP)
async def delete_telemetry_datasource(
    datasource_id: str,
    force: bool = Query(False),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Delete a telemetry datasource; 409 listing dependent dashboards unless force=true. Its feeds' cleared state
    is pushed to open dashboards after the commit (``purge_push``)."""
    result, workspace_id = await asyncio.to_thread(_deleted, db, ctx, datasource_id, force)
    await publish_purge(workspace_id, result["id"])
    return result


@router.post("/{datasource_id}/test", dependencies=MANAGERS)
async def post_test_telemetry_datasource(
    datasource_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Run a pinned, read-only D7 metadata probe against the datasource."""
    def _load():
        try:
            caller = caller_of(db, ctx)
            return load_datasource_snapshot(db, caller.workspace_id, datasource_id)
        finally:
            db.rollback()  # release Postgres transaction before external vault & telemetry HTTP

    try:
        snapshot = await asyncio.to_thread(_load)
        target = await materialize_target_async(snapshot)
    except PageProblem as problem:
        raise HTTPException(status_code=problem.status, detail=problem.message) from None
    return await test_datasource_async(target)
