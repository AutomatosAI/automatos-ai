

"""
Tools API (Rewrite)

This router is the new source-of-truth for the Tools page.
It serves marketplace metadata from local cache tables for fast loads.
"""

from __future__ import annotations

import hmac
import logging
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from core import editions
from core.auth import person as people
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.super_admin import require_system_admin
from core.auth.workspace_permission import require_workspace_permission
from core.composio.bootstrap import in_flight_sync_job
from core.composio.client import composio_available, composio_unavailable_reason, get_composio_client
from core.composio.entity_manager import EntityManager
from core.composio.pending_connections import CONNECTED, PENDING, is_pending
from core.composio.workspace_apps import agents_by_app, cached_triggers, needs_connecting
from api.composio_connection_state import settle_connection
from core.database.database import get_db
from core.models.composio_cache import ComposioActionCache, ComposioAppCache, ComposioStatsCache, ComposioSyncJob
from core.workspaces.audit_route import records
from services.metadata_sync_service import MetadataSyncService, failed_job_reason
from config import config

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/tools", tags=["Tools"])


# The caller's active member row, by the users.id their Clerk ID names (core.auth.person).
_MEMBER_ROLE_SQL = ("SELECT wm.role FROM workspace_members wm WHERE wm.workspace_id = :ws_id "
                    "AND wm.user_id = {person} AND wm.is_active = true LIMIT 1")


def _assert_workspace_admin(ctx: RequestContext, db: Session = None) -> None:
    """Raise 403 unless the user has admin or owner role.

    Checks workspace_members.role (DB truth) first, falls back to
    Clerk JWT claims. Clerk tokens don't carry workspace-level roles,
    so the DB check is needed for workspace owners/admins.
    """
    # 1. Check DB workspace membership role (source of truth)
    if db and ctx.workspace_id and ctx.user:
        clerk_id = getattr(ctx.user, 'clerk_user_id', None)
        if clerk_id:
            row = db.execute(*people.person_statement(
                _MEMBER_ROLE_SQL, people.by_clerk_id(clerk_id), ws_id=str(ctx.workspace_id),
            )).first()
            if row and row[0] in ('admin', 'owner'):
                return

    # 2. Fallback: Clerk JWT role (for super_admin accounts)
    role = getattr(ctx.user, 'role', 'user') if ctx.user else 'user'
    system_role = getattr(ctx.user, 'system_role', 'user') if ctx.user else 'user'
    if role in ('admin', 'owner') or system_role in ('admin', 'super_admin'):
        return

    raise HTTPException(status_code=403, detail="Insufficient permissions")

INTERNAL_APP_NAMES = {"RAG", "MEMORY", "NL2SQL", "CODEGRAPH"}


class AppOut(BaseModel):
    id: int
    app_name: str
    display_name: str
    description: Optional[str] = None
    logo_url: Optional[str] = None
    categories: List[str] = Field(default_factory=list)
    auth_schemes: List[str] = Field(default_factory=list)
    action_count: int = 0
    trigger_count: int = 0
    status: str = "ACTIVE"
    is_connected: bool = False
    triggers: List[Dict[str, Any]] = Field(default_factory=list)  # Include triggers in response


class MarketplaceOut(BaseModel):
    apps: List[AppOut]
    total_apps: int
    total_actions: int
    categories: Dict[str, Any]
    last_synced: Optional[str] = None


class StatsOut(BaseModel):
    total_apps: int
    total_actions: int
    connected_apps: int
    categories: Dict[str, Any]
    last_synced: Optional[str] = None


class IntegrationsStatusOut(BaseModel):
    """PRD-233 S2 — honest integration state for the Tools page."""
    available: bool
    reason: Optional[str] = None
    key_configured: bool
    apps_cached: int
    last_sync: Optional[str] = None
    # Latest composio_sync_jobs row: running | completed | failed | None (never synced).
    sync_status: Optional[str] = None
    # Why that sync failed, when the reason is one for people (Composio rejected the key).
    sync_error: Optional[str] = None
    # True when the install's edition policy turns Composio off by design (e.g. Enterprise default).
    edition_disabled: bool = False
    # True when in-boundary Custom Connectors (PRD-275 / PRD-295 partner packs) are enabled.
    partner_tools_enabled: bool = False


def _marketplace_connected_set(db: Session, workspace_id: Any) -> set:
    """The workspace's active app names, read from the DB only (no Composio calls)."""
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(workspace_id)
    connected_set = set()
    if entity:
        connections = entity_manager.get_entity_connections(entity["id"])
        # Just read active connections from DB - no API calls
        connected_set = {
            (c.get("app_name") or "").upper()
            for c in connections
            if (c.get("status") or "").lower() == "active"
        }
    return connected_set


def _marketplace_apps_query(db: Session, category: Optional[str], search: Optional[str], left_out: frozenset = frozenset()):
    """Cache-only marketplace (no live fallback). Internal tools never appear here, nor the
    ``left_out`` apps (the connected ones, when the caller asks: PRD-286 §4.3)."""
    q = db.query(ComposioAppCache).filter(
        ComposioAppCache.status == "ACTIVE",
        ~ComposioAppCache.app_name.in_(INTERNAL_APP_NAMES),
    )
    if left_out:
        q = q.filter(~func.upper(ComposioAppCache.app_name).in_(sorted(left_out)))
    if category:
        q = q.filter(ComposioAppCache.categories.contains([category]))
    if search:
        st = f"%{search}%"
        q = q.filter(
            (ComposioAppCache.display_name.ilike(st))
            | (ComposioAppCache.app_name.ilike(st))
            | (ComposioAppCache.description.ilike(st))
        )
    return q


def _marketplace_app_out(a: ComposioAppCache, connected_set: set) -> AppOut:
    """One marketplace app, with its triggers from app_metadata."""
    # Extract triggers from app_metadata JSONB field
    meta = a.app_metadata or {}
    triggers = meta.get("triggers") or []

    # If triggers are missing but trigger_count > 0, log a warning
    # This indicates triggers weren't synced properly
    if not triggers and a.trigger_count > 0:
        logger.warning(
            f"App {a.app_name} has trigger_count={a.trigger_count} but no triggers in metadata. "
            f"Re-sync may be needed: POST /api/tools/sync"
        )

    return AppOut(
        id=a.id,
        app_name=a.app_name,
        display_name=a.display_name,
        description=a.description,
        logo_url=a.logo_url,
        categories=a.categories or [],
        auth_schemes=a.auth_schemes or [],
        action_count=a.action_count or 0,
        trigger_count=a.trigger_count or 0,
        status=a.status,
        is_connected=a.app_name.upper() in connected_set,
        triggers=triggers,  # Include triggers array
    )


@router.get("/marketplace", response_model=MarketplaceOut)
def marketplace(
    category: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    exclude_connected: bool = Query(False, description="Leave out the apps this workspace has connected"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    # Connected apps for this workspace (from DB ONLY - no API calls)
    # PERFORMANCE FIX: Removed pending connection sync from page loads.
    # Pending connections are now only synced:
    # 1. After OAuth callback (in composio.py)
    # 2. Via manual refresh endpoint
    # This eliminates 48+ Composio API calls on every page load.
    connected_set = _marketplace_connected_set(db, ctx.workspace_id)

    # Read stats from composio_stats_cache (populated by /api/tools/sync)
    stats_rows = db.query(ComposioStatsCache).all()
    stats = {r.stat_key: r.stat_value for r in stats_rows}
    last_synced = (stats.get("last_full_sync") or {}).get("timestamp")

    left_out = frozenset(connected_set) if exclude_connected else frozenset()
    q = _marketplace_apps_query(db, category, search, left_out)  # filtered before the count and the page
    total_apps = q.count()
    apps = (
        q.order_by(ComposioAppCache.action_count.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    # Build response with triggers from app_metadata
    apps_out = [_marketplace_app_out(a, connected_set) for a in apps]

    return MarketplaceOut(
        apps=apps_out,
        total_apps=total_apps,
        total_actions=(stats.get("total_actions") or {}).get("count", 0),
        categories=stats.get("categories") or {},
        last_synced=last_synced,
    )


@router.get("/stats", response_model=StatsOut)
def stats(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    stats_rows = db.query(ComposioStatsCache).all()
    stats = {r.stat_key: r.stat_value for r in stats_rows}

    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    connected = 0
    if entity:
        connected = sum(
            1
            for c in entity_manager.get_entity_connections(entity["id"])
            if (c.get("status") or "").lower() == "active"
        )

    return StatsOut(
        total_apps=(stats.get("total_apps") or {}).get("count", 0),
        total_actions=(stats.get("total_actions") or {}).get("count", 0),
        connected_apps=connected,
        categories=stats.get("categories") or {},
        last_synced=(stats.get("last_full_sync") or {}).get("timestamp"),
    )


@router.get("/integrations/status", response_model=IntegrationsStatusOut)
def integrations_status(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Whether Composio integrations can run here — and why not when they can't.

    ``available`` is the SAME predicate the tool router uses to decide whether
    Composio tools are offered at all (PRD-233 S2), so the Tools page and the
    model always agree. ``apps_cached`` / ``last_sync`` describe the local
    catalogue (``composio_apps_cache``), which syncs itself on the first keyed
    boot.
    """
    apps_cached = db.query(func.count(ComposioAppCache.id)).scalar() or 0
    last_sync_row = (
        db.query(ComposioStatsCache)
        .filter(ComposioStatsCache.stat_key == "last_full_sync")
        .first()
    )
    last_sync = (last_sync_row.stat_value or {}).get("timestamp") if last_sync_row else None
    latest_job = (
        db.query(ComposioSyncJob)
        .order_by(ComposioSyncJob.started_at.desc())
        .first()
    )
    return IntegrationsStatusOut(
        available=composio_available(),
        reason=composio_unavailable_reason(),
        key_configured=bool(config.COMPOSIO_API_KEY),
        apps_cached=int(apps_cached),
        last_sync=last_sync,
        sync_status=latest_job.status if latest_job else None,
        sync_error=failed_job_reason(latest_job),
        edition_disabled=not editions.current().calls_composio,
        partner_tools_enabled=bool(config.PARTNER_TOOLS_ENABLED),
    )


def _settle_row(entity_manager, client, entity, conn: Dict[str, Any], workspace_id: Any) -> Dict[str, Any]:
    """One pending row settled against Composio (F258), with what becoming connected
    runs (PRD-286 R8); the row as it was on a failure."""
    app_name = conn.get("app_name", "")
    alias = (conn.get("alias") or "default").strip().lower()
    try:
        settled = (
            settle_connection(entity_manager, client, entity, app_name, workspace_id, alias=alias)
            if alias != "default"
            else settle_connection(entity_manager, client, entity, app_name, workspace_id)
        )
    except Exception:
        logger.exception(f"[CONNECTED_APPS] Pending sync failed for {app_name} ({alias})")
        return conn
    if settled.status == PENDING:
        return conn
    logger.info(f"[CONNECTED_APPS] Synced {app_name} ({alias}) from pending → {settled.status}")
    return {**conn, "status": settled.status, "connection_id": settled.connection_id}


def _with_pending_settled(entity_manager, entity, connections: List[Dict[str, Any]], workspace_id: Any) -> List[Dict[str, Any]]:
    """The workspace's connections, each pending one settled. Only pending rows cost a
    Composio call."""
    if not entity.get("composio_entity_id") or not any(is_pending(c) for c in connections):
        return connections
    client = get_composio_client()
    return [_settle_row(entity_manager, client, entity, c, workspace_id) if is_pending(c) else c for c in connections]


def _connected_app_entry(db: Session, c: Dict[str, Any], cached: Optional[ComposioAppCache],
                         agents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One app of the Tools page's connected list: the row, enriched from the catalogue cache,
    with this workspace's agents that have it assigned and switched on (named on Disconnect)."""
    app_name = (c.get("app_name") or "").upper()
    action_count = cached.action_count if cached else 0
    if action_count == 0:
        action_count = db.query(ComposioActionCache).filter(ComposioActionCache.app_name == app_name).count()
    return {
        "id": cached.id if cached else None,
        "app_name": app_name,
        "status": c.get("status"),  # always 'active': only connected apps are listed (PRD-286 R7)
        "connected_at": c.get("connected_at"),
        "connection_id": c.get("connection_id"),
        "display_name": cached.display_name if cached else app_name,
        "description": cached.description if cached else None,
        "logo_url": cached.logo_url if cached else None,
        "categories": cached.categories if cached else [],
        "action_count": action_count,
        "trigger_count": cached.trigger_count if cached else 0,
        "triggers": cached_triggers(cached),  # read as each needs_connecting entry reads them
        "agents": list(agents),
    }


def _workspace_apps(db: Session, connections: List[Dict[str, Any]], workspace_id: Any) -> Dict[str, Any]:
    """The workspace's connected apps (``active`` rows only, PRD-286 R7), each with the agents
    that can use it (ticked or inheriting every app, PRD-318 US-302.1), and the apps its agents
    need that are not connected (``needs_connecting``, keeping explicit ``agents_by_app``)."""
    from core.composio.workspace_apps import agents_who_can_use_apps

    shown = [c for c in connections if (c.get("status") or "").lower() == CONNECTED and c.get("app_name")]
    app_names = sorted({(c.get("app_name") or "").upper() for c in shown})
    cache = {a.app_name: a for a in db.query(ComposioAppCache).filter(ComposioAppCache.app_name.in_(app_names)).all()}
    assigned = agents_by_app(db, workspace_id)
    effective = agents_who_can_use_apps(db, workspace_id, app_names)
    out = [
        _connected_app_entry(
            db,
            c,
            cache.get((c.get("app_name") or "").upper()),
            [{"id": a["id"], "name": a["name"]} for a in effective.get((c.get("app_name") or "").upper(), [])],
        )
        for c in shown
    ]
    waiting = needs_connecting(db, workspace_id, connected=set(app_names), agents=assigned)
    return {"apps": out, "total": len(out), "needs_connecting": waiting}


@router.get("/connected")
def connected(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """The workspace's connected apps for the Tools page, and the apps its agents need that are
    not connected. Each pending row is settled from Composio first (F258), so a sign-in whose
    callback was missed is listed once Composio reports it ACTIVE.

    A plain ``def`` (F257): settling asks Composio, a synchronous SDK call, so FastAPI
    runs the route in its threadpool and the event loop never waits on it.
    """
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    connections: List[Dict[str, Any]] = []
    if entity:
        connections = _with_pending_settled(
            entity_manager, entity, entity_manager.get_entity_connections(entity["id"]), ctx.workspace_id,
        )
    return _workspace_apps(db, connections, ctx.workspace_id)


@router.get("/{app_name}/actions")
def app_actions(
    app_name: str,
    response: Response,
    search: Optional[str] = Query(None),
    include_meta: bool = Query(False),
    # NOTE: Many apps (e.g., GitHub) exceed 500 actions.
    # Default higher so UI can show "all actions" without implementing pagination first.
    limit: int = Query(5000, ge=1, le=20000),
    offset: int = Query(0, ge=0),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Get actions for an app with enabled state for this workspace (PRD-318 US-101)."""
    from core.composio.workspace_action_switches import (
        LEGACY_REVIEW_HEADER,
        disabled_actions_from_config,
        has_legacy_unreviewed_switches,
    )
    from core.models.tool_assignments import WorkspaceToolConfig

    q = db.query(ComposioActionCache).filter(ComposioActionCache.app_name == app_name.upper())
    if search:
        st = f"%{search}%"
        q = q.filter(
            (ComposioActionCache.action_name.ilike(st))
            | (ComposioActionCache.display_name.ilike(st))
            | (ComposioActionCache.description.ilike(st))
        )

    config = (
        db.query(WorkspaceToolConfig)
        .filter(WorkspaceToolConfig.workspace_id == ctx.workspace_id, WorkspaceToolConfig.tool_id == app_name.lower())
        .first()
    )
    disabled_actions = disabled_actions_from_config(config, app_name)
    legacy_review = has_legacy_unreviewed_switches(config)
    if legacy_review:
        response.headers[LEGACY_REVIEW_HEADER] = "true"

    rows = q.order_by(ComposioActionCache.action_name.asc()).offset(offset).limit(limit).all()
    out: List[Dict[str, Any]] = [
        _app_action_row(a, app_name, disabled_actions, legacy_review) for a in rows
    ]
    if include_meta:
        return {"actions": out, "legacy_switches_unreviewed": legacy_review, "disabled_actions": sorted(disabled_actions)}
    return out


def _app_action_row(a: ComposioActionCache, app_name: str, disabled_actions: set[str], legacy_review: bool) -> Dict[str, Any]:
    from core.composio.workspace_action_switches import is_action_disabled

    row: Dict[str, Any] = {
        "name": a.action_name,
        "display_name": a.display_name,
        "description": a.description,
        "app_name": a.app_name,
        "parameters": a.parameters or {},
        "enabled": not is_action_disabled(disabled_actions, app_name, a.action_name),
    }
    if legacy_review:
        row["legacy_switches_unreviewed"] = True
    return row


@router.get("/{app_name}/triggers")
def app_triggers(
    app_name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Get triggers for an app.

    Triggers are synced into `composio_apps_cache.metadata["triggers"]` during `/api/tools/sync`.
    This avoids schema changes while still exposing all Composio trigger types in the UI.
    """
    cached = db.query(ComposioAppCache).filter(ComposioAppCache.app_name == app_name.upper()).first()
    if not cached:
        return []
    meta = cached.app_metadata or {}
    triggers = meta.get("triggers") or []
    return triggers if isinstance(triggers, list) else []


@router.post("/{app_name}/actions", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def save_app_actions(
    app_name: str,
    payload: Dict[str, Any],
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Persist switched-off actions (``disabled_actions``) for an app in this workspace (PRD-318 US-101)."""
    from core.composio.workspace_action_switches import (
        DISABLED_ACTIONS_KEY,
        LEGACY_ENABLED_ACTIONS_KEY,
        resolve_disabled_actions_payload,
    )
    from core.models.tool_assignments import WorkspaceToolConfig

    app_upper = app_name.upper()
    clean_tool_id = app_name.lower()
    cached_rows = db.query(ComposioActionCache.action_name).filter(ComposioActionCache.app_name == app_upper).all()
    try:
        disabled_actions, enabled_count = resolve_disabled_actions_payload(
            app_upper, payload, (name for (name,) in cached_rows if name)
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    config = (
        db.query(WorkspaceToolConfig)
        .filter(WorkspaceToolConfig.workspace_id == ctx.workspace_id, WorkspaceToolConfig.tool_id == clean_tool_id)
        .first()
    )
    if not config:
        db.add(WorkspaceToolConfig(
            workspace_id=ctx.workspace_id,
            tool_id=clean_tool_id,
            display_name=app_name,
            enabled=True,
            configuration={DISABLED_ACTIONS_KEY: disabled_actions},
        ))
    else:
        current_config = dict(config.configuration or {})
        current_config[DISABLED_ACTIONS_KEY] = disabled_actions
        current_config.pop(LEGACY_ENABLED_ACTIONS_KEY, None)
        config.configuration = current_config
        config.enabled = True

    db.commit()
    return {
        "status": "success",
        "enabled_count": enabled_count,
        "disabled_count": len(disabled_actions),
        "app_name": app_upper,
    }


@router.get("")
@router.get("/")
def tools_index(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """The obvious call. ``GET /api/tools`` 404'd on night 1 (2026-09-18) — every
    sub-path existed and the collection root did not — so anything that tried the
    natural URL first got nothing and had to guess.

    Returns this workspace's connected apps (``active`` only, PRD-286 R7, read from the
    database without asking Composio) and the apps its agents need connected, the same
    shape as ``/connected``, plus the routes that answer the narrower questions.
    """
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    connections = entity_manager.get_entity_connections(entity["id"]) if entity else []
    return {
        **_workspace_apps(db, connections, ctx.workspace_id),
        "routes": {
            "connected": "/api/tools/connected",
            "marketplace": "/api/tools/marketplace",
            "actions": "/api/tools/{app_name}/actions",
            "triggers": "/api/tools/{app_name}/triggers",
            "stats": "/api/tools/stats",
        },
    }


@router.get("/debug/connections")
def debug_connections(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    DEBUG: Show all connection records for this workspace
    """
    _assert_workspace_admin(ctx, db)
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    if not entity:
        return {"connections": [], "total": 0}

    connections = entity_manager.get_entity_connections(entity["id"])

    # Format for readability
    formatted = []
    for conn in connections:
        formatted.append({
            "app_name": conn.get("app_name"),
            "status": conn.get("status"),
            "created_at": str(conn.get("created_at")),
            "connected_at": str(conn.get("connected_at")) if conn.get("connected_at") else None,
            "connection_id": conn.get("connection_id")
        })

    return {
        "workspace_id": str(ctx.workspace_id),
        "entity_id": entity["id"],
        "connections": formatted,
        "total": len(formatted)
    }


# REMOVED: debug/connections/{app_name}, cleanup-pending, debug/cleanup
# These endpoints destructively deleted user connection records.
# A temporary status blip (OAuth expiry, pending state) would cause
# permanent data loss for users. Never delete connections — use status
# transitions instead (e.g. active → expired → active on re-auth).


@router.post("/sync", dependencies=[Depends(require_workspace_permission("workspace:manage")), Depends(require_system_admin)])
@records("app_catalogue:synced", "app_catalogue", details=["sync_type"])
def sync(
    sync_type: str = Query("full", description="full or incremental"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Refresh the Composio catalogue cache for the whole install: system admins only."""
    logger.info(f"Sync requested: type={sync_type}, workspace_id={ctx.workspace_id}")
    # Without a key the SDK wrapper returns an empty app list, so the sync used
    # to report success with 0 apps synced — the Sync button looked like it had
    # worked and the catalogue stayed empty. Say what is actually wrong instead.
    if not composio_available():
        raise HTTPException(status_code=400, detail=composio_unavailable_reason())
    # One sync at a time: the boot sync, or an earlier click, may still be running.
    running = in_flight_sync_job(db)
    if running is not None:
        logger.info(f"Sync already in flight (job {running.id}); not starting another")
        return {**running.to_dict(), "job_id": running.id, "already_running": True}
    service = MetadataSyncService(db)
    result = service.run_incremental_sync() if sync_type == "incremental" else service.run_full_sync()
    logger.info(f"Sync completed: {result}")
    return result


@router.post("/sync/backfill-params", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
@records("app_catalogue:synced", "app_catalogue", workspace="request.state.workspace_id")
def backfill_params(
    request: Request,
    apps: str = Query(None, description="Comma-separated app names (e.g. JIRA,GITHUB,SLACK). Omit for auto."),
    db: Session = Depends(get_db),
):
    """Backfill parameter schemas for actions with empty params (no full sync needed).

    Admin-only endpoint. Accepts API key auth without requiring workspace context
    (parameter backfill is a global operation, not workspace-scoped).
    """
    from core.auth.bearer_registry import api_key as _get_api_key
    provided_key = _get_api_key(request)
    expected = config.ORCHESTRATOR_API_KEY
    if not provided_key or not expected or not hmac.compare_digest(provided_key, expected):
        raise HTTPException(status_code=401, detail="Valid API key required")

    service = MetadataSyncService(db)
    app_list = [a.strip().upper() for a in apps.split(",") if a.strip()] if apps else None
    logger.info(f"Parameter backfill requested: apps={app_list or 'auto'}")
    result = service.backfill_parameters_only(app_list)
    logger.info(f"Parameter backfill completed: {result}")
    return result


def _refresh_row(entity_manager, client, entity, conn: Dict[str, Any], workspace_id: Any,
                 on_change: Optional[Callable[[], None]] = None) -> str:
    """Settle one pending row (F258, PRD-286 R8) and return its status; a row still
    pending is stamped as checked, so the next refresh doesn't retry it in a storm.
    ``on_change`` runs only when this call changed the row to active."""
    app_name = conn.get("app_name") or ""
    alias = (conn.get("alias") or "default").strip().lower()
    try:
        settled = (
            settle_connection(entity_manager, client, entity, app_name, workspace_id, on_change, alias=alias)
            if alias != "default"
            else settle_connection(entity_manager, client, entity, app_name, workspace_id, on_change)
        )
    except Exception:
        logger.exception(f"[REFRESH] Failed to sync {app_name} ({alias})")
        return PENDING
    if settled.status == PENDING:
        if alias != "default":
            entity_manager.update_connection_status(entity_id=entity["id"], app_name=app_name, status=PENDING, alias=alias)
        else:
            entity_manager.update_connection_status(entity_id=entity["id"], app_name=app_name, status=PENDING)
    else:
        logger.info(f"[REFRESH] Updated {app_name} ({alias}) to {settled.status}")
    return settled.status


@router.post("/refresh-connections", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def refresh_connections(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Manually refresh pending connections from Composio.

    This endpoint settles every pending connection from Composio's record (F258):
    connected, ended (Connect is offered again) or still under way. Use this after
    OAuth callbacks to ensure UI reflects the latest state.

    PERFORMANCE NOTE: This makes API calls to Composio and should NOT
    be called on every page load. Use only when explicitly needed. A plain ``def``
    (F257), so those calls never hold up the event loop.
    """
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)

    if not entity:
        return {"synced": 0, "updated": 0, "message": "No entity found"}

    pending_to_sync = [conn for conn in entity_manager.get_entity_connections(entity["id"]) if is_pending(conn)]
    if not pending_to_sync:
        return {"synced": 0, "updated": 0, "message": "No pending connections"}

    logger.info(f"[REFRESH] Syncing {len(pending_to_sync)} pending connections for workspace {ctx.workspace_id}")
    client = get_composio_client()
    made_active: List[str] = []  # only the rows this call changed: another caller's settle is not counted
    for conn in pending_to_sync:
        _refresh_row(entity_manager, client, entity, conn, ctx.workspace_id,
                     lambda app=conn.get("app_name"): made_active.append(app))
    updated_count = len(made_active)
    return {
        "synced": len(pending_to_sync),
        "updated": updated_count,
        "message": f"Synced {len(pending_to_sync)} connections, {updated_count} updated to active"
    }


@router.get("/sync/history", dependencies=[Depends(require_system_admin)])
def sync_history(
    limit: int = Query(10, ge=1, le=50),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The install's last catalogue sync jobs: system admins only, as the sync itself."""
    service = MetadataSyncService(db)
    return {"jobs": service.get_sync_history(limit), "count": limit}


# PRD-40: Dynamic Tool Suggestions
class SuggestionsOut(BaseModel):
    """Response model for tool suggestions"""
    app: str
    suggestions: List[str]
    source: str  # "curated" or "generated"
    has_context: bool = False  # always False: the suggestions are the same for everyone


@router.get("/{app_name}/suggestions", response_model=SuggestionsOut)
def get_tool_suggestions(
    app_name: str,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """
    Get suggestion prompts for a specific tool/app: its curated ones, or basic ones
    generated from its action schemas.

    Args:
        app_name: The Composio app name (case-insensitive)

    Returns:
        SuggestionsOut with app name, at most four suggestions and where they came from
    """
    # Normalize app name to uppercase (Composio convention)
    app_name_upper = app_name.upper()
    cached = db.query(ComposioActionCache).filter(
        ComposioActionCache.app_name == app_name_upper
    ).first()
    if cached and cached.app_suggestions:
        return SuggestionsOut(app=app_name_upper, suggestions=cached.app_suggestions[:4], source="curated")
    generated = _generate_suggestions_from_schema(app_name_upper, db)
    return SuggestionsOut(app=app_name_upper, suggestions=generated[:4], source="generated")


def _generate_suggestions_from_schema(app_name: str, db: Session) -> List[str]:
    """
    Generate basic suggestions from action descriptions.

    This is a fallback for apps without curated suggestions.
    Analyzes action descriptions to create natural language prompts.

    Args:
        app_name: The app name to generate suggestions for
        db: Database session

    Returns:
        List of generated suggestion strings (3-4 suggestions)
    """
    # Get top 10 actions for this app
    actions = db.query(ComposioActionCache).filter(
        ComposioActionCache.app_name == app_name.upper()
    ).limit(10).all()

    if not actions:
        return [f"Get started with {app_name}"]

    suggestions = set()

    for action in actions:
        desc = (action.description or "").lower()
        action_display = action.display_name or action.action_name

        # Pattern matching to generate prompts
        if any(verb in desc for verb in ["list", "fetch", "get", "retrieve", "show"]):
            suggestions.add(f"Show my {app_name.lower()} items")
        if any(verb in desc for verb in ["send", "create", "post", "add"]):
            suggestions.add(f"Create a new {app_name.lower()} item")
        if "search" in desc or "find" in desc:
            suggestions.add(f"Search {app_name.lower()} for...")
        if any(verb in desc for verb in ["update", "edit", "modify", "change"]):
            suggestions.add(f"Update a {app_name.lower()} item")
        if any(verb in desc for verb in ["delete", "remove", "revoke"]):
            suggestions.add(f"Delete a {app_name.lower()} item")

    # Return up to 4 suggestions
    result = list(suggestions)[:4]

    # If we have fewer than 3, add generic ones
    if len(result) < 3:
        result.extend([
            f"Connect to {app_name}",
            f"Explore {app_name} features",
            f"Get help with {app_name}"
        ])

    return result[:4]
