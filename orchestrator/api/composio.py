"""
Composio API Endpoints (PRD-36)
==============================

API routes for Composio integration:
- App discovery and listing
- OAuth connection management
- Action listing
- Webhook handling for triggers
"""

import asyncio
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Header
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from pydantic import BaseModel, ConfigDict, Field

from core.database.database import get_db, get_db_session
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext
from api.composio_account_events import account_event_answer
from api.composio_connect import connect_workspace_app, disconnect_workspace_app
from api.composio_connection_state import callback_answer, settle_after_sign_in, settle_connection
from api.composio_trigger_events import (
    NO_WORKSPACE, TriggerEvent, Unrouted, keep_unrouted, read_trigger_event, request_for,
)
from api.composio_webhook_signature import require_composio_signature
from core.composio.client import ComposioClient, get_composio_client
from core.composio.entity_manager import EntityManager
from core.composio.pending_connections import CONNECTED, PENDING
from core.composio.scope_tiers import (
    DEFAULT_ALIAS,
    SCOPE_TIER_STANDARD,
    list_scope_presets,
    normalize_alias,
)
from core.composio.app_triggers import (
    TRIGGER_TAKEN_MESSAGE, TriggerTaken, subscribe_trigger,
)
from core.models.composio import TriggerSubscription
from core.models.core import WorkflowTemplate as WorkflowRecipe, RecipeExecution
from core.models.routing import RequestEnvelope
from core.routing.cache import get_routing_cache
from core.routing.engine import UniversalRouter
from services import webhook_dedup
from config import config

from core.composio.gate import require_composio_allowed

logger = logging.getLogger(__name__)


def _require_composio_route() -> None:
    """PRD-295 S0.1: refuse Composio routes when ``calls_composio`` is off."""
    require_composio_allowed()


router = APIRouter(prefix="/api/composio", tags=["Composio"], dependencies=[Depends(_require_composio_route)])
SUBSCRIPTION_NOT_FOUND = "Subscription not found"
ROUTING_FAILED = "The event could not be routed"
DEDUP_LANE = "composio"


# =============================================================================
# Request/Response Models
# =============================================================================

class AppResponse(BaseModel):
    """Composio app information."""
    name: str
    display_name: str
    description: Optional[str] = None
    logo_url: Optional[str] = None
    categories: List[str] = []
    is_connected: bool = False
    action_count: int = 0
    auth_schemes: List[str] = []
    triggers: List[Dict[str, Any]] = []
    trigger_count: int = 0


class ActionResponse(BaseModel):
    """Composio action information."""
    name: str
    display_name: str
    description: Optional[str] = None
    app_name: str
    parameters: dict = {}
    enabled: bool = True


class ConnectionResponse(BaseModel):
    """App connection status (Track D: multi-account & scope-separated bindings)."""
    app_name: str
    alias: str = DEFAULT_ALIAS
    scope_tier: str = SCOPE_TIER_STANDARD
    inheritable: bool = True
    is_default: bool = True
    granted_scopes: List[str] = Field(default_factory=list)
    status: str
    connected_at: Optional[datetime] = None
    connection_id: Optional[str] = None


class InitiateConnectionRequest(BaseModel):
    """Request to initiate a hosted-auth connection (supports multi-account aliases & dual-scope tiers)."""
    callback_url: Optional[str] = None
    auth_scheme: Optional[str] = None
    auth_config_id: Optional[str] = None
    alias: Optional[str] = Field(None, max_length=64)
    scope_tier: Optional[str] = Field(None, pattern="^(standard|read_only|write_approved)$")
    inheritable: Optional[bool] = None
    is_default: Optional[bool] = None
    custom_scopes: Optional[List[str]] = None
    # Track B (IDEA-068): bypass active-connection short-circuit when re-authorizing
    # for expanded OAuth scopes after a scope-mismatch failure.
    force_reauth: bool = False


class InitiateConnectionResponse(BaseModel):
    """Hosted-auth redirect URL + the chosen auth config and alias/scope_tier."""
    redirect_url: str
    app_name: str
    alias: str = DEFAULT_ALIAS
    scope_tier: str = SCOPE_TIER_STANDARD
    auth_config_id: Optional[str] = None
    auth_scheme: Optional[str] = None


class ConnectionPolicyUpdateRequest(BaseModel):
    """Update inheritable / is_default on a named connection alias (scope_tier is immutable)."""
    model_config = ConfigDict(extra="forbid")

    inheritable: Optional[bool] = None
    is_default: Optional[bool] = None


class TriggerSubscriptionRequest(BaseModel):
    """Subscribe to a trigger; ``trigger_config`` is the trigger's own settings at Composio (a repository, a project)."""
    trigger_name: str
    agent_id: Optional[int] = None
    workflow_id: Optional[int] = None
    trigger_config: Optional[Dict[str, Any]] = None


# =============================================================================
# App Discovery Endpoints
# =============================================================================

@router.get("/apps", response_model=List[AppResponse])
def list_available_apps(
    category: Optional[str] = Query(None, description="Filter by category"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    List all available Composio apps.
    
    Returns apps with connection status for the current workspace.
    """
    client = get_composio_client()
    
    try:
        apps = client.get_available_apps()
    except Exception as e:
        logger.error(f"Failed to fetch Composio apps: {e}")
        raise HTTPException(status_code=503, detail="Composio service unavailable")
    
    # Get connected apps for this workspace
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    connected_apps = set()
    
    if entity:
        connections = entity_manager.get_entity_connections(entity["id"])
        connected_apps = {
            c["app_name"] for c in connections
            if (c.get("status") or "").lower() == CONNECTED
        }
    
    # Filter by category if provided
    if category:
        apps = [a for a in apps if category.lower() in [c.lower() for c in a.get("categories", [])]]
    
    return [
        AppResponse(
            name=app["name"],
            display_name=app.get("display_name", app["name"]),
            description=app.get("description"),
            logo_url=app.get("logo_url"),
            categories=app.get("categories", []),
            is_connected=app["name"].upper() in {a.upper() for a in connected_apps},
            # Never fetch actions per-app in list endpoint (expensive).
            action_count=app.get("action_count", 0),
            auth_schemes=app.get("auth_schemes", []),
            triggers=app.get("triggers", []),
            trigger_count=app.get("trigger_count", 0)
        )
        for app in apps
    ]


@router.get("/apps/{app_name}/actions", response_model=List[ActionResponse])
def list_app_actions(
    app_name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    List all actions available for an app.
    
    Includes enabled status for each action based on agent configuration.
    """
    client = get_composio_client()
    
    try:
        actions = client.get_app_actions(app_name.upper())
    except Exception as e:
        logger.error(f"Failed to fetch actions for {app_name}: {e}")
        raise HTTPException(status_code=503, detail="Composio service unavailable")
    
    return [
        ActionResponse(
            name=action["name"],
            display_name=action.get("display_name", action["name"]),
            description=action.get("description"),
            app_name=app_name.upper(),
            parameters=action.get("parameters", {})
        )
        for action in actions
    ]


# =============================================================================
# Connection Management Endpoints
# =============================================================================

def _connection_response(entity_manager: EntityManager, client: ComposioClient, entity: Dict[str, Any], conn: Dict[str, Any], workspace_id: Any) -> ConnectionResponse:
    """One connection for the listing, a pending one settled from Composio's record first (F258)."""
    status = (conn.get("status") or "").lower()
    connection_id = conn.get("connection_id")
    alias = (conn.get("alias") or DEFAULT_ALIAS).strip().lower()
    if status == PENDING:
        try:
            settled = (
                settle_connection(entity_manager, client, entity, conn["app_name"], workspace_id, alias=alias)
                if alias != DEFAULT_ALIAS
                else settle_connection(entity_manager, client, entity, conn["app_name"], workspace_id)
            )
            status, connection_id = settled.status, settled.connection_id or connection_id
        except Exception:
            logger.exception(f"Failed to sync pending connection {conn['app_name']} ({alias})")
    return ConnectionResponse(
        app_name=conn["app_name"],
        alias=alias,
        scope_tier=conn.get("scope_tier") or SCOPE_TIER_STANDARD,
        inheritable=bool(conn.get("inheritable", True)),
        is_default=bool(conn.get("is_default", True)),
        granted_scopes=list(conn.get("granted_scopes") or []),
        status=status,
        connected_at=conn.get("connected_at"),
        connection_id=connection_id,
    )


@router.get("/scope-presets")
def get_scope_presets(
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Return curated dual-scope OAuth presets (read_only vs write_approved) for Gmail, Jira, GitHub, Slack, Shopify."""
    _ = ctx
    return {"presets": list_scope_presets()}


@router.get("/connections", response_model=List[ConnectionResponse])
def list_connections(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    The workspace's connected apps (PRD-286 R7): each pending row is settled from Composio's
    record first (F258), so a sign-in whose callback was missed is listed once it is ACTIVE,
    then only ``active`` ones are listed. A plain ``def`` (F257): those Composio calls run in
    FastAPI's threadpool, never on the event loop.
    """
    client = get_composio_client()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    if not entity:
        return []
    rows = [
        c for c in entity_manager.get_entity_connections(entity["id"])
        if (c.get("status") or "").lower() in (CONNECTED, PENDING)
    ]
    settled = [_connection_response(entity_manager, client, entity, conn, ctx.workspace_id) for conn in rows]
    return [conn for conn in settled if (conn.status or "").lower() == CONNECTED]


@router.post("/connections/sync", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def sync_connections(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Reconcile ACTIVE Composio dashboard accounts into this workspace's connection registry."""
    from api.composio_connection_state import sync_dashboard_connections
    from core.composio.client import composio_available, composio_unavailable_reason

    if not composio_available():
        raise HTTPException(status_code=400, detail=composio_unavailable_reason())
    client = get_composio_client()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_or_create_entity(ctx.workspace_id)
    try:
        return sync_dashboard_connections(entity_manager, client, entity, ctx.workspace_id)
    except Exception as exc:
        logger.exception("[composio] Dashboard connection sync failed for ws=%s", ctx.workspace_id)
        raise HTTPException(status_code=503, detail="Composio service unavailable") from exc


@router.get("/linkedin/test-upload-init", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def test_linkedin_upload_init(ctx: RequestContext = Depends(get_request_context_hybrid)):
    """Smoke test: call LinkedIn initializeUpload directly (no Composio).
    Verifies the CALLER'S workspace credential + OAuth token + API version work
    (PRD-251 S0.4: never another workspace's credential)."""
    import httpx as _httpx
    from core.composio.deny_list import composio_action_denial_async
    from core.composio.linkedin_image_workaround import (
        IMAGE_POST_ACTION, _get_access_token, _load_linkedin_credentials, _start_image_upload,
    )

    # PRD-251 S0.6 (D16): a deny-listed LinkedIn image post is refused here too,
    # before the credential store or LinkedIn is touched.
    denial = await composio_action_denial_async(IMAGE_POST_ACTION)
    if denial:
        raise HTTPException(status_code=403, detail=denial)

    try:
        creds = _load_linkedin_credentials(ctx.workspace_id)
        org_urn = creds.get("organization_urn", "")
        async with _httpx.AsyncClient(timeout=15) as http:
            token = await _get_access_token(http, ctx.workspace_id)
            # An expired token is refreshed, as for a real image post.
            _, upload_url, image_urn = await _start_image_upload(
                http, ctx.workspace_id, token, org_urn, may_refresh=True)
            return {
                "ok": bool(upload_url and image_urn),
                "upload_url": (upload_url or "")[:80] + "..." if upload_url else None,
                "image_urn": image_urn,
                "org_urn": org_urn,
                "credential_found": True,
            }
    except Exception:
        # CodeQL py/stack-trace-exposure: the exception's own text (an internal
        # URL, a library version, ...) stays server-side; this is a smoke test,
        # but still a workspace-scoped diagnostic endpoint, not a crash report.
        logger.exception("[composio] LinkedIn upload-init smoke test failed for ws=%s", ctx.workspace_id)
        return {"ok": False, "error": "LinkedIn upload-init failed"}


@router.post("/connect/{app_name}", response_model=InitiateConnectionResponse, dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def initiate_connection(
    app_name: str,
    request: InitiateConnectionRequest = None,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Start connecting an app (PRD-286 R3, R4); ``api.composio_connect`` says how. An empty
    ``redirect_url`` means connected without a sign-in. A plain ``def`` (F257): the Composio
    SDK calls are synchronous, so FastAPI runs the route in its threadpool.
    """
    return InitiateConnectionResponse(**connect_workspace_app(db, ctx.workspace_id, app_name, request))


@router.post("/connect/{app_name}/callback", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def connection_callback(
    app_name: str,
    alias: Optional[str] = Query(None, max_length=64),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """The sign-in window came back (PRD-286 R1 + Track D alias support)."""
    app = app_name.upper()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    alias_raw = alias if isinstance(alias, str) else None
    alias_str: Optional[str] = None
    if alias_raw is not None:
        if not alias_raw.strip():
            raise HTTPException(status_code=422, detail="Connection alias must not be blank.")
        try:
            alias_str = normalize_alias(alias_raw)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    settled = (
        settle_after_sign_in(entity_manager, get_composio_client(), entity, app, ctx.workspace_id, alias=alias_str)
        if alias_str is not None and alias_str != DEFAULT_ALIAS
        else settle_after_sign_in(entity_manager, get_composio_client(), entity, app, ctx.workspace_id)
    )
    if settled is None:
        raise HTTPException(status_code=404, detail=f"{app} has no connection in this workspace. Press Connect to start one.")
    logger.info(f"[CALLBACK] {app} ({alias_str or DEFAULT_ALIAS}) settled as {settled}")
    return callback_answer(app, settled)


@router.patch(
    "/connections/{app_name}/{alias}",
    response_model=ConnectionResponse,
    dependencies=[Depends(require_workspace_permission("workspace:manage"))],
)
def update_connection_policy(
    app_name: str,
    alias: str,
    body: ConnectionPolicyUpdateRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Update inheritable or is_default on a named connection alias (scope_tier is immutable)."""
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    if not entity:
        raise HTTPException(status_code=404, detail=f"{app_name.upper()} has no connections in this workspace.")
    try:
        updated = entity_manager.update_connection_policy(
            entity["id"],
            app_name.upper(),
            alias,
            inheritable=body.inheritable,
            is_default=body.is_default,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Connection '{app_name.upper()}:{alias}' not found.")
    return ConnectionResponse(
        app_name=updated["app_name"],
        alias=updated["alias"],
        scope_tier=updated["scope_tier"],
        inheritable=updated["inheritable"],
        is_default=updated["is_default"],
        granted_scopes=updated["granted_scopes"],
        status=updated["status"],
        connected_at=updated.get("connected_at"),
        connection_id=updated.get("connection_id"),
    )


@router.delete("/connections/{app_name}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def disconnect_app(
    app_name: str,
    alias: Optional[str] = Query(None, max_length=64),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Disconnect an app (all accounts if ``alias`` omitted, or only ``alias`` when given)."""
    if isinstance(alias, str):
        if not alias.strip():
            raise HTTPException(status_code=422, detail="Connection alias must not be blank.")
        alias_str: Optional[str] = alias.strip()
    else:
        alias_str = None
    done = (
        disconnect_workspace_app(db, ctx.workspace_id, app_name, get_composio_client(), alias=alias_str)
        if alias_str
        else disconnect_workspace_app(db, ctx.workspace_id, app_name, get_composio_client())
    )
    out = {"status": done["status"], "app_name": done["app_name"]}
    if "alias" in done:
        out["alias"] = done["alias"]
    return out


# =============================================================================
# Webhook Handler
# =============================================================================

def _unrouted_answer(event: TriggerEvent, reason: str) -> Dict[str, Any]:
    """The answer for an event nothing ran for."""
    return {"status": "unrouted", "trigger_name": event.trigger_name, "entity_id": event.entity_id, "reason": reason}


@router.post("/webhook")
async def handle_webhook(
    request: Request,
    x_composio_signature: Optional[str] = Header(None),
    db: Session = Depends(get_db)
):
    """
    Handle incoming Composio webhook events.

    Supports both V2 (legacy) and V3 payload formats:
      V2: {"trigger_name": ..., "entity_id": ..., "event_data": {...}}
      V3: {"type": ..., "data": {...}, "timestamp": ..., "log_id": ...}
           + composio.trigger.message wrapper
    """
    # Get raw body for signature verification
    body = await request.body()

    # A delivery is signed with COMPOSIO_WEBHOOK_SECRET, V3 (webhook-signature) or the earlier
    # x-composio-signature; no secret configured, no signature or a wrong one is refused (P2-13).
    require_composio_signature(request, body, x_composio_signature)

    # Replay guard + event dedup (PRD-194 S2, P2-13). Composio V3 sends
    # webhook-id + webhook-timestamp on every delivery, and both are part of
    # the signed content above — so a valid-signature replay of an old
    # capture still carries its ORIGINAL timestamp (⇒ stale ⇒ 401), and a
    # redelivery of an already-accepted webhook-id is a fast no-op ack:
    # nothing parsed, nothing routed, nothing dispatched.
    if webhook_dedup.timestamp_is_stale(request.headers.get("webhook-timestamp")):
        logger.warning("Webhook rejected: stale webhook-timestamp (replay guard)")
        raise HTTPException(status_code=401, detail="Stale webhook timestamp")
    dedup_event_id = request.headers.get("webhook-id")
    if await webhook_dedup.seen_before(DEDUP_LANE, dedup_event_id):
        logger.info("Duplicate Composio webhook %s — no-op ack", dedup_event_id)
        return {"status": "duplicate", "webhook_id": dedup_event_id}

    # Parse payload
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    expired = await account_event_answer(db, payload)  # PRD-286 W5 (US-501): a sign-in ended at the provider
    if expired is not None:
        return expired
    logger.info("Webhook received — raw keys: %s", list(payload.keys()))

    try:
        event = read_trigger_event(payload, db, event_id=dedup_event_id)
    except SQLAlchemyError as exc:
        logger.exception("Could not read whose connection an event came from")
        raise await _send_it_again(dedup_event_id) from exc
    if not event.trigger_name:
        logger.warning("Webhook missing trigger_name — payload keys: %s", list(payload.keys()))
        raise HTTPException(status_code=400, detail="Missing trigger_name")
    logger.info(f"Received webhook: {event.trigger_name} for entity {event.entity_id}")
    return await _route_and_run(event, db)


async def _send_it_again(event_id: Optional[str]) -> HTTPException:
    """The 503 for an event that was neither run nor kept. Its replay mark is taken back first,
    or Composio's next delivery of it would be dropped as a duplicate."""
    await webhook_dedup.forget(DEDUP_LANE, event_id)
    return HTTPException(status_code=503, detail=ROUTING_FAILED)


async def _route_and_run(event: TriggerEvent, db: Session) -> Dict[str, Any]:
    """Start what the event is routed to, in the background, and say so. When routing itself
    fails, the event is kept with that reason, or answered 503 when it can't be kept."""
    workspace_id = NO_WORKSPACE
    try:
        envelope = request_for(event, db)
        workspace_id = envelope.workspace_id
        if isinstance(envelope, Unrouted):
            keep_unrouted(db, event, envelope)
            return _unrouted_answer(event, envelope.reason)
        # The router keeps an event it finds no route for among the unrouted ones itself.
        decision = await UniversalRouter(db, cache=get_routing_cache()).route(envelope)
    except Exception as exc:
        logger.exception("Could not route a %s event", event.trigger_name)
        db.rollback()
        if not keep_unrouted(db, event, Unrouted(workspace_id, ROUTING_FAILED)):
            raise await _send_it_again(event.event_id) from exc
        return _unrouted_answer(event, ROUTING_FAILED)
    if decision is None:
        return _unrouted_answer(event, "No route found")

    # Dispatch based on routing decision (async background task)
    if decision.route_type == "agent" and decision.agent_id is not None:
        asyncio.create_task(
            _dispatch_agent(
                agent_id=decision.agent_id,
                content=envelope.content,
                metadata=envelope.metadata,
                workspace_id=envelope.workspace_id,
            )
        )
    elif decision.route_type == "workflow" and decision.workflow_id is not None:
        asyncio.create_task(
            _dispatch_workflow(
                workflow_id=decision.workflow_id,
                envelope=envelope,
            )
        )

    return {
        "status": "dispatched",
        "trigger_name": event.trigger_name,
        "entity_id": event.entity_id,
        "route_type": decision.route_type,
        "agent_id": decision.agent_id,
        "workflow_id": decision.workflow_id,
        "confidence": decision.confidence,
        "reasoning": decision.reasoning[:200],
    }


# =============================================================================
# Webhook Dispatch Helpers
# =============================================================================

async def _dispatch_agent(
    agent_id: int,
    content: str,
    metadata: Dict[str, Any],
    workspace_id: Any,
) -> None:
    """Execute an agent in the background for a webhook-triggered request."""
    try:
        from core.security.workspace_scope import agent_in_workspace
        from modules.agents.factory.agent_factory import AgentFactory
        with get_db_session() as db:
            # F149: a trigger runs only an agent of the trigger's workspace.
            if not agent_in_workspace(db, agent_id, workspace_id):
                logger.warning("[webhook] Agent %s is not in workspace %s — not run", agent_id, workspace_id)
                return
            # PRD-234 S3: a Claude Code agent's trigger becomes a board ticket
            # (the factory refuses cli agents by design); nothing runs here.
            from services.cli_ticket_lane import file_cli_ticket, is_cli_agent, source_id_for
            if is_cli_agent(db, agent_id):
                from datetime import datetime as _dt, timezone as _tz
                from core.models.core import Agent as _Agent
                _meta = metadata or {}
                _agent = db.query(_Agent).get(agent_id)
                _ws = _meta.get("workspace_id") or getattr(_agent, "workspace_id", None)
                _key = _meta.get("trigger_id") or _meta.get("event_id") or agent_id
                _first = str(content).strip().splitlines()[0][:80] if str(content).strip() else "event"
                ticket = file_cli_ticket(
                    db, workspace_id=_ws, agent_id=agent_id,
                    title=f"Trigger: {_first}", prompt=str(content), source_type="composio_trigger",
                    source_id=source_id_for("trigger", _key, _dt.now(_tz.utc)),
                )
                logger.info(f"[webhook] Agent {agent_id} is a Claude Code agent — filed ticket #{ticket.id}")
                return
            factory = AgentFactory(db_session=db)
            result = await factory.execute_with_prompt(
                agent=agent_id,
                prompt=content,
                context=metadata,
            )
            from services.budgets.errors import stopped_by_limit
            if stopped_by_limit(result):  # PRD-307
                logger.warning("[webhook] Agent %s did not do the trigger's work: %s", agent_id, result.get("error"))
                return
            status = result.get("status", "unknown")
            logger.info(
                f"[webhook] Agent {agent_id} execution completed: status={status}"
            )
    except Exception:
        logger.exception(f"[webhook] Agent {agent_id} dispatch failed")


async def _dispatch_workflow(
    workflow_id: int,
    envelope: RequestEnvelope,
) -> None:
    """Execute a workflow in the background for a webhook-triggered request.

    If a recipe is registered for *workflow_id* in the recipe registry,
    the recipe is executed directly.  Otherwise, falls back to the
    standard 9-stage workflow pipeline.
    """
    try:
        from modules.workflows.recipes import get_recipe

        recipe_cls = get_recipe(workflow_id=workflow_id)
        if recipe_cls is not None:
            # Recipe-based dispatch (Python-registered)
            with get_db_session() as db:
                recipe = recipe_cls()
                result = await recipe.execute(envelope, db, envelope.workspace_id)
                logger.info(
                    "[webhook] Recipe for workflow %d completed: success=%s",
                    workflow_id,
                    result.success if hasattr(result, "success") else "unknown",
                )
            return

        # UI-created recipe dispatch (workflow_recipes table)
        with get_db_session() as db:
            recipe_row = db.query(WorkflowRecipe).filter(
                WorkflowRecipe.id == workflow_id,
                WorkflowRecipe.workspace_id == envelope.workspace_id,  # F149
            ).first()
            if recipe_row:
                from uuid import uuid4 as _uuid4
                # PRD-142 W3-S12: composio trigger dispatch goes via the engine seam.
                from services.playbook_engine import get_playbook_engine

                execution_id = f"trigger-{_uuid4().hex[:12]}"
                execution = RecipeExecution(
                    execution_id=execution_id,
                    recipe_id=recipe_row.id,
                    workspace_id=envelope.workspace_id,
                    status='pending',
                    input_data={"content": envelope.content, "metadata": envelope.metadata},
                    triggered_by="composio_trigger",
                    execution_metadata={
                        'execution_type': 'trigger_dispatch',
                        'total_steps': len(recipe_row.steps or []),
                        'trigger_source': envelope.source,
                    },
                )
                db.add(execution)
                recipe_row.use_count += 1
                recipe_row.last_used_at = datetime.utcnow()
                db.commit()

                logger.info(
                    "[webhook] Dispatching to UI recipe %d (%s), execution=%s",
                    recipe_row.id, recipe_row.name, execution_id,
                )
                await get_playbook_engine().execute_direct(
                    recipe_execution_id=execution_id,
                    recipe_id=recipe_row.id,
                    workspace_id=envelope.workspace_id,
                    input_data={"content": envelope.content, **envelope.metadata},
                )
                return
            # F149: another workspace's playbook is refused here, never handed to
            # the standard dispatch below.
            if db.query(WorkflowRecipe.id).filter(WorkflowRecipe.id == workflow_id).first():
                logger.warning("[webhook] Playbook %s is not in workspace %s — not run",
                               workflow_id, envelope.workspace_id)
                return

        # Standard workflow dispatch (no matching recipe)
        from api.workflows import execute_workflow_with_progress
        from core.models.core import WorkflowExecution, ExecutionStatus

        with get_db_session() as db:
            execution = WorkflowExecution(
                workflow_id=workflow_id,
                input_data={
                    "content": envelope.content,
                    "metadata": envelope.metadata,
                },
                status=ExecutionStatus.PENDING.value,
            )
            db.add(execution)
            db.commit()
            db.refresh(execution)
            execution_id = execution.id

        await execute_workflow_with_progress(execution_id, {})
        logger.info(
            "[webhook] Workflow %d execution %d completed",
            workflow_id,
            execution_id,
        )
    except Exception:
        logger.exception("[webhook] Workflow %d dispatch failed", workflow_id)


# =============================================================================
# Trigger Subscription Endpoints
# =============================================================================

@router.post("/triggers/subscribe", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def subscribe_to_trigger(
    request: TriggerSubscriptionRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Subscribe to a Composio trigger.
    """
    # F149: a subscription routes only to this workspace's agents and playbooks.
    from core.security.workspace_scope import routing_target_error

    refused = routing_target_error(db, ctx.workspace_id, request.agent_id, request.workflow_id)
    if refused:
        raise HTTPException(status_code=400, detail=refused.replace("target_", ""))
    client = get_composio_client()
    entity_manager = EntityManager(db)
    
    entity = entity_manager.get_or_create_entity(ctx.workspace_id)
    
    # Build callback URL
    backend_url = config.BACKEND_URL or "http://localhost:8000"
    callback_url = f"{backend_url}/api/composio/webhook"

    try:  # One subscription per trigger name: another target's active one is refused first
        subscription = subscribe_trigger(db, client, entity, request.trigger_name, callback_url, agent_id=request.agent_id,
                                         workflow_id=request.workflow_id, trigger_config=request.trigger_config)
    except TriggerTaken as exc:
        raise HTTPException(status_code=409, detail=TRIGGER_TAKEN_MESSAGE) from exc
    except Exception as exc:
        logger.exception("Failed to subscribe to trigger %s", request.trigger_name)
        raise HTTPException(status_code=503, detail="Failed to subscribe to trigger") from exc

    return {
        "status": "subscribed",
        "trigger_name": request.trigger_name,
        "subscription_id": subscription.id
    }


@router.get("/triggers")
def list_trigger_subscriptions(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    List all trigger subscriptions for the workspace.
    """
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    
    if not entity:
        return []
    
    subscriptions = db.query(TriggerSubscription).filter(
        TriggerSubscription.entity_id == entity["id"],
        TriggerSubscription.is_active == True
    ).all()
    
    return [
        {
            "id": s.id,
            "trigger_name": s.trigger_name,
            "agent_id": s.agent_id,
            "workflow_id": s.workflow_id,
            "created_at": s.created_at
        }
        for s in subscriptions
    ]


@router.delete("/triggers/{subscription_id}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def unsubscribe_trigger(
    subscription_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Unsubscribe from one of this workspace's triggers. It is found among the workspace's own
    entity's rows only: any other answers 404 as one that does not exist, and Composio is not called."""
    entity = EntityManager(db).get_entity_by_workspace(ctx.workspace_id)
    subscription = None
    if entity:
        subscription = db.query(TriggerSubscription).filter(
            TriggerSubscription.id == subscription_id, TriggerSubscription.entity_id == entity["id"],
        ).first()
    if not subscription:
        raise HTTPException(status_code=404, detail=SUBSCRIPTION_NOT_FOUND)
    client = get_composio_client()
    # Unsubscribe from Composio
    if subscription.composio_subscription_id:
        try:
            client.unsubscribe_trigger(subscription.composio_subscription_id)
        except Exception as e:
            logger.warning(f"Failed to unsubscribe from Composio: {e}")
    
    # Mark as inactive
    subscription.is_active = False
    db.commit()
    
    return {"status": "unsubscribed", "subscription_id": subscription_id}
