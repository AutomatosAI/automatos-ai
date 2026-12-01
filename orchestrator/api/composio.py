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
import hmac
import hashlib
import logging
from typing import Optional, List, Dict, Any
from uuid import UUID
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Header
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field

from core.database.database import get_db, get_db_session
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext
from api.composio_connect import connect_workspace_app
from api.composio_connection_state import callback_answer, settle_after_sign_in, settle_connection
from core.composio.client import ComposioClient, get_composio_client
from core.composio.entity_manager import EntityManager
from core.composio.pending_connections import NOT_CONNECTED, PENDING
from core.composio.tool_executor import ComposioToolExecutor
from core.composio.app_triggers import (
    TRIGGER_TAKEN_MESSAGE, TriggerTaken, subscribe_trigger, switch_off_after_disconnect,
)
from core.models.composio import AgentAppFeature, ComposioConnection, ComposioEntity, TriggerSubscription
from core.models.core import WorkflowTemplate as WorkflowRecipe, RecipeExecution
from core.models.routing import UnroutedEvent
from core.routing.cache import get_routing_cache
from core.routing.engine import UniversalRouter
from core.routing.ingestors.jira_trigger import JiraTriggerIngestor
from services import webhook_dedup
from config import config

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/composio", tags=["Composio"])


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
    """App connection status."""
    app_name: str
    status: str
    connected_at: Optional[datetime] = None
    connection_id: Optional[str] = None


class InitiateConnectionRequest(BaseModel):
    """Request to initiate a hosted-auth connection."""
    callback_url: Optional[str] = None
    # Optional per-workspace overrides for hosted-auth scheme selection.
    # Pass auth_scheme="API_KEY" for Shopify merchants where managed-install
    # breaks the OAuth bounce; auth_config_id pins a specific Composio config.
    auth_scheme: Optional[str] = None
    auth_config_id: Optional[str] = None


class InitiateConnectionResponse(BaseModel):
    """Hosted-auth redirect URL + the chosen auth config (persisted on the workspace)."""
    redirect_url: str
    app_name: str
    auth_config_id: Optional[str] = None
    auth_scheme: Optional[str] = None


class FeatureToggleRequest(BaseModel):
    """Toggle action enabled state."""
    action_name: str
    enabled: bool


class BatchFeatureToggleRequest(BaseModel):
    """Batch toggle actions."""
    features: List[FeatureToggleRequest]


class TriggerSubscriptionRequest(BaseModel):
    """Subscribe to a trigger; ``trigger_config`` is the trigger's own settings at Composio (a repository, a project)."""
    trigger_name: str
    agent_id: Optional[int] = None
    workflow_id: Optional[int] = None
    trigger_config: Optional[Dict[str, Any]] = None


class WebhookPayload(BaseModel):
    """Incoming webhook data."""
    trigger_name: str
    entity_id: str
    app_name: str
    event_data: dict = {}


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
            if c["status"] == "active"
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
    """One connection for the listing, a pending one settled from Composio's record first
    (F258), with what becoming connected runs (PRD-286 R8)."""
    status, connection_id = conn["status"], conn.get("connection_id")
    if status == PENDING:
        try:
            settled = settle_connection(entity_manager, client, entity, conn["app_name"], workspace_id)
            status, connection_id = settled.status, settled.connection_id or connection_id
        except Exception:
            logger.exception(f"Failed to sync pending connection {conn['app_name']}")
    return ConnectionResponse(
        app_name=conn["app_name"], status=status, connected_at=conn.get("connected_at"), connection_id=connection_id,
    )


@router.get("/connections", response_model=List[ConnectionResponse])
def list_connections(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    List all app connections for the current workspace.
    Settles pending connections from Composio's record (F258). A plain ``def`` (F257):
    those Composio calls run in FastAPI's threadpool, never on the event loop.
    """
    client = get_composio_client()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)

    if not entity:
        return []

    # Include all workspace connections: active, pending OAuth, and disconnected (added).
    # 'added' connections are shown so users can reconnect after disconnecting auth.
    shown = [c for c in entity_manager.get_entity_connections(entity["id"]) if c.get("status") in ("active", "pending", "added")]
    return [_connection_response(entity_manager, client, entity, conn, ctx.workspace_id) for conn in shown]


@router.get("/linkedin/test-upload-init", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def test_linkedin_upload_init(ctx: RequestContext = Depends(get_request_context_hybrid)):
    """Smoke test: call LinkedIn initializeUpload directly (no Composio).
    Verifies the CALLER'S workspace credential + OAuth token + API version work
    (PRD-251 S0.4: never another workspace's credential)."""
    import httpx as _httpx
    from core.composio.deny_list import composio_action_denial_async
    from core.composio.linkedin_image_workaround import (
        IMAGE_POST_ACTION, _get_access_token, _initialize_image_upload, _load_linkedin_credentials,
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
            upload_url, image_urn = await _initialize_image_upload(http, token, org_urn)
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
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    The sign-in window came back (PRD-286 R1).

    The row settles from Composio's own record, never from the redirect's query: an
    ACTIVE account is connected, a sign-in still under way stays ``pending``, an ended
    one is offered Connect again. ``outcome`` (``connected``, ``pending`` or ``ended``) says
    which, in words of its own, not the row's. A plain ``def`` (F257): a synchronous SDK call.
    """
    app = app_name.upper()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    settled = settle_after_sign_in(entity_manager, get_composio_client(), entity, app, ctx.workspace_id)
    if settled is None:
        raise HTTPException(status_code=404, detail=f"{app} has no connection in this workspace. Press Connect to start one.")
    logger.info(f"[CALLBACK] {app} settled as {settled}")
    return callback_answer(app, settled)


@router.delete("/connections/{app_name}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def disconnect_app(
    app_name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Disconnect an app (PRD-286 R5): every account the workspace holds for it is removed
    at Composio, then the row stays in the workspace with status 'added' and no account
    id, then its trigger subscriptions are switched off (best effort: the accounts are
    gone already). When Composio cannot be reached the row is left as it was and the
    answer is 503. Agent assignments, action switches and cloud sync records are untouched.
    """
    app = app_name.upper()
    client = get_composio_client()
    entity_manager = EntityManager(db)
    entity = entity_manager.get_entity_by_workspace(ctx.workspace_id)
    if not entity:
        raise HTTPException(status_code=404, detail="No connections found")
    try:
        removed = client.disconnect_app(entity["composio_entity_id"], app)
    except Exception as exc:
        logger.exception("[DISCONNECT] Composio could not remove the accounts for %s", app)
        raise HTTPException(status_code=503, detail=f"{app} was not disconnected. Please try again.") from exc
    entity_manager.update_connection_status(entity_id=entity["id"], app_name=app, status=NOT_CONNECTED, connection_id=None)
    switch_off_after_disconnect(db, client, entity["id"], app)
    logger.info("[DISCONNECT] %s disconnected (%d Composio account(s) removed), kept in the workspace", app, removed)
    return {"status": "disconnected", "app_name": app}


# =============================================================================
# Agent Feature Management
# =============================================================================

@router.get("/agents/{agent_id}/apps/{app_name}/features", response_model=List[ActionResponse])
def get_agent_app_features(
    agent_id: int,
    app_name: str,
    db: Session = Depends(get_db)
):
    """
    Get enabled features for an agent-app combination.
    """
    client = get_composio_client()
    executor = ComposioToolExecutor(db)
    
    # Get all actions for the app
    actions = client.get_app_actions(app_name.upper())
    
    # Get enabled actions for this agent
    enabled_actions = set(executor.get_agent_enabled_actions(agent_id, app_name.upper()))
    
    # If no features configured yet, all are enabled by default
    has_config = db.query(AgentAppFeature).filter(
        AgentAppFeature.agent_id == agent_id,
        AgentAppFeature.app_name == app_name.upper()
    ).count() > 0
    
    return [
        ActionResponse(
            name=action["name"],
            display_name=action.get("display_name", action["name"]),
            description=action.get("description"),
            app_name=app_name.upper(),
            parameters=action.get("parameters", {}),
            enabled=action["name"] in enabled_actions if has_config else True
        )
        for action in actions
    ]


@router.put("/agents/{agent_id}/apps/{app_name}/features", dependencies=[Depends(require_workspace_permission("agents:update"))])
def update_agent_app_features(
    agent_id: int,
    app_name: str,
    request: BatchFeatureToggleRequest,
    db: Session = Depends(get_db)
):
    """
    Update enabled features for an agent-app combination.
    """
    executor = ComposioToolExecutor(db)
    
    updates = [
        {"action_name": f.action_name, "enabled": f.enabled}
        for f in request.features
    ]
    
    count = executor.batch_set_agent_actions(agent_id, app_name.upper(), updates)
    
    return {"updated": count, "app_name": app_name.upper()}


@router.post("/agents/{agent_id}/apps/{app_name}/enable-all", dependencies=[Depends(require_workspace_permission("agents:update"))])
def enable_all_features(
    agent_id: int,
    app_name: str,
    db: Session = Depends(get_db)
):
    """
    Enable all features for an agent-app combination.
    """
    client = get_composio_client()
    executor = ComposioToolExecutor(db)
    
    actions = client.get_app_actions(app_name.upper())
    updates = [{"action_name": a["name"], "enabled": True} for a in actions]
    
    count = executor.batch_set_agent_actions(agent_id, app_name.upper(), updates)
    
    return {"enabled": count, "app_name": app_name.upper()}


@router.post("/agents/{agent_id}/apps/{app_name}/disable-all", dependencies=[Depends(require_workspace_permission("agents:update"))])
def disable_all_features(
    agent_id: int,
    app_name: str,
    db: Session = Depends(get_db)
):
    """
    Disable all features for an agent-app combination.
    """
    client = get_composio_client()
    executor = ComposioToolExecutor(db)
    
    actions = client.get_app_actions(app_name.upper())
    updates = [{"action_name": a["name"], "enabled": False} for a in actions]
    
    count = executor.batch_set_agent_actions(agent_id, app_name.upper(), updates)
    
    return {"disabled": count, "app_name": app_name.upper()}


# =============================================================================
# Webhook Handler
# =============================================================================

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

    # Verify signature — supports both legacy (x-composio-signature)
    # and V3 (webhook-signature with "v1,<base64>" format).
    # When a secret is configured, a valid signature is mandatory:
    # mismatch, verification error, or missing header ⇒ 401 (P2-13).
    webhook_secret = config.COMPOSIO_WEBHOOK_SECRET
    v3_signature = request.headers.get("webhook-signature")
    if webhook_secret and v3_signature:
        # V3 format: "v1,<base64_signature>"
        try:
            import base64
            webhook_id = request.headers.get("webhook-id", "")
            webhook_ts = request.headers.get("webhook-timestamp", "")
            signed_content = f"{webhook_id}.{webhook_ts}.".encode() + body
            expected_sig = base64.b64encode(
                hmac.new(base64.b64decode(webhook_secret), signed_content, hashlib.sha256).digest()
            ).decode()
            sig_value = v3_signature.split(",", 1)[-1] if "," in v3_signature else v3_signature
            signature_ok = hmac.compare_digest(sig_value, expected_sig)
        except Exception:
            logger.warning("V3 signature verification error — rejecting", exc_info=True)
            raise HTTPException(status_code=401, detail="Invalid webhook signature")
        if not signature_ok:
            logger.warning("V3 webhook signature mismatch — rejecting")
            raise HTTPException(status_code=401, detail="Invalid webhook signature")
    elif webhook_secret and x_composio_signature:
        # Legacy format: plain HMAC hex digest
        expected_sig = hmac.new(
            webhook_secret.encode(),
            body,
            hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(x_composio_signature, expected_sig):
            raise HTTPException(status_code=401, detail="Invalid webhook signature")
    elif webhook_secret:
        logger.warning("Webhook rejected: COMPOSIO_WEBHOOK_SECRET is set but no signature header present")
        raise HTTPException(status_code=401, detail="Missing webhook signature")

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
    if await webhook_dedup.seen_before("composio", dedup_event_id):
        logger.info("Duplicate Composio webhook %s — no-op ack", dedup_event_id)
        return {"status": "duplicate", "webhook_id": dedup_event_id}

    # Parse payload
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    logger.info("Webhook received — raw keys: %s", list(payload.keys()))

    # Normalise V3 payload format.
    # Real V3 structure: {id, timestamp, type: "composio.trigger.message",
    #   metadata: {log_id, trigger_slug, trigger_id, connected_account_id, auth_config_id, user_id},
    #   data: {actual event fields like issue_key, summary, etc.}}
    if "type" in payload and "data" in payload:
        event_type = payload.get("type", "")
        inner = payload.get("data", {})
        meta = payload.get("metadata", {})

        logger.info("V3 webhook: event_type=%s metadata_keys=%s data_keys=%s connected_account=%s trigger_slug=%s",
                     event_type, list(meta.keys()) if isinstance(meta, dict) else "N/A",
                     list(inner.keys()) if isinstance(inner, dict) else "N/A",
                     meta.get("connected_account_id", "N/A") if isinstance(meta, dict) else "N/A",
                     meta.get("trigger_slug", "N/A") if isinstance(meta, dict) else "N/A")

        # Trigger name: check metadata.trigger_slug (real V3), then camelCase variants, then data, then event_type
        trigger_name = (
            (meta.get("trigger_slug") if isinstance(meta, dict) else None)
            or (meta.get("triggerName") if isinstance(meta, dict) else None)
            or (inner.get("trigger_name") if isinstance(inner, dict) else None)
            or (inner.get("triggerName") if isinstance(inner, dict) else None)
            or (inner.get("triggerSlug") if isinstance(inner, dict) else None)
            or event_type
        )

        # Entity ID: real V3 doesn't include entityId directly.
        # Try explicit entity fields first, then resolve via connected_account_id.
        entity_id = (
            (meta.get("entityId") if isinstance(meta, dict) else None)
            or (meta.get("entity_id") if isinstance(meta, dict) else None)
            or (inner.get("entity_id") if isinstance(inner, dict) else None)
            or (inner.get("entityId") if isinstance(inner, dict) else None)
            or payload.get("entity_id", "")
            or ""
        )

        # V3 fallback: resolve entity_id from connected_account_id via DB
        if not entity_id and isinstance(meta, dict):
            connected_account_id = meta.get("connected_account_id") or meta.get("connectionId")
            if connected_account_id:
                conn_row = (
                    db.query(ComposioConnection)
                    .filter(ComposioConnection.connection_id == connected_account_id)
                    .first()
                )
                if conn_row:
                    entity_row = db.query(ComposioEntity).filter(ComposioEntity.id == conn_row.entity_id).first()
                    if entity_row:
                        entity_id = entity_row.composio_entity_id
                        logger.info("V3: resolved entity_id=%s from connected_account_id=%s",
                                    entity_id, connected_account_id)
                    else:
                        logger.warning("V3: ComposioConnection found (id=%s) but no ComposioEntity for entity_id=%s",
                                       conn_row.id, conn_row.entity_id)
                else:
                    logger.warning("V3: No ComposioConnection found for connected_account_id=%s", connected_account_id)

        # Event data: the actual trigger payload is in "data"
        event_data = inner if isinstance(inner, dict) else {}

    else:
        # V2 / legacy format
        trigger_name = payload.get("trigger_name") or payload.get("triggerSlug", "")
        entity_id = payload.get("entity_id") or payload.get("entityId", "")
        event_data = payload.get("event_data") or payload.get("payload", {})

    if not trigger_name:
        logger.warning("Webhook missing trigger_name — full payload: %s", str(payload)[:500])
        raise HTTPException(status_code=400, detail="Missing trigger_name")
    
    logger.info(f"Received webhook: {trigger_name} for entity {entity_id}")

    # Determine ingestor by trigger_name prefix and build RequestEnvelope
    if trigger_name.startswith("JIRA_"):
        ingestor = JiraTriggerIngestor()
        envelope = ingestor.ingest(
            trigger_name=trigger_name,
            entity_id=entity_id,
            event_data=event_data,
            db=db,
        )
    else:
        # Unsupported trigger type — store as unrouted and return
        logger.warning(f"No ingestor for trigger prefix: {trigger_name}")
        try:
            unrouted = UnroutedEvent(
                workspace_id=UUID(int=0),
                source=trigger_name,
                content=str(event_data)[:2000],
                raw_payload=payload,
                reason=f"No ingestor for trigger: {trigger_name}",
            )
            db.add(unrouted)
            db.commit()
        except Exception:
            logger.exception("Failed to store unrouted webhook event")
            db.rollback()
        return {
            "status": "unrouted",
            "trigger_name": trigger_name,
            "reason": f"No ingestor for trigger: {trigger_name}",
        }

    # Route the envelope through the universal router
    universal_router = UniversalRouter(db, cache=get_routing_cache())
    try:
        decision = await universal_router.route(envelope)
    except Exception:
        logger.exception("Router failed for webhook event")
        decision = None

    if decision is None:
        # No route found — already stored as unrouted by router
        return {
            "status": "unrouted",
            "trigger_name": trigger_name,
            "entity_id": entity_id,
            "reason": "No route found",
        }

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
        "trigger_name": trigger_name,
        "entity_id": entity_id,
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
            status = result.get("status", "unknown")
            logger.info(
                f"[webhook] Agent {agent_id} execution completed: status={status}"
            )
    except Exception:
        logger.exception(f"[webhook] Agent {agent_id} dispatch failed")


async def _dispatch_workflow(
    workflow_id: int,
    envelope: "RequestEnvelope",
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
):
    """
    Unsubscribe from a trigger.
    """
    client = get_composio_client()
    
    subscription = db.query(TriggerSubscription).filter(
        TriggerSubscription.id == subscription_id
    ).first()
    
    if not subscription:
        raise HTTPException(status_code=404, detail="Subscription not found")
    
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
