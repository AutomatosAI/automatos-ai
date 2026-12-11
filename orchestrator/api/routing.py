"""
Routing API endpoints (PRD-50: US-010, US-011).

Admin endpoints for managing routing rules, viewing decisions,
recording corrections, inspecting cache statistics, and setting up
trigger subscriptions.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.composio.app_triggers import TRIGGER_TAKEN_MESSAGE, TriggerTaken
from core.database.database import get_db
from core.models.composio import TriggerSubscription
from core.models.routing import (
    ChannelSource,
    RoutingDecisionRecord,
    RoutingRule,
)
from core.routing.cache import get_routing_cache
from config import config

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/routing", tags=["Routing"])

# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class CreateRuleRequest(BaseModel):
    source_pattern: Optional[str] = None
    intent_keywords: List[str] = Field(default_factory=list)
    target_agent_id: Optional[int] = None
    target_workflow_id: Optional[int] = None
    priority: int = 0


class RuleResponse(BaseModel):
    id: int
    workspace_id: UUID
    source_pattern: Optional[str]
    intent_keywords: List[str]
    target_agent_id: Optional[int]
    target_workflow_id: Optional[int]
    priority: int
    is_active: bool
    created_at: str

    class Config:
        from_attributes = True


class DecisionResponse(BaseModel):
    id: int
    request_id: UUID
    envelope_hash: str
    source: str
    route_type: str
    agent_id: Optional[int]
    workflow_id: Optional[int]
    confidence: float
    cached: bool
    was_corrected: bool
    corrected_agent_id: Optional[int]
    created_at: str

    class Config:
        from_attributes = True


class CorrectionRequest(BaseModel):
    request_id: UUID
    correct_agent_id: int


class TriggerSetupRequest(BaseModel):
    trigger_name: str = Field(
        default="JIRA_NEW_ISSUE_TRIGGER",
        description="Composio trigger name to subscribe to",
    )
    project_key: str = Field(
        default="PILOT",
        description="Jira project key to monitor",
    )
    agent_id: Optional[int] = Field(
        default=None,
        description="Agent ID to route triggered events to (optional)",
    )
    workflow_id: Optional[int] = Field(
        default=None,
        description="Workflow ID to route triggered events to (optional)",
    )
    trigger_config: Optional[Dict[str, Any]] = Field(
        default=None,
        description="The trigger's own settings at Composio, passed through as given (optional)",
    )


# ---------------------------------------------------------------------------
# GET /api/routing/decisions
# ---------------------------------------------------------------------------


@router.get("/decisions")
def list_decisions(
    source: Optional[str] = Query(None, description="Filter by source channel"),
    agent_id: Optional[int] = Query(None, description="Filter by routed agent_id"),
    was_corrected: Optional[bool] = Query(None, description="Filter by correction status"),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=1000),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List the workspace's recent routing decisions with optional filters. Paginated.

    The router stores every decision with its envelope's workspace, so a row
    without one belongs to no caller and is listed for none."""
    try:
        query = db.query(RoutingDecisionRecord).filter(
            RoutingDecisionRecord.workspace_id == ctx.workspace_id
        ).order_by(RoutingDecisionRecord.created_at.desc())

        if source is not None:
            query = query.filter(RoutingDecisionRecord.source == source)
        if agent_id is not None:
            query = query.filter(RoutingDecisionRecord.agent_id == agent_id)
        if was_corrected is not None:
            query = query.filter(RoutingDecisionRecord.was_corrected == was_corrected)

        decisions = query.offset(skip).limit(limit).all()

        return [
            {
                "id": d.id,
                "request_id": str(d.request_id),
                "envelope_hash": d.envelope_hash,
                "source": d.source,
                "route_type": d.route_type,
                "agent_id": d.agent_id,
                "workflow_id": d.workflow_id,
                "confidence": d.confidence,
                "cached": d.cached,
                "was_corrected": d.was_corrected,
                "corrected_agent_id": d.corrected_agent_id,
                "created_at": str(d.created_at),
            }
            for d in decisions
        ]
    except Exception as e:
        logger.error("Error listing routing decisions: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# POST /api/routing/rules
# ---------------------------------------------------------------------------


@router.post("/rules", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def create_rule(
    body: CreateRuleRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Create a routing rule for the workspace."""
    try:
        if body.target_agent_id is None and body.target_workflow_id is None:
            raise HTTPException(
                status_code=400,
                detail="Either target_agent_id or target_workflow_id is required",
            )
        # F149: a rule routes only to this workspace's agents and playbooks.
        from core.security.workspace_scope import routing_target_error

        refused = routing_target_error(db, ctx.workspace_id, body.target_agent_id, body.target_workflow_id)
        if refused:
            raise HTTPException(status_code=400, detail=refused)

        rule = RoutingRule(
            workspace_id=ctx.workspace_id,
            source_pattern=body.source_pattern,
            intent_keywords=body.intent_keywords,
            target_agent_id=body.target_agent_id,
            target_workflow_id=body.target_workflow_id,
            priority=body.priority,
            is_active=True,
        )
        db.add(rule)
        db.commit()
        db.refresh(rule)

        return {
            "id": rule.id,
            "workspace_id": str(rule.workspace_id),
            "source_pattern": rule.source_pattern,
            "intent_keywords": rule.intent_keywords,
            "target_agent_id": rule.target_agent_id,
            "target_workflow_id": rule.target_workflow_id,
            "priority": rule.priority,
            "is_active": rule.is_active,
            "created_at": str(rule.created_at),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error creating routing rule: %s", e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# GET /api/routing/rules
# ---------------------------------------------------------------------------


@router.get("/rules")
def list_rules(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List all active routing rules for the workspace."""
    try:
        rules = (
            db.query(RoutingRule)
            .filter(
                RoutingRule.workspace_id == ctx.workspace_id,
                RoutingRule.is_active.is_(True),
            )
            .order_by(RoutingRule.priority.desc())
            .all()
        )

        return [
            {
                "id": r.id,
                "workspace_id": str(r.workspace_id),
                "source_pattern": r.source_pattern,
                "intent_keywords": r.intent_keywords,
                "target_agent_id": r.target_agent_id,
                "target_workflow_id": r.target_workflow_id,
                "priority": r.priority,
                "is_active": r.is_active,
                "created_at": str(r.created_at),
            }
            for r in rules
        ]
    except Exception as e:
        logger.error("Error listing routing rules: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# DELETE /api/routing/rules/{rule_id}
# ---------------------------------------------------------------------------


@router.delete("/rules/{rule_id}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def delete_rule(
    rule_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Soft-delete a routing rule (sets is_active=False)."""
    try:
        rule = (
            db.query(RoutingRule)
            .filter(
                RoutingRule.id == rule_id,
                RoutingRule.workspace_id == ctx.workspace_id,
            )
            .first()
        )

        if rule is None:
            raise HTTPException(status_code=404, detail="Routing rule not found")

        rule.is_active = False
        db.commit()

        return {"status": "deleted", "rule_id": rule_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error deleting routing rule: %s", e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# POST /api/routing/corrections
# ---------------------------------------------------------------------------


@router.post("/corrections", dependencies=[Depends(require_workspace_permission("agents:update"))])
def record_correction(
    body: CorrectionRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Record a user correction for a routing decision of the caller's workspace.

    Another workspace's decision, or a row stored without a workspace (it
    belongs to no caller), answers 404 like a missing one, and the corrected
    agent must be an agent of the workspace. Updates the
    routing_decisions table and feeds back into the cache.
    """
    try:
        # Find the original decision, in this workspace only
        decision = (
            db.query(RoutingDecisionRecord)
            .filter(
                RoutingDecisionRecord.request_id == body.request_id,
                RoutingDecisionRecord.workspace_id == ctx.workspace_id,
            )
            .first()
        )

        if decision is None:
            raise HTTPException(
                status_code=404, detail="Routing decision not found"
            )
        from core.security.workspace_scope import agent_in_workspace

        if not agent_in_workspace(db, body.correct_agent_id, ctx.workspace_id):
            raise HTTPException(status_code=400, detail="correct_agent_id is not an agent of this workspace")

        # Mark as corrected in DB
        decision.was_corrected = True
        decision.corrected_agent_id = body.correct_agent_id
        db.commit()

        # Feed correction into cache so routing improves immediately.
        # The cache tracks repeated corrections and auto-updates after 2+.
        if decision.content and decision.workspace_id and decision.source:
            try:
                source = ChannelSource(decision.source)
                get_routing_cache().record_correction(
                    workspace_id=decision.workspace_id,
                    content=decision.content,
                    source=source,
                    correct_agent_id=body.correct_agent_id,
                )
            except (ValueError, Exception) as e:
                logger.warning("Cache correction failed (non-blocking): %s", e)

        return {
            "status": "corrected",
            "request_id": str(body.request_id),
            "correct_agent_id": body.correct_agent_id,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error recording routing correction: %s", e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# GET /api/routing/cache/stats
# ---------------------------------------------------------------------------


@router.get("/cache/stats")
async def get_cache_stats(
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Return the workspace's routing cache statistics: size, hits, misses, hit rate, top routes."""
    try:
        return get_routing_cache().stats(ctx.workspace_id)
    except Exception as e:
        logger.error("Error getting cache stats: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# POST /api/routing/triggers/setup
# ---------------------------------------------------------------------------


def _setup_trigger_subscribe(db, ctx, body):
    """Subscribe the workspace to the Composio trigger and save it (``subscribe_trigger``:
    another target's active subscription is refused first); returns (subscription, callback_url)."""
    from core.composio.app_triggers import subscribe_trigger
    from core.composio.client import get_composio_client
    from core.composio.entity_manager import EntityManager

    # Resolve entity for the workspace
    entity_manager = EntityManager(db)
    entity = entity_manager.get_or_create_entity(ctx.workspace_id)

    # Recorded on our row. Composio sends every trigger's events to the project's one
    # webhook, so the SDK takes no callback URL per trigger.
    backend_url = config.BACKEND_URL or "http://localhost:8000"
    callback_url = f"{backend_url}/api/composio/webhook"

    subscription = subscribe_trigger(
        db, get_composio_client(), entity, body.trigger_name, callback_url,
        agent_id=body.agent_id, workflow_id=body.workflow_id, trigger_config=body.trigger_config,
    )
    return subscription, callback_url


@router.post("/triggers/setup", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def setup_trigger(
    body: TriggerSetupRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Set up a Jira trigger subscription via Composio.

    This is the API-based alternative to the ``scripts/setup_jira_trigger.py``
    management script.  It:

    1. Calls Composio SDK to subscribe to the given trigger.
    2. Creates a ``TriggerSubscription`` record in the database linking the
       trigger to an optional ``agent_id`` or ``workflow_id``.
    3. Returns the subscription details.

    **Webhook URL configuration:**
    After setup, ensure the callback URL is registered in your Composio
    dashboard (https://app.composio.dev → Project Settings → Webhooks).
    """
    # F149: a subscription routes only to this workspace's agents and playbooks.
    from core.security.workspace_scope import routing_target_error

    refused = routing_target_error(db, ctx.workspace_id, body.agent_id, body.workflow_id)
    if refused:
        raise HTTPException(status_code=400, detail=refused.replace("target_", ""))
    try:
        subscription, callback_url = _setup_trigger_subscribe(db, ctx, body)
        db.refresh(subscription)
        composio_subscription_id = subscription.composio_subscription_id

        return {
            "status": "subscribed",
            "subscription_id": subscription.id,
            "trigger_name": body.trigger_name,
            "project_key": body.project_key,
            "composio_subscription_id": composio_subscription_id,
            "callback_url": callback_url,
            "agent_id": body.agent_id,
            "workflow_id": body.workflow_id,
            "next_steps": (
                "Verify webhook URL in Composio dashboard: "
                "https://app.composio.dev → Project Settings → Webhooks. "
                f"Set webhook URL to: {callback_url}"
            ),
        }
    except HTTPException:
        raise
    except TriggerTaken as exc:
        raise HTTPException(status_code=409, detail=TRIGGER_TAKEN_MESSAGE) from exc
    except Exception as e:
        logger.error("Error setting up trigger: %s", e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# POST /api/routing/semantic/reindex  (PRD-64)
# ---------------------------------------------------------------------------


@router.post("/semantic/reindex", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def reindex_semantic_embeddings(
    force: bool = Query(False, description="Force re-embed even if unchanged"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Force regenerate semantic embeddings for all agents in the workspace."""
    try:
        from core.routing.semantic_indexer import embed_workspace_agents

        count = await embed_workspace_agents(ctx.workspace_id, db, force=force)

        # Report total agents vs embedded
        from core.models.core import Agent

        total = (
            db.query(Agent)
            .filter(
                Agent.workspace_id == ctx.workspace_id,
                Agent.status == "active",
            )
            .count()
        )
        embedded = (
            db.query(Agent)
            .filter(
                Agent.workspace_id == ctx.workspace_id,
                Agent.status == "active",
                Agent.semantic_embedding.isnot(None),
            )
            .count()
        )

        return {
            "status": "ok",
            "reindexed": count,
            "total_agents": total,
            "agents_with_embeddings": embedded,
            "force": force,
        }
    except Exception as e:
        logger.error("Error reindexing semantic embeddings: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to reindex semantic embeddings")


# ---------------------------------------------------------------------------
# GET /api/routing/semantic/status  (PRD-64)
# ---------------------------------------------------------------------------


@router.get("/semantic/status")
def semantic_status(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Check semantic embedding status for all agents in the workspace."""
    try:
        from core.models.core import Agent

        agents = (
            db.query(Agent)
            .filter(
                Agent.workspace_id == ctx.workspace_id,
                Agent.status == "active",
            )
            .all()
        )

        agent_status = []
        for a in agents:
            has_embedding = a.semantic_embedding is not None
            embedding_dims = len(a.semantic_embedding) if has_embedding else 0
            agent_status.append({
                "id": a.id,
                "name": a.name,
                "has_embedding": has_embedding,
                "embedding_dims": embedding_dims,
                "text_hash": a.semantic_text_hash,
            })

        return {
            "total_agents": len(agents),
            "agents_with_embeddings": sum(1 for a in agent_status if a["has_embedding"]),
            "agents": agent_status,
        }
    except Exception as e:
        logger.error("Error checking semantic status: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to check semantic status")
