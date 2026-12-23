"""
LLM Analytics & Usage Tracking API (PRD-54)
=============================================

Usage tracking, cost analytics, optimization recommendations,
and OpenRouter integration (credits, key info, activity sync).

The workspace's reads (usage, summary, daily cost by route, comparison,
projections, recommendations) live in ``services.llm_usage``, which the
analytics platform actions call too (PRD-299 wave 4): a route and its
action give the same numbers for the same rows.
"""

import asyncio
import logging
from typing import List, Literal, Optional, Dict, Any, get_args
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import func, desc

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.super_admin import require_super_admin
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import get_db
from core.models.core import LLMUsage, Agent, RecipeExecution
from core.models import WorkflowTemplate as WorkflowRecipe
from core.models.workspaces import Workspace
from core import editions
from core.llm.providers import describe_usage_provider
from core.workspaces.audit_route import records
from config import config
from services.llm_usage.reads import (
    ACTIVITY_SYNC_REQUEST_TYPE,
    PERIOD_MAP,
    UsageGrouping,
    UsagePeriod,
    daily_cost_by_route,
    per_call_rows,
    period_start,
    route_facts,
    usage_groups,
    usage_summary,
)
from services.llm_usage.shapes import (
    CostProjectionResponse,
    ModelComparisonItem,
    Recommendation,
    UsageGroup,
    UsageSummary,
)
from services.llm_usage.spend import cost_projections, cost_recommendations, model_comparison

logger = logging.getLogger(__name__)

# The most models one comparison compares.
MAX_COMPARED_MODELS = 4
# GET /costs's ``breakdown``, each with the column it sums by; anything else is answered 422, never defaulted.
COST_BREAKDOWN_COLUMNS = {"model": LLMUsage.model_id, "provider": LLMUsage.provider, "agent": LLMUsage.agent_id,
                          "is_byok": LLMUsage.is_byok, "daily": func.date(LLMUsage.created_at)}
CostBreakdownBy = Literal["model", "provider", "agent", "is_byok", "daily"]


def _platform_calls(db: Session, since: datetime):
    return db.query(LLMUsage).filter(
        LLMUsage.created_at >= since,
        LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE,
    )

# PRD-143 S7 locked BOTH routers to super-admin; 2026-07-30 (Gerard) relaxes
# the workspace-scoped router to workspace owners/admins: every endpoint here
# already filters LLMUsage by ctx.workspace_id (audited — no cross-workspace
# reads), so an owner/admin sees exactly their own workspace's analytics.
# require_workspace_admin passes super_admin unconditionally. The cross-
# workspace aggregate surface below (admin_router) stays super-admin-only.
router = APIRouter(
    prefix="/api/analytics/llm",
    tags=["LLM Analytics"],
    dependencies=[Depends(require_workspace_admin)],
)
admin_router = APIRouter(
    prefix="/api/admin/analytics",
    tags=["Admin Analytics"],
    dependencies=[Depends(require_super_admin)],
)
# Mutating obs routes never relax (authz boundary sweep enforces exactly one
# auth bucket per route) — the OpenRouter sync POST lives on its own
# super-admin-only router at the SAME path prefix, outside the workspace-admin
# relax above.
sync_router = APIRouter(
    prefix="/api/analytics/llm",
    tags=["LLM Analytics"],
    dependencies=[Depends(require_super_admin)],
)


# ── Pydantic schemas ─────────────────────────────────────────────────

class CostBreakdown(BaseModel):
    key: str
    input_cost: float
    output_cost: float
    total_cost: float
    request_count: int


# ── Endpoints ─────────────────────────────────────────────────────────


@router.get("/usage", response_model=List[UsageGroup])
def get_usage(
    period: UsagePeriod = Query("7d", description="1h|24h|7d|30d|90d"),
    group_by: UsageGrouping = Query("model", description=" | ".join(get_args(UsageGrouping))),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Token usage grouped by dimension.

    ``route`` (model × serving provider) is the honest unit of cost: a free
    NVIDIA route and a paid OpenRouter route for the same vendor model are two
    rows. ``execution`` groups by the thing that spent (``mission:<id>``,
    ``board_task:<id>``, ``chat:<id>``) so a mission's cost can be joined back.
    """
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")
    return usage_groups(db, ctx.workspace_id, period_start(period), group_by)


@router.get("/costs", response_model=List[CostBreakdown])
def get_costs(
    period: UsagePeriod = Query("7d"),
    breakdown: CostBreakdownBy = Query("model", description="model|provider|agent|is_byok|daily"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Cost breakdown by dimension."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    since = period_start(period)
    group_col = COST_BREAKDOWN_COLUMNS[breakdown]

    rows = (
        per_call_rows(db, ctx.workspace_id, since)
        .with_entities(
            group_col.label("key"),
            func.sum(LLMUsage.input_cost).label("input_cost"),
            func.sum(LLMUsage.output_cost).label("output_cost"),
            func.sum(LLMUsage.total_cost).label("total_cost"),
            func.count(LLMUsage.id).label("request_count"),
        )
        .group_by(group_col)
        .order_by(desc("total_cost"))
        .all()
    )

    return [
        CostBreakdown(
            key=str(r.key or "unknown"),
            input_cost=float(r.input_cost or 0),
            output_cost=float(r.output_cost or 0),
            total_cost=float(r.total_cost or 0),
            request_count=r.request_count,
        )
        for r in rows
    ]


@router.get("/summary", response_model=UsageSummary)
def get_summary(
    period: UsagePeriod = Query("7d"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Dashboard summary: totals, cache share, top routes, per-provider split, cost trend."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")
    return usage_summary(db, ctx.workspace_id, period_start(period))


@router.get("/recommendations", response_model=List[Recommendation])
def get_recommendations(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Rule-based cost optimization suggestions from the last 30 days of usage."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")
    return cost_recommendations(db, ctx.workspace_id)


# ── Daily Cost by Model (for multi-line chart) ──────────────────────


@router.get("/costs/daily-by-model")
def get_daily_costs_by_model(
    period: UsagePeriod = Query("30d", description="7d|30d|90d"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Daily cost per ROUTE (model × serving provider) for the multi-line chart.

    ``models`` holds the series keys (``<model>@<provider>``), ``routes`` the
    facts behind each key (label, provider, billing) — a free route and a paid
    route for the same vendor model are two lines.
    """
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")
    return daily_cost_by_route(db, ctx.workspace_id, period_start(period))


# ── Model Comparison ─────────────────────────────────────────────────


@router.get("/comparison", response_model=List[ModelComparisonItem])
def get_model_comparison(
    model_ids: str = Query(..., description="Comma-separated model IDs (max 4)"),
    period: UsagePeriod = Query("30d", description="7d|30d|90d"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Compare selected models side-by-side: each route's catalogue price and context, and its usage."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    ids = [m.strip() for m in model_ids.split(",") if m.strip()]
    if len(ids) > MAX_COMPARED_MODELS:
        raise HTTPException(400, "Maximum 4 models for comparison")
    if not ids:
        raise HTTPException(400, "At least one model_id required")
    return model_comparison(db, ctx.workspace_id, period_start(period), ids)


# ── Cost Projections ─────────────────────────────────────────────────


@router.get("/projections", response_model=CostProjectionResponse)
def get_cost_projections(
    period: UsagePeriod = Query("30d", description="7d|30d|90d"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Projected monthly costs based on current usage trajectory."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")
    return cost_projections(db, ctx.workspace_id, PERIOD_MAP[period])


# ── OpenRouter helpers ────────────────────────────────────────────────

def _resolve_openrouter_key(workspace_id, db: Session, byok_only: bool = False) -> str:
    """
    Find the OpenRouter API key for a workspace.
    Priority: the workspace's own key as the resolver reads it (key_resolver.own_key) → env OPENROUTER_API_KEY.
    If byok_only=True, only returns workspace BYOK keys (blocks env fallback).
    Raises HTTPException 404 if not found.

    F244 (night 7): where Automatos does not bill, the owner pays for every call, so the balance
    is the one on the key the calls use (core.llm.key_resolver): night 7's card said "No OpenRouter
    API key configured" beside $22.65 of spend on the operator workspace's key. Where it bills, the
    rule above holds: a tenant never reads the operator's balance.
    """
    if not editions.current().billing and not byok_only:
        from core.llm.key_resolver import resolve_provider_key

        resolved = resolve_provider_key(db, "openrouter", workspace_id=workspace_id)
        if resolved is not None:
            return resolved.api_key
    from core.llm.key_resolver import own_key

    own = own_key(db, "openrouter", workspace_id)  # the key a call would use: lock, setting and switch hold
    if own is not None:
        return own.api_key

    if not byok_only:
        env_key = config.OPENROUTER_API_KEY
        if env_key:
            return env_key

    raise HTTPException(
        404,
        "No OpenRouter API key configured. Add one in Settings → Models."
        if byok_only
        else "No OpenRouter API key configured. Add one in Settings → Models or set OPENROUTER_API_KEY.",
    )


# ── OpenRouter endpoints ─────────────────────────────────────────────


class OpenRouterSyncResponse(BaseModel):
    synced: int
    skipped: int
    error: Optional[str] = None


class OpenRouterCreditsResponse(BaseModel):
    total_credits: float
    total_usage: float


class OpenRouterKeyInfoResponse(BaseModel):
    limit: Optional[float] = None
    limit_remaining: Optional[float] = None
    usage_daily: float = 0
    usage_weekly: float = 0
    usage_monthly: float = 0
    is_free_tier: bool = False
    rate_limit: Dict[str, Any] = Field(default_factory=dict)


@sync_router.post(
    "/openrouter/sync",
    response_model=OpenRouterSyncResponse,
    summary="Trigger OpenRouter activity sync",
)
@records("openrouter:usage_synced", "openrouter")
async def sync_openrouter_activity(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Sync OpenRouter activity data into llm_usage for the current workspace.
    Only works with workspace BYOK keys to prevent cross-workspace data duplication."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    api_key = await asyncio.to_thread(_resolve_openrouter_key, ctx.workspace_id, db, byok_only=True)

    from core.llm.openrouter_analytics import OpenRouterAnalyticsService

    svc = OpenRouterAnalyticsService()
    result = await svc.sync_activity(api_key, ctx.workspace_id)
    return OpenRouterSyncResponse(**result)


@router.get(
    "/openrouter/credits",
    response_model=OpenRouterCreditsResponse,
    summary="Get OpenRouter credits balance",
)
async def get_openrouter_credits(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Return the OpenRouter account credits balance."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    api_key = await asyncio.to_thread(_resolve_openrouter_key, ctx.workspace_id, db)

    from core.llm.openrouter_analytics import OpenRouterAnalyticsService

    svc = OpenRouterAnalyticsService()
    data = await svc.get_credits(api_key)
    if data is None:
        raise HTTPException(502, "Failed to fetch credits from OpenRouter")

    return OpenRouterCreditsResponse(**data)


@router.get(
    "/openrouter/key-info",
    response_model=OpenRouterKeyInfoResponse,
    summary="Get OpenRouter key usage stats",
)
async def get_openrouter_key_info(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Return OpenRouter key limits and daily/weekly/monthly usage stats."""
    if not ctx.workspace_id:
        raise HTTPException(400, "Workspace context required")

    api_key = await asyncio.to_thread(_resolve_openrouter_key, ctx.workspace_id, db)

    from core.llm.openrouter_analytics import OpenRouterAnalyticsService

    svc = OpenRouterAnalyticsService()
    data = await svc.get_key_info(api_key)
    if data is None:
        raise HTTPException(502, "Failed to fetch key info from OpenRouter")

    return OpenRouterKeyInfoResponse(**data)


# ── Admin Analytics schemas ──────────────────────────────────────────


class WorkspaceCostEntry(BaseModel):
    workspace_id: str
    workspace_name: str
    plan: str
    total_cost: float
    total_tokens: int
    total_requests: int
    top_model: Optional[str] = None


class ByokCostSplit(BaseModel):
    platform_cost: float
    platform_requests: int
    byok_cost: float
    byok_requests: int


class AdminCostAnalyticsResponse(BaseModel):
    total_platform_cost: float
    total_tokens: int
    total_requests: int
    byok_split: Optional[ByokCostSplit] = None
    cost_by_workspace: List[WorkspaceCostEntry] = Field(default_factory=list)
    cost_by_provider: List[CostBreakdown] = Field(default_factory=list)
    daily_cost_trend: List[Dict[str, Any]] = Field(default_factory=list)


# ── Admin Analytics endpoints ────────────────────────────────────────


def _admin_costs_totals(db, since):
    """Platform-wide cost, tokens and request totals since `since`."""
    # Platform-wide aggregates (no workspace filter)
    agg = (
        db.query(
            func.sum(LLMUsage.total_cost).label("total_cost"),
            func.sum(LLMUsage.total_tokens).label("total_tokens"),
            func.count(LLMUsage.id).label("total_requests"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .first()
    )

    total_platform_cost = float(agg.total_cost or 0) if agg else 0.0
    total_tokens = int(agg.total_tokens or 0) if agg else 0
    total_requests = agg.total_requests or 0 if agg else 0
    return total_platform_cost, total_tokens, total_requests


def _admin_costs_top_model(db, r, since):
    """The workspace's highest-cost model row in the period (or None)."""
    # Find top model for this workspace in the period
    top_model_row = (
        db.query(
            LLMUsage.model_id,
            func.sum(LLMUsage.total_cost).label("cost"),
        )
        .filter(
            LLMUsage.workspace_id == r.workspace_id,
            LLMUsage.created_at >= since,
            LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE,
        )
        .group_by(LLMUsage.model_id)
        .order_by(desc("cost"))
        .first()
    )
    return top_model_row


def _admin_costs_workspace_rows(db, since):
    """Per-workspace cost rows plus a map of workspace id to Workspace."""
    # Cost by workspace
    ws_rows = (
        db.query(
            LLMUsage.workspace_id,
            func.sum(LLMUsage.total_cost).label("total_cost"),
            func.sum(LLMUsage.total_tokens).label("total_tokens"),
            func.count(LLMUsage.id).label("total_requests"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .group_by(LLMUsage.workspace_id)
        .order_by(desc("total_cost"))
        .all()
    )

    # Lookup workspace names and plans
    ws_ids = [r.workspace_id for r in ws_rows if r.workspace_id]
    ws_map: Dict[Any, Any] = {}
    if ws_ids:
        workspaces = db.query(Workspace).filter(Workspace.id.in_(ws_ids)).all()
        ws_map = {str(w.id): w for w in workspaces}
    return ws_rows, ws_map


def _admin_costs_by_provider(db, since):
    """Cost breakdown per usage provider."""
    # Cost by provider (platform-wide)
    provider_rows = (
        db.query(
            LLMUsage.provider.label("key"),
            func.sum(LLMUsage.input_cost).label("input_cost"),
            func.sum(LLMUsage.output_cost).label("output_cost"),
            func.sum(LLMUsage.total_cost).label("total_cost"),
            func.count(LLMUsage.id).label("request_count"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .group_by(LLMUsage.provider)
        .order_by(desc("total_cost"))
        .all()
    )

    cost_by_provider = [
        CostBreakdown(
            key=describe_usage_provider(r.key)["slug"],
            input_cost=float(r.input_cost or 0),
            output_cost=float(r.output_cost or 0),
            total_cost=float(r.total_cost or 0),
            request_count=r.request_count,
        )
        for r in provider_rows
    ]
    return cost_by_provider


def _admin_costs_daily_trend(db, since):
    """Daily platform-wide cost and request counts."""
    # Daily cost trend (platform-wide)
    trend_rows = (
        db.query(
            func.date(LLMUsage.created_at).label("day"),
            func.sum(LLMUsage.total_cost).label("cost"),
            func.count(LLMUsage.id).label("requests"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .group_by(func.date(LLMUsage.created_at))
        .order_by("day")
        .all()
    )

    daily_cost_trend = [
        {
            "date": str(t.day),
            "cost": round(float(t.cost or 0), 6),
            "requests": t.requests or 0,
        }
        for t in trend_rows
    ]
    return daily_cost_trend


def _admin_costs_byok_split(db, since):
    """BYOK versus platform cost and request split."""
    # BYOK vs platform cost split
    byok_rows = (
        db.query(
            LLMUsage.is_byok,
            func.sum(LLMUsage.total_cost).label("total_cost"),
            func.count(LLMUsage.id).label("request_count"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .group_by(LLMUsage.is_byok)
        .all()
    )
    byok_split_data = {r.is_byok: r for r in byok_rows}
    platform_row = byok_split_data.get(False)
    byok_row = byok_split_data.get(True)
    byok_split = ByokCostSplit(
        platform_cost=round(float(platform_row.total_cost or 0), 6) if platform_row else 0.0,
        platform_requests=platform_row.request_count or 0 if platform_row else 0,
        byok_cost=round(float(byok_row.total_cost or 0), 6) if byok_row else 0.0,
        byok_requests=byok_row.request_count or 0 if byok_row else 0,
    )
    return byok_split


@admin_router.get("/costs", response_model=AdminCostAnalyticsResponse)
def get_admin_cost_analytics(
    period: UsagePeriod = Query("30d", description="7d|30d|90d"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Platform-wide cost analytics across all workspaces (super-admin via the router-wide lock)."""
    delta = PERIOD_MAP[period]
    since = datetime.utcnow() - delta

    total_platform_cost, total_tokens, total_requests = _admin_costs_totals(db, since)

    ws_rows, ws_map = _admin_costs_workspace_rows(db, since)

    # Top model per workspace (subquery for each)
    cost_by_workspace = []
    for r in ws_rows:
        ws_id_str = str(r.workspace_id) if r.workspace_id else "unknown"
        ws = ws_map.get(ws_id_str)

        top_model_row = _admin_costs_top_model(db, r, since)

        cost_by_workspace.append(WorkspaceCostEntry(
            workspace_id=ws_id_str,
            workspace_name=ws.name if ws else ws_id_str,
            plan=ws.plan if ws else "unknown",
            total_cost=round(float(r.total_cost or 0), 6),
            total_tokens=int(r.total_tokens or 0),
            total_requests=r.total_requests or 0,
            top_model=top_model_row.model_id if top_model_row else None,
        ))

    cost_by_provider = _admin_costs_by_provider(db, since)

    daily_cost_trend = _admin_costs_daily_trend(db, since)

    byok_split = _admin_costs_byok_split(db, since)

    return AdminCostAnalyticsResponse(
        total_platform_cost=round(total_platform_cost, 6),
        total_tokens=total_tokens,
        total_requests=total_requests,
        byok_split=byok_split,
        cost_by_workspace=cost_by_workspace,
        cost_by_provider=cost_by_provider,
        daily_cost_trend=daily_cost_trend,
    )


# ── Comprehensive Admin Dashboard ────────────────────────────────────


def _admin_dashboard_totals(db, since):
    """Platform-wide cost, tokens and request totals since `since`."""
    # ── Platform-wide aggregates ──
    agg = (
        db.query(
            func.sum(LLMUsage.total_cost).label("total_cost"),
            func.sum(LLMUsage.total_tokens).label("total_tokens"),
            func.count(LLMUsage.id).label("total_requests"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .first()
    )
    total_cost = float(agg.total_cost or 0) if agg else 0.0
    total_tokens = int(agg.total_tokens or 0) if agg else 0
    total_requests = agg.total_requests or 0 if agg else 0
    return total_cost, total_tokens, total_requests


def _admin_dashboard_counts(db, since):
    """Agent, recipe and in-period execution counts keyed by workspace id."""
    # Agent / recipe counts per workspace  (batch queries)
    agent_counts = dict(
        db.query(Agent.workspace_id, func.count(Agent.id))
        .group_by(Agent.workspace_id)
        .all()
    )
    recipe_counts = dict(
        db.query(WorkflowRecipe.workspace_id, func.count(WorkflowRecipe.id))
        .filter(WorkflowRecipe.owner_type == "workspace")
        .group_by(WorkflowRecipe.workspace_id)
        .all()
    )
    execution_counts = dict(
        db.query(RecipeExecution.workspace_id, func.count(RecipeExecution.id))
        .filter(RecipeExecution.started_at >= since)
        .group_by(RecipeExecution.workspace_id)
        .all()
    )
    return agent_counts, recipe_counts, execution_counts


def _admin_dashboard_usage_map(db, since):
    """LLM usage per workspace id string."""
    # LLM usage per workspace
    ws_usage_rows = (
        db.query(
            LLMUsage.workspace_id,
            func.sum(LLMUsage.total_cost).label("cost"),
            func.sum(LLMUsage.total_tokens).label("tokens"),
            func.count(LLMUsage.id).label("requests"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .group_by(LLMUsage.workspace_id)
        .all()
    )
    ws_usage_map = {str(r.workspace_id): r for r in ws_usage_rows}
    return ws_usage_map


def _admin_dashboard_workspace_entries(all_ws, agent_counts, recipe_counts, execution_counts, ws_usage_map):
    """One dashboard entry per active workspace with its resource counts and usage."""
    workspaces = []
    for ws in all_ws:
        ws_id = str(ws.id)
        usage = ws_usage_map.get(ws_id)
        workspaces.append({
            "id": ws_id,
            "name": ws.name,
            "plan": ws.plan or "basic",  # PRD-222 W2·S1: entry tier (renamed from 'starter')
            "is_personal": ws.is_personal,
            "created_at": ws.created_at.isoformat() if ws.created_at else None,
            "agents": agent_counts.get(ws.id, 0),
            "recipes": recipe_counts.get(ws.id, 0),
            "executions": execution_counts.get(ws.id, 0),
            "cost": round(float(usage.cost or 0), 6) if usage else 0.0,
            "tokens": int(usage.tokens or 0) if usage else 0,
            "requests": usage.requests or 0 if usage else 0,
        })
    return workspaces


def _admin_dashboard_models(db, since):
    """Top 15 models platform-wide by cost."""
    # ── Top models platform-wide ──
    top_models = (
        db.query(
            LLMUsage.model_id,
            LLMUsage.provider,
            func.sum(LLMUsage.total_cost).label("cost"),
            func.sum(LLMUsage.total_tokens).label("tokens"),
            func.count(LLMUsage.id).label("requests"),
            func.count(func.distinct(LLMUsage.workspace_id)).label("workspace_count"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .group_by(LLMUsage.model_id, LLMUsage.provider)
        .order_by(desc("cost"))
        .limit(15)
        .all()
    )

    models = [
        {
            **route_facts(r.model_id, r.provider),
            "cost": round(float(r.cost or 0), 6),
            "tokens": int(r.tokens or 0),
            "requests": r.requests or 0,
            "workspace_count": r.workspace_count or 0,
        }
        for r in top_models
    ]
    return models


def _admin_dashboard_daily_by_provider(db, since):
    """Chart-ready daily cost series per provider."""
    # ── Daily cost by provider (for stacked area chart) ──
    daily_provider_rows = (
        db.query(
            func.date(LLMUsage.created_at).label("day"),
            LLMUsage.provider,
            func.sum(LLMUsage.total_cost).label("cost"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .group_by(func.date(LLMUsage.created_at), LLMUsage.provider)
        .order_by("day")
        .all()
    )

    # Pivot into chart-ready series
    providers_set: set = set()
    day_map: Dict[str, Dict[str, float]] = {}
    for r in daily_provider_rows:
        d = str(r.day)
        p = r.provider or "unknown"
        providers_set.add(p)
        if d not in day_map:
            day_map[d] = {}
        day_map[d][p] = round(float(r.cost or 0), 6)

    providers = sorted(providers_set)
    provider_labels = {p: describe_usage_provider(p)["label"] for p in providers}
    daily_by_provider = []
    for d in sorted(day_map.keys()):
        entry: Dict[str, Any] = {"date": d}
        for p in providers:
            entry[p] = day_map[d].get(p, 0)
        daily_by_provider.append(entry)
    return providers, provider_labels, daily_by_provider


def _admin_dashboard_byok_rows(db, since):
    """Platform (False) and BYOK (True) cost/request rows."""
    # ── BYOK vs Platform split ──
    byok_rows = (
        db.query(
            LLMUsage.is_byok,
            func.sum(LLMUsage.total_cost).label("cost"),
            func.count(LLMUsage.id).label("requests"),
        )
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .group_by(LLMUsage.is_byok)
        .all()
    )
    byok_map = {r.is_byok: r for r in byok_rows}
    p_row = byok_map.get(False)
    b_row = byok_map.get(True)
    return p_row, b_row


@admin_router.get("/dashboard")
def get_admin_dashboard(
    period: UsagePeriod = Query("30d", description="7d|30d|90d"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Comprehensive admin dashboard: workspaces with resource counts,
    platform-wide model usage, daily cost by provider, top models,
    and BYOK cost split.  All in a single call.
    """
    delta = PERIOD_MAP[period]
    since = datetime.utcnow() - delta

    total_cost, total_tokens, total_requests = _admin_dashboard_totals(db, since)

    # ── All workspaces ──
    all_ws = db.query(Workspace).filter(Workspace.is_active.is_(True)).all()
    total_workspaces = len(all_ws)

    agent_counts, recipe_counts, execution_counts = _admin_dashboard_counts(db, since)

    ws_usage_map = _admin_dashboard_usage_map(db, since)

    workspaces = _admin_dashboard_workspace_entries(
        all_ws, agent_counts, recipe_counts, execution_counts, ws_usage_map
    )

    # Sort by cost descending
    workspaces.sort(key=lambda w: w["cost"], reverse=True)

    models = _admin_dashboard_models(db, since)

    providers, provider_labels, daily_by_provider = _admin_dashboard_daily_by_provider(db, since)

    p_row, b_row = _admin_dashboard_byok_rows(db, since)

    # ── Revenue metrics ──
    # Compute daily average and projected monthly (for billing planning)
    days_with_data = (
        db.query(func.count(func.distinct(func.date(LLMUsage.created_at))))
        .filter(LLMUsage.created_at >= since, LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE)
        .scalar() or 0
    )
    daily_avg = total_cost / days_with_data if days_with_data > 0 else 0.0

    return {
        "overview": {
            "total_cost": round(total_cost, 6),
            "total_tokens": total_tokens,
            "total_requests": total_requests,
            "total_workspaces": total_workspaces,
            "daily_average": round(daily_avg, 6),
            "projected_monthly": round(daily_avg * 30, 6),
        },
        "byok_split": {
            "platform_cost": round(float(p_row.cost or 0), 6) if p_row else 0.0,
            "platform_requests": p_row.requests or 0 if p_row else 0,
            "byok_cost": round(float(b_row.cost or 0), 6) if b_row else 0.0,
            "byok_requests": b_row.requests or 0 if b_row else 0,
        },
        "workspaces": workspaces,
        "models": models,
        "daily_by_provider": {
            "providers": providers,
            "labels": provider_labels,
            "series": daily_by_provider,
        },
    }
