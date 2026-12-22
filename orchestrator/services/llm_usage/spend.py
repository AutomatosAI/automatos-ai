"""What the workspace's model calls cost, compared, projected and questioned (PRD-54; moved here from
``api/llm_analytics.py`` for PRD-299 wave 4).

- ``model_comparison``: up to four models side by side, each route's catalogue price and context window and its
  usage (GET /api/analytics/llm/comparison and ``platform_get_model_comparison``);
- ``cost_projections``: the period's spend and the month projected from it, per route and per provider
  (GET /api/analytics/llm/projections and ``platform_get_cost_projections``);
- ``cost_recommendations``: rule-based suggestions over the last 30 days, naming agents by id only
  (GET /api/analytics/llm/recommendations and ``platform_get_cost_recommendations``).

Each reads the workspace's per-call rows alone (``reads.per_call_rows``).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, List, Optional, Sequence, Tuple

from sqlalchemy import case, desc, func
from sqlalchemy.orm import Session

from config import config
from core.llm.model_size import route_row
from core.llm.providers import describe_usage_provider
from core.models.core import LLMUsage
from services.llm_usage.reads import ROUTE_KEY_SEPARATOR, is_a_call, per_call_rows, period_start, route_facts
from services.llm_usage.shapes import CostProjectionResponse, ModelComparisonItem, ProjectedItem, Recommendation

# A projected month: the average day's cost × this many days.
PROJECTION_DAYS = 30
# The suggestions read the last 30 days; an agent and model pair is weighed from this many calls on.
RECOMMENDATION_PERIOD = "30d"
RECOMMENDATION_MIN_CALLS = 10
# A premium model's answers shorter than this many output tokens, on average, are simple outputs.
SHORT_ANSWER_TOKENS = 200


# ── Model comparison ─────────────────────────────────────────────────


def _compared_route(db: Session, workspace_id: Any, since: datetime, raw: str) -> Tuple[str, Optional[str], Any]:
    """(model id, serving provider, catalogue row or None) for one comparison entry.

    A route key (``model@provider``) pins the serving provider; a bare model id
    compares the route that served most of its usage.
    """
    mid, _, wanted_provider = raw.partition(ROUTE_KEY_SEPARATOR)
    served = (
        per_call_rows(db, workspace_id, since)
        .filter(LLMUsage.model_id == mid)
        .with_entities(LLMUsage.provider, func.count(LLMUsage.id).label("cnt"))
        .group_by(LLMUsage.provider)
        .order_by(desc("cnt"))
        .first()
    )
    provider_slug = wanted_provider or (served.provider if served else None)

    # PRD-285 §5.4: the route's row (on own_server, this workspace's server's), else a row by name
    # that is never one server's own_server row.
    registry = route_row(db, mid, provider_slug, workspace_id)
    return mid, provider_slug or (registry.serving_provider if registry else None), registry


def _comparison_usage(db: Session, workspace_id: Any, since: datetime, mid: str, provider_slug: Optional[str]):
    """One route's calls, tokens, cost, average latency and errors in the period."""
    usage_q = per_call_rows(db, workspace_id, since).filter(LLMUsage.model_id == mid)
    if provider_slug:
        usage_q = usage_q.filter(LLMUsage.provider == provider_slug)
    return usage_q.with_entities(
        func.count(LLMUsage.id).label("total_requests"),
        func.sum(LLMUsage.total_tokens).label("total_tokens"),
        func.sum(LLMUsage.total_cost).label("total_cost"),
        func.avg(LLMUsage.latency_ms).label("avg_latency_ms"),
        func.sum(case((LLMUsage.status == "error", 1), else_=0)).label("errors"),
    ).first()


def _comparison_item(db: Session, workspace_id: Any, since: datetime, raw: str) -> ModelComparisonItem:
    """One model's side of the comparison: its catalogue facts and its usage in the period."""
    mid, provider_slug, registry = _compared_route(db, workspace_id, since, raw)
    facts = describe_usage_provider(provider_slug)
    usage = _comparison_usage(db, workspace_id, since, mid, provider_slug)

    total_requests = usage.total_requests or 0 if usage else 0
    error_count = int(usage.errors or 0) if usage else 0
    error_rate = error_count / total_requests if total_requests > 0 else 0.0
    success_rate = 1.0 - error_rate

    return ModelComparisonItem(
        model_id=mid,
        display_name=registry.display_name if registry else mid,
        provider=facts["slug"],
        provider_label=facts["label"],
        billing=facts["billing"],
        input_cost_per_1k=registry.input_cost_per_1k_tokens if registry else None,
        output_cost_per_1k=registry.output_cost_per_1k_tokens if registry else None,
        context_window=registry.context_window if registry else None,
        total_requests=total_requests,
        total_tokens=int(usage.total_tokens or 0) if usage else 0,
        total_cost=float(usage.total_cost or 0) if usage else 0.0,
        avg_latency_ms=float(usage.avg_latency_ms) if usage and usage.avg_latency_ms else None,
        error_rate=round(error_rate, 4),
        success_rate=round(success_rate, 4),
    )


def model_comparison(db: Session, workspace_id: Any, since: datetime, raw_ids: Sequence[str]) -> List[ModelComparisonItem]:
    """Each of ``raw_ids`` (a model id, or a route key ``model@provider``) compared over the workspace's calls
    since ``since``, in the order given. A model no row and no catalogue knows answers zeros."""
    return [_comparison_item(db, workspace_id, since, raw) for raw in raw_ids]


# ── Cost projections ─────────────────────────────────────────────────


def _per_day(cost: float, days_with_data: int) -> float:
    """``cost`` spread over the days that had calls (0.0 with none)."""
    return cost / days_with_data if days_with_data > 0 else 0.0


def _previous_period_cost(db: Session, workspace_id: Any, since: datetime, delta: timedelta) -> float:
    """The workspace's spend in the period of the same length just before ``since``."""
    return float(
        db.query(func.sum(LLMUsage.total_cost))
        .filter(
            LLMUsage.workspace_id == workspace_id,
            LLMUsage.created_at >= since - delta,
            LLMUsage.created_at < since,
            is_a_call(),
        )
        .scalar() or 0.0
    )


def _projected_routes(base, days_with_data: int) -> List[ProjectedItem]:
    """Each route's (model × serving provider) projected month, costliest first."""
    rows = (
        base.with_entities(
            LLMUsage.model_id,
            LLMUsage.provider,
            func.sum(LLMUsage.total_cost).label("cost"),
            func.sum(LLMUsage.total_tokens).label("tokens"),
        )
        .group_by(LLMUsage.model_id, LLMUsage.provider)
        .order_by(desc("cost"), desc("tokens"))
        .all()
    )
    projected = []
    for r in rows:
        route_cost = float(r.cost or 0)
        facts = route_facts(r.model_id, r.provider)
        projected.append(ProjectedItem(
            key=facts["key"],
            projected_monthly_cost=round(_per_day(route_cost, days_with_data) * PROJECTION_DAYS, 6),
            current_period_cost=round(route_cost, 6),
            current_period_tokens=int(r.tokens or 0),
            label=facts["label"],
            model_id=facts["model_id"],
            provider=facts["provider"],
            provider_label=facts["provider_label"],
            billing=facts["billing"],
        ))
    return projected


def _projected_providers(base, days_with_data: int) -> List[ProjectedItem]:
    """Each serving provider's projected month, costliest first."""
    rows = (
        base.with_entities(
            LLMUsage.provider.label("key"),
            func.sum(LLMUsage.total_cost).label("cost"),
            func.sum(LLMUsage.total_tokens).label("tokens"),
        )
        .group_by(LLMUsage.provider)
        .order_by(desc("cost"), desc("tokens"))
        .all()
    )
    projected = []
    for r in rows:
        prov_cost = float(r.cost or 0)
        facts = describe_usage_provider(r.key)
        projected.append(ProjectedItem(
            key=facts["slug"],
            projected_monthly_cost=round(_per_day(prov_cost, days_with_data) * PROJECTION_DAYS, 6),
            current_period_cost=round(prov_cost, 6),
            current_period_tokens=int(r.tokens or 0),
            label=facts["label"],
            provider=facts["slug"],
            provider_label=facts["label"],
            billing=facts["billing"],
        ))
    return projected


def cost_projections(db: Session, workspace_id: Any, delta: timedelta) -> CostProjectionResponse:
    """The workspace's spend over the last ``delta`` and the month projected from it: the average day is taken
    over the days that had calls (the honest average for sparse usage), and the change is against the period of
    the same length before."""
    since = datetime.utcnow() - delta
    base = per_call_rows(db, workspace_id, since)
    current_cost = float(base.with_entities(func.sum(LLMUsage.total_cost)).scalar() or 0.0)
    days_with_data = (
        base.with_entities(func.count(func.distinct(func.date(LLMUsage.created_at)))).scalar() or 0
    )
    daily_avg = _per_day(current_cost, days_with_data)

    prev_cost = _previous_period_cost(db, workspace_id, since, delta)
    change_percent = None
    if prev_cost > 0:
        change_percent = round(((current_cost - prev_cost) / prev_cost) * 100, 2)

    return CostProjectionResponse(
        current_period_cost=round(current_cost, 6),
        daily_average=round(daily_avg, 6),
        projected_monthly=round(daily_avg * PROJECTION_DAYS, 6),
        change_percent=change_percent,
        projected_by_model=_projected_routes(base, days_with_data),
        projected_by_provider=_projected_providers(base, days_with_data),
    )


# ── Cost recommendations ─────────────────────────────────────────────


def _agent_model_usage(db: Session, workspace_id: Any) -> List[Any]:
    """Per agent and model over the suggestions' period: calls, cost and average output tokens, for a pair with
    at least ``RECOMMENDATION_MIN_CALLS`` calls."""
    return (
        per_call_rows(db, workspace_id, period_start(RECOMMENDATION_PERIOD))
        .filter(LLMUsage.agent_id.isnot(None))
        .with_entities(
            LLMUsage.agent_id,
            LLMUsage.model_id,
            func.count(LLMUsage.id).label("cnt"),
            func.sum(LLMUsage.total_cost).label("cost"),
            func.avg(LLMUsage.output_tokens).label("avg_output"),
        )
        .group_by(LLMUsage.agent_id, LLMUsage.model_id)
        .having(func.count(LLMUsage.id) >= RECOMMENDATION_MIN_CALLS)
        .all()
    )


def _switch_suggestion(row: Any, budget_models: str, savings_ratio: float) -> Recommendation:
    """The suggestion for one agent that used a premium model for short answers, naming the agent by id."""
    return Recommendation(
        type="cost_optimization",
        title=f"Switch Agent {row.agent_id} to a cheaper model",
        description=(
            f"Agent {row.agent_id} used {row.model_id} for {row.cnt} requests "
            f"with avg {int(row.avg_output or 0)} output tokens. "
            f"Consider {budget_models} for simple outputs."
        ),
        potential_savings=round(float(row.cost or 0) * savings_ratio, 2),
        affected_agent_ids=[row.agent_id] if row.agent_id else [],
    )


def cost_recommendations(db: Session, workspace_id: Any) -> List[Recommendation]:
    """Cost-saving suggestions from the last 30 days: each agent that sent a premium model
    (``config.PREMIUM_MODELS``) at least ``RECOMMENDATION_MIN_CALLS`` calls with short answers, with the budget
    models to consider; one informational entry when there is nothing to suggest."""
    premium_models = {m.strip() for m in config.PREMIUM_MODELS.split(",") if m.strip()}
    recs = [
        _switch_suggestion(row, config.BUDGET_MODELS, config.PREMIUM_TO_BUDGET_SAVINGS_RATIO)
        for row in _agent_model_usage(db, workspace_id)
        if row.model_id in premium_models and (row.avg_output or 0) < SHORT_ANSWER_TOKENS
    ]
    if recs:
        return recs
    return [Recommendation(
        type="info",
        title="No optimization suggestions",
        description="Your model usage looks well-optimized. Keep it up!",
    )]


__all__ = ["PROJECTION_DAYS", "RECOMMENDATION_MIN_CALLS", "SHORT_ANSWER_TOKENS", "cost_projections",
           "cost_recommendations", "model_comparison"]
