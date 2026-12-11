"""The workspace's model calls, summed (PRD-54; moved here from ``api/llm_analytics.py`` for PRD-299 wave 4).

Every read here is over the workspace's per-call rows of ``llm_usage`` in a period (``per_call_rows``): never the
copies the OpenRouter activity sync writes. Those copy OpenRouter's own daily report, a reconciliation source,
and summing them with the per-call rows counted every dollar twice.

- ``usage_groups``: the calls grouped by one of ``USAGE_GROUP_COLUMNS`` (GET /api/analytics/llm/usage and
  ``platform_get_llm_usage``);
- ``usage_summary``: totals, latency, errors, cache tokens, the top routes, the split by provider and the cost per
  day (GET /api/analytics/llm/summary and ``platform_get_llm_summary``);
- ``daily_cost_by_route``: the cost per day and route (GET /api/analytics/llm/costs/daily-by-model and
  ``platform_get_cost_breakdown`` grouped by ``day_and_route``).

A route is a model and the provider that served it: the same vendor model served free by one provider and paid
by another is two routes.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Literal, Optional, Tuple

from sqlalchemy import case, desc, func
from sqlalchemy.orm import Session

from core.llm.providers import describe_usage_provider
from core.models.core import Agent, LLMUsage
from services.llm_usage.shapes import ProviderUsage, UsageGroup, UsageSummary

# Rows the OpenRouter activity sync copies from OpenRouter's own daily report (see the module).
ACTIVITY_SYNC_REQUEST_TYPE = "activity_sync"
ROUTE_KEY_SEPARATOR = "@"
UNKNOWN = "unknown"

PERIOD_MAP = {
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
    "90d": timedelta(days=90),
}
DEFAULT_PERIOD = "7d"
# What a route's ``period`` may be: the keys of ``PERIOD_MAP``. Anything else is answered 422, never defaulted.
UsagePeriod = Literal["1h", "24h", "7d", "30d", "90d"]

# The columns the usage is grouped by, per ``group_by`` (model when unknown).
USAGE_GROUP_COLUMNS = {
    "model": (LLMUsage.model_id,),
    "route": (LLMUsage.model_id, LLMUsage.provider),
    "provider": (LLMUsage.provider,),
    "agent": (LLMUsage.agent_id,),
    "tier": (LLMUsage.tier,),
    "is_byok": (LLMUsage.is_byok,),
    "request_type": (LLMUsage.request_type,),
    "execution": (LLMUsage.execution_id,),
}
DEFAULT_GROUPING = "model"
# What GET /api/analytics/llm/usage's ``group_by`` may be: the keys of ``USAGE_GROUP_COLUMNS``.
UsageGrouping = Literal["model", "route", "provider", "agent", "tier", "is_byok", "request_type", "execution"]

# The summary's top routes: the five that cost most (then carried most tokens).
TOP_ROUTES_LIMIT = 5


def route_key(model_id: Optional[str], provider: Optional[str]) -> str:
    """One key per ROUTE — the same vendor model served by two providers (Kimi
    K3 on NVIDIA for free, on OpenRouter for $3/M) is two lines, never one."""
    return f"{model_id or UNKNOWN}{ROUTE_KEY_SEPARATOR}{provider or UNKNOWN}"


def route_facts(model_id: Optional[str], provider: Optional[str]) -> Dict[str, Any]:
    """A route's key, model, serving provider, the provider's label and how it bills, and the route's label."""
    facts = describe_usage_provider(provider)
    return {
        "key": route_key(model_id, provider),
        "model_id": model_id or UNKNOWN,
        "provider": facts["slug"],
        "provider_label": facts["label"],
        "billing": facts["billing"],
        "label": f"{model_id or UNKNOWN} · {facts['label']}",
    }


def period_start(period: str, default: str = DEFAULT_PERIOD) -> datetime:
    """When ``period`` (a key of ``PERIOD_MAP``; ``default`` when it is none) started, in naive UTC as
    ``llm_usage.created_at`` is stored."""
    return datetime.utcnow() - PERIOD_MAP.get(period, PERIOD_MAP[default])


def is_a_call() -> Any:
    """The clause that keeps a per-call row and leaves out the activity sync's copies."""
    return LLMUsage.request_type != ACTIVITY_SYNC_REQUEST_TYPE


def per_call_rows(db: Session, workspace_id: Any, since: datetime):
    """Every per-call row of the workspace in the period — never the sync copies."""
    return db.query(LLMUsage).filter(
        LLMUsage.workspace_id == workspace_id,
        LLMUsage.created_at >= since,
        is_a_call(),
    )


def _stamped_names(db: Session, workspace_id: Any, since: datetime, agent_ids: List[Any]) -> Dict[Any, str]:
    """F049: a deleted agent's name, stamped on its usage rows when it was deleted."""
    return {
        r.agent_id: r.agent_name
        for r in per_call_rows(db, workspace_id, since)
        .filter(LLMUsage.agent_id.in_(agent_ids), LLMUsage.agent_name.isnot(None))
        .with_entities(LLMUsage.agent_id, func.max(LLMUsage.agent_name).label("agent_name"))
        .group_by(LLMUsage.agent_id)
        .all()
    }


def _dominant_routes(db: Session, workspace_id: Any, since: datetime, agent_ids: List[Any]) -> List[Any]:
    """Each agent's routes in the period, the most used first per agent."""
    return (
        per_call_rows(db, workspace_id, since)
        .filter(LLMUsage.agent_id.in_(agent_ids))
        .with_entities(
            LLMUsage.agent_id,
            LLMUsage.model_id,
            LLMUsage.provider,
            func.count(LLMUsage.id).label("cnt"),
            func.sum(LLMUsage.total_tokens).label("tokens"),
        )
        .group_by(LLMUsage.agent_id, LLMUsage.model_id, LLMUsage.provider)
        .order_by(LLMUsage.agent_id, desc("cnt"), desc("tokens"))
        .all()
    )


def agent_facts(db: Session, workspace_id: Any, since: datetime, agent_ids: List[Any]) -> Dict[str, Dict[str, Any]]:
    """Per agent: its NAME (the system agent Auto and a deleted agent are not in
    the workspace's agent list, and used to render as "Agent #1 · deleted") and
    the ROUTE it used most in the period — what it actually ran on, not what
    its configuration says."""
    if not agent_ids:
        return {}
    names = {
        a.id: a.name
        for a in db.query(Agent.id, Agent.name).filter(Agent.id.in_(agent_ids)).all()
    }
    stamped = _stamped_names(db, workspace_id, since, agent_ids)
    out: Dict[str, Dict[str, Any]] = {}
    for row in _dominant_routes(db, workspace_id, since, agent_ids):
        key = str(row.agent_id)
        if key in out:
            continue
        facts = route_facts(row.model_id, row.provider)
        facts["label"] = names.get(row.agent_id) or stamped.get(row.agent_id) or f"Agent #{row.agent_id}"
        out[key] = facts
    for agent_id, name in names.items():
        out.setdefault(str(agent_id), {"label": name})
    return out


def usage_rows(db: Session, workspace_id: Any, since: datetime, group_cols: Tuple[Any, ...]):
    """The workspace's per-group call totals in the period, costliest first, then by tokens."""
    return (
        per_call_rows(db, workspace_id, since)
        .with_entities(
            *group_cols,
            func.count(LLMUsage.id).label("request_count"),
            func.sum(LLMUsage.input_tokens).label("input_tokens"),
            func.sum(LLMUsage.output_tokens).label("output_tokens"),
            func.sum(LLMUsage.total_tokens).label("total_tokens"),
            func.sum(LLMUsage.total_cost).label("total_cost"),
            func.sum(LLMUsage.cache_read_tokens).label("cache_read_tokens"),
            func.sum(LLMUsage.cache_write_tokens).label("cache_write_tokens"),
            func.sum(case((LLMUsage.status == "error", 1), else_=0)).label("error_count"),
            func.avg(LLMUsage.latency_ms).label("avg_latency_ms"),
        )
        .group_by(*group_cols)
        .order_by(desc("total_cost"), desc("total_tokens"))
        .all()
    )


def usage_key_and_facts(
    values: Tuple[Any, ...], group_by: str, agents: Dict[str, Dict[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    """A usage row's key and its route, model or agent facts, for ``group_by``."""
    if group_by == "route":
        facts = route_facts(values[0], values[1])
        return facts["key"], facts
    if group_by == "provider":
        facts = route_facts(None, values[0])
        return facts["provider"], {**facts, "label": facts["provider_label"]}
    if group_by == "model":
        return str(values[0] or UNKNOWN), {"model_id": values[0] or UNKNOWN, "label": values[0] or UNKNOWN}
    key = str(values[0] if values[0] is not None else UNKNOWN)
    return key, (agents.get(key, {}) if group_by == "agent" else {})


def usage_group(row: Any, key: str, facts: Dict[str, Any]) -> UsageGroup:
    """One usage row as the API answers it."""
    return UsageGroup(
        key=key,
        request_count=row.request_count,
        input_tokens=int(row.input_tokens or 0),
        output_tokens=int(row.output_tokens or 0),
        total_tokens=int(row.total_tokens or 0),
        total_cost=float(row.total_cost or 0),
        cache_read_tokens=int(row.cache_read_tokens or 0),
        cache_write_tokens=int(row.cache_write_tokens or 0),
        error_count=int(row.error_count or 0),
        avg_latency_ms=float(row.avg_latency_ms) if row.avg_latency_ms is not None else None,
        model_id=facts.get("model_id"),
        provider=facts.get("provider"),
        provider_label=facts.get("provider_label"),
        billing=facts.get("billing"),
        label=facts.get("label"),
    )


def usage_groups(db: Session, workspace_id: Any, since: datetime, group_by: str) -> List[UsageGroup]:
    """The workspace's calls since ``since`` grouped by ``group_by`` (a key of ``USAGE_GROUP_COLUMNS``; an unknown
    one groups by model), costliest first.

    ``route`` (model × serving provider) is the honest unit of cost. ``execution`` groups by the thing that spent
    (``mission:<id>``, ``board_task:<id>``, ``chat:<id>``) so a Mission's cost can be joined back. ``agent`` gives
    each agent's name as its label and the route it used most.
    """
    group_cols = USAGE_GROUP_COLUMNS.get(group_by, USAGE_GROUP_COLUMNS[DEFAULT_GROUPING])
    rows = usage_rows(db, workspace_id, since, group_cols)
    agents: Dict[str, Dict[str, Any]] = {}
    if group_by == "agent":
        agents = agent_facts(db, workspace_id, since, [r[0] for r in rows if r[0] is not None])
    out: List[UsageGroup] = []
    for r in rows:
        key, facts = usage_key_and_facts(tuple(r)[: len(group_cols)], group_by, agents)
        out.append(usage_group(r, key, facts))
    return out


def _summary_totals(base):
    """The period's totals: calls, tokens, cost, latency, cache tokens and errors."""
    return base.with_entities(
        func.count(LLMUsage.id).label("cnt"),
        func.sum(LLMUsage.total_tokens).label("tokens"),
        func.sum(LLMUsage.total_cost).label("cost"),
        func.avg(LLMUsage.latency_ms).label("latency"),
        func.sum(LLMUsage.cache_read_tokens).label("cache_read"),
        func.sum(LLMUsage.cache_write_tokens).label("cache_write"),
        func.sum(case((LLMUsage.status == "error", 1), else_=0)).label("errors"),
    ).first()


def _top_routes(base) -> List[Dict[str, Any]]:
    """Top ROUTES by cost, then by tokens (a free route that carried the work
    still shows up — cost alone would hide every NVIDIA and subscription call)."""
    top = (
        base.with_entities(
            LLMUsage.model_id,
            LLMUsage.provider,
            func.sum(LLMUsage.total_cost).label("cost"),
            func.sum(LLMUsage.total_tokens).label("tokens"),
            func.count(LLMUsage.id).label("cnt"),
        )
        .group_by(LLMUsage.model_id, LLMUsage.provider)
        .order_by(desc("cost"), desc("tokens"))
        .limit(TOP_ROUTES_LIMIT)
        .all()
    )
    return [
        {
            **route_facts(m.model_id, m.provider),
            "total_cost": float(m.cost or 0),
            "total_tokens": int(m.tokens or 0),
            "request_count": m.cnt,
        }
        for m in top
    ]


def _usage_by_provider(base) -> List[ProviderUsage]:
    """The period's calls, tokens, cost and errors per serving provider, costliest first."""
    rows = (
        base.with_entities(
            LLMUsage.provider,
            func.count(LLMUsage.id).label("cnt"),
            func.sum(LLMUsage.total_tokens).label("tokens"),
            func.sum(LLMUsage.total_cost).label("cost"),
            func.sum(case((LLMUsage.status == "error", 1), else_=0)).label("errors"),
        )
        .group_by(LLMUsage.provider)
        .order_by(desc("cost"), desc("tokens"))
        .all()
    )
    by_provider = []
    for r in rows:
        facts = describe_usage_provider(r.provider)
        by_provider.append(ProviderUsage(
            provider=facts["slug"], label=facts["label"], billing=facts["billing"], kind=facts["kind"],
            request_count=r.cnt or 0, total_tokens=int(r.tokens or 0), total_cost=float(r.cost or 0),
            error_count=int(r.errors or 0),
        ))
    return by_provider


def _cost_trend(base) -> List[Dict[str, Any]]:
    """The period's cost per day, oldest first."""
    trend = (
        base.with_entities(
            func.date(LLMUsage.created_at).label("day"),
            func.sum(LLMUsage.total_cost).label("cost"),
        )
        .group_by(func.date(LLMUsage.created_at))
        .order_by("day")
        .all()
    )
    return [{"date": str(t.day), "cost": float(t.cost or 0)} for t in trend]


def usage_summary(db: Session, workspace_id: Any, since: datetime) -> UsageSummary:
    """The dashboard's summary since ``since``: totals, cache share, top routes, per-provider split, cost trend."""
    base = per_call_rows(db, workspace_id, since)
    agg = _summary_totals(base)
    total_requests = agg.cnt or 0
    error_count = int(agg.errors or 0)
    error_rate = error_count / total_requests if total_requests > 0 else 0.0
    return UsageSummary(
        total_requests=total_requests,
        total_tokens=int(agg.tokens or 0),
        total_cost=float(agg.cost or 0),
        avg_latency_ms=float(agg.latency) if agg.latency else None,
        error_rate=round(error_rate, 4),
        cache_read_tokens=int(agg.cache_read or 0),
        cache_write_tokens=int(agg.cache_write or 0),
        by_provider=_usage_by_provider(base),
        top_models=_top_routes(base),
        cost_trend=_cost_trend(base),
    )


def _cost_by_day_and_route(db: Session, workspace_id: Any, since: datetime) -> List[Any]:
    """The period's cost, tokens and calls per day and route, oldest day first."""
    return (
        per_call_rows(db, workspace_id, since)
        .with_entities(
            func.date(LLMUsage.created_at).label("day"),
            LLMUsage.model_id,
            LLMUsage.provider,
            func.sum(LLMUsage.total_cost).label("cost"),
            func.sum(LLMUsage.total_tokens).label("tokens"),
            func.count(LLMUsage.id).label("requests"),
        )
        .group_by(func.date(LLMUsage.created_at), LLMUsage.model_id, LLMUsage.provider)
        .order_by("day")
        .all()
    )


def daily_cost_by_route(db: Session, workspace_id: Any, since: datetime) -> Dict[str, Any]:
    """Daily cost per ROUTE (model × serving provider) since ``since``, for the multi-line chart.

    ``models`` holds the series keys (``<model>@<provider>``), ``routes`` the
    facts behind each key (label, provider, billing) — a free route and a paid
    route for the same vendor model are two lines.
    """
    date_map: Dict[str, Dict[str, float]] = {}
    routes: Dict[str, Dict[str, Any]] = {}
    for r in _cost_by_day_and_route(db, workspace_id, since):
        facts = route_facts(r.model_id, r.provider)
        key = facts["key"]
        totals = routes.get(key) or {**facts, "total_cost": 0.0, "total_tokens": 0, "request_count": 0}
        routes[key] = {**totals, "total_cost": totals["total_cost"] + float(r.cost or 0),
                       "total_tokens": totals["total_tokens"] + int(r.tokens or 0),
                       "request_count": totals["request_count"] + int(r.requests or 0)}
        date_map.setdefault(str(r.day), {})[key] = round(float(r.cost or 0), 6)

    ordered = sorted(routes.values(), key=lambda f: (-f["total_cost"], -f["total_tokens"], f["key"]))
    keys = [f["key"] for f in ordered]
    series = [{"date": day, **{k: date_map[day].get(k, 0) for k in keys}} for day in sorted(date_map)]
    return {
        "models": keys,
        "routes": [{**f, "total_cost": round(f["total_cost"], 6)} for f in ordered],
        "series": series,
    }


__all__ = ["ACTIVITY_SYNC_REQUEST_TYPE", "DEFAULT_PERIOD", "PERIOD_MAP", "ROUTE_KEY_SEPARATOR", "TOP_ROUTES_LIMIT",
           "USAGE_GROUP_COLUMNS", "UsageGrouping", "UsagePeriod", "agent_facts", "daily_cost_by_route", "is_a_call",
           "per_call_rows", "period_start", "route_facts", "route_key", "usage_group", "usage_groups",
           "usage_key_and_facts", "usage_rows", "usage_summary"]
