"""The answers of the model-usage reads (``services.llm_usage``), as the routes of ``api/llm_analytics.py`` give
them (their ``response_model``) and the analytics actions give them as dicts."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class UsageGroup(BaseModel):
    """One group of the workspace's calls: its key, its sums and, for a route, model or provider, who served it."""

    key: str
    request_count: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    total_cost: float
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    error_count: int = 0
    avg_latency_ms: Optional[float] = None
    # Route facts (group_by=route / model / provider): who served it, what it costs
    model_id: Optional[str] = None
    provider: Optional[str] = None
    provider_label: Optional[str] = None
    billing: Optional[str] = None
    label: Optional[str] = None


class ProviderUsage(BaseModel):
    """One serving provider's calls, tokens, cost and errors in a period."""

    provider: str
    label: str
    billing: str
    kind: str
    request_count: int
    total_tokens: int
    total_cost: float
    error_count: int = 0


class UsageSummary(BaseModel):
    """The dashboard's summary of a period."""

    total_requests: int
    total_tokens: int
    total_cost: float
    avg_latency_ms: Optional[float]
    error_rate: float
    top_models: List[Dict[str, Any]]
    cost_trend: List[Dict[str, Any]]
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    by_provider: List[ProviderUsage] = Field(default_factory=list)


class Recommendation(BaseModel):
    """One cost-saving suggestion, naming agents by id only."""

    type: str  # cost_optimization, model_switch, quota_warning
    title: str
    description: str
    potential_savings: Optional[float] = None
    affected_agent_ids: List[int] = Field(default_factory=list)


class ModelComparisonItem(BaseModel):
    """One compared model: its catalogue facts and its usage in the period."""

    model_id: str
    display_name: str
    provider: str
    provider_label: Optional[str] = None
    billing: Optional[str] = None
    input_cost_per_1k: Optional[float] = None
    output_cost_per_1k: Optional[float] = None
    context_window: Optional[int] = None
    total_requests: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    avg_latency_ms: Optional[float] = None
    error_rate: float = 0.0
    success_rate: float = 1.0


class ProjectedItem(BaseModel):
    """One route's or provider's projected month."""

    key: str
    projected_monthly_cost: float
    current_period_cost: float
    label: Optional[str] = None
    model_id: Optional[str] = None
    provider: Optional[str] = None
    provider_label: Optional[str] = None
    billing: Optional[str] = None
    current_period_tokens: int = 0


class CostProjectionResponse(BaseModel):
    """The period's spend and the month projected from it."""

    current_period_cost: float
    daily_average: float
    projected_monthly: float
    change_percent: Optional[float] = None
    projected_by_model: List[ProjectedItem] = Field(default_factory=list)
    projected_by_provider: List[ProjectedItem] = Field(default_factory=list)


class WorkSpend(BaseModel):
    """What the work with one outcome spent: finished, failed, stopped, open, or other (calls tied to no task,
    Mission or Playbook run, which are not counted as pieces)."""

    outcome: str
    pieces: Optional[int] = None
    cost_usd: float
    tokens: int
    plan_tokens: int  # the part of ``tokens`` a subscription paid for: it has no dollar figure


class FinishedWorkCost(BaseModel):
    """The cost of one finished piece of one kind of work (``services.llm_usage.work_cost`` says how it is worked
    out). No average when no finished piece used an API."""

    finished: int
    finished_on_plan: int  # finished on a subscription alone: no dollar figure, not in the average
    ended_cost_usd: float  # finished, failed and stopped work together
    cost_per_finished_usd: Optional[float] = None


class PlaybookCost(BaseModel):
    """One Playbook's runs that used a model in the period, and what they cost."""

    recipe_id: int
    name: Optional[str] = None
    runs: int
    success_runs: int
    failed_runs: int
    plan_runs: int  # ran on a subscription alone: no dollar figure, not in the average
    total_cost_usd: float
    cost_per_success_usd: Optional[float] = None
    failed_cost_usd: float
    failed_plan_runs: int  # the failed runs that ran on a subscription alone
    tokens: int


class WorkCost(BaseModel):
    """What the workspace's work cost in a period, and what came of it."""

    total_cost_usd: float
    tasks: FinishedWorkCost
    missions: FinishedWorkCost
    playbook_runs: FinishedWorkCost
    failed_cost_usd: float
    failed_tokens: int
    wasted_spend_pct: Optional[float] = None  # the failed work's share of the total; none when nothing was paid
    outcomes: List[WorkSpend]
    playbooks: List[PlaybookCost]  # the costliest ones
    playbooks_total: int


class RoiSummary(WorkCost):
    """GET /api/kpi/roi-summary's answer: the work's cost over ``period``."""

    period: str


__all__ = ["CostProjectionResponse", "FinishedWorkCost", "ModelComparisonItem", "PlaybookCost", "ProjectedItem",
           "ProviderUsage", "Recommendation", "RoiSummary", "UsageGroup", "UsageSummary", "WorkCost", "WorkSpend"]
