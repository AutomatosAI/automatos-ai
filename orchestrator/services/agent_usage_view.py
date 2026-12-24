"""One agent's stored usage and performance, as ``GET /api/agents/{id}/model-usage`` and
``GET /api/agents/{id}/performance`` give them, and as ``platform_get_agent_usage`` gives both.

Both read the agent row's stored totals (``model_usage_stats``) and figures (``performance_metrics``):

- ``model_usage_of``: the agent's current model and its usage totals (zeros when none were stored);
- ``performance_of``: its success rate, average response time and task counts, its token and cost totals, and
  the in-process runtime status the caller read (``AgentFactory.get_agent_status``). An agent with no stored
  figures has no score (None), on the route and the action alike; the task counts are the stored ones.

Pure: new dicts from the row and the status it is given. Also holds ``record_task_metrics``, the shared
writer helper that keeps rolling ``avg_execution_time_ms`` and ``avg_tokens_per_task`` across task runners.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

EMPTY_USAGE = {"total_tokens": 0, "total_cost": 0.0, "total_requests": 0, "avg_tokens_per_request": 0,
               "last_used_at": None}
ACTIVE = "active"
PERCENT = 100
MS_PER_SECOND = 1000


def _positive_number(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return float(value)
    return None


def _non_negative_int(value: Any) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return int(value)
    return 0


def _non_negative_rate(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    return 0.0


def _rolling_avg(prev_avg: Any, prev_count: int, value: Any) -> Optional[float]:
    sample = _positive_number(value)
    if sample is None:
        return None
    prior = _positive_number(prev_avg)
    if prior is not None and prev_count > 0:
        return round((prior * prev_count + sample) / (prev_count + 1), 2)
    return round(sample, 2)


def _update_execution_time(metrics: Dict[str, Any], prev_total: int, duration_ms: Any) -> None:
    """Update rolling ``avg_execution_time_ms`` and ``execution_time_count`` when measured."""
    had_existing_avg = _positive_number(metrics.get("avg_execution_time_ms")) is not None
    prev_timed = _non_negative_int(metrics.get("execution_time_count")) or prev_total
    avg_ms = _rolling_avg(metrics.get("avg_execution_time_ms"), prev_timed, duration_ms)
    if avg_ms is None:
        return
    metrics["avg_execution_time_ms"] = avg_ms
    metrics["execution_time_count"] = (prev_timed + 1) if had_existing_avg else 1


def _update_avg_tokens(
    metrics: Dict[str, Any],
    prev_total: int,
    total: int,
    tokens_used: Any,
    usage_stats: Optional[Mapping[str, Any]],
) -> None:
    """Update ``avg_tokens_per_task``.

    When ``usage_stats["total_tokens"]`` is positive, uses ``total_tokens / total`` so legacy
    agents and live counters agree; otherwise maintains a rolling float average with
    ``token_sample_count`` to avoid rounding drift across tasks.
    """
    stats = usage_stats if isinstance(usage_stats, Mapping) else {}
    total_tokens = _positive_number(stats.get("total_tokens"))
    if total_tokens is not None and total > 0:
        metrics["avg_tokens_per_task"] = round(total_tokens / total)
        return
    had_existing_avg = _positive_number(metrics.get("avg_tokens_per_task")) is not None
    prev_samples = _non_negative_int(metrics.get("token_sample_count")) or prev_total
    avg_tokens = _rolling_avg(metrics.get("avg_tokens_per_task"), prev_samples, tokens_used)
    if avg_tokens is None:
        return
    metrics["avg_tokens_per_task"] = avg_tokens
    metrics["token_sample_count"] = (prev_samples + 1) if had_existing_avg else 1


def record_task_metrics(
    existing_metrics: Optional[Mapping[str, Any]],
    *,
    success: bool,
    now_iso: str,
    duration_ms: Optional[float] = None,
    tokens_used: Optional[int] = None,
    usage_stats: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return updated ``performance_metrics`` after one task completes or fails."""
    metrics = dict(existing_metrics) if isinstance(existing_metrics, Mapping) else {}
    prev_total = _non_negative_int(metrics.get("total_tasks_executed"))
    total = prev_total + 1
    successes = _non_negative_int(metrics.get("success_count")) + (1 if success else 0)
    failures = _non_negative_int(metrics.get("failure_count")) + (0 if success else 1)

    metrics["total_tasks_executed"] = total
    metrics["tasks_completed"] = total
    metrics["success_count"] = successes
    metrics["failure_count"] = failures
    metrics["success_rate"] = round(successes / total, 4) if total > 0 else 0
    metrics["last_task_at"] = now_iso
    metrics["last_task_success"] = success

    _update_execution_time(metrics, prev_total, duration_ms)
    _update_avg_tokens(metrics, prev_total, total, tokens_used, usage_stats)
    return metrics


def _when(value: Any) -> Optional[str]:
    return value.isoformat() if value else None


def model_usage_of(agent_id: int, agent: Any) -> Dict[str, Any]:
    """The model-usage route's answer for ``agent``."""
    model_config = getattr(agent, "model_config", None) or {}
    return {
        "agent_id": agent_id,
        "agent_name": agent.name,
        "current_model": {"provider": model_config.get("provider"), "model_id": model_config.get("model_id"),
                          "temperature": model_config.get("temperature")},
        "usage_stats": getattr(agent, "model_usage_stats", None) or dict(EMPTY_USAGE),
        "created_at": _when(getattr(agent, "created_at", None)),
        "updated_at": _when(getattr(agent, "updated_at", None)),
    }


def _average_tokens(perf: Mapping[str, Any], stats: Mapping[str, Any], total_tasks: Any) -> int:
    stored = _positive_number(perf.get("avg_tokens_per_task"))
    if stored is not None:
        return round(stored)
    tasks = _positive_number(total_tasks)
    tokens = _positive_number(stats.get("total_tokens"))
    if tasks is not None and tokens is not None:
        return round(tokens / tasks)
    return 0


def _task_counts(perf: Mapping[str, Any], total: int, rate: float) -> Dict[str, int]:
    """How many tasks completed and how many failed, as stored; a row from before the two counts were kept splits
    its total by its success rate."""
    if "success_count" in perf and "failure_count" in perf:
        return {"completed_tasks": _non_negative_int(perf["success_count"]),
                "failed_tasks": _non_negative_int(perf["failure_count"])}
    completed = min(total, round(total * rate))
    return {"completed_tasks": completed, "failed_tasks": total - completed}


def _figures(perf: Mapping[str, Any]) -> Dict[str, Any]:
    """The stored figures, rounded for display; zeros and no score when none were stored."""
    if not isinstance(perf, Mapping) or not perf:
        return {"overall_score": None, "success_rate": 0, "average_response_time": 0,
                "total_tasks": 0, "completed_tasks": 0, "failed_tasks": 0}
    rate = _non_negative_rate(perf.get("success_rate"))
    total = _non_negative_int(perf.get("total_tasks_executed"))
    avg_ms = _positive_number(perf.get("avg_execution_time_ms"))
    return {
        "overall_score": min(PERCENT, int(rate * PERCENT)),
        "success_rate": round(rate * PERCENT, 2),
        "average_response_time": round(avg_ms / MS_PER_SECOND, 2) if avg_ms is not None else 0,
        "total_tasks": total,
        **_task_counts(perf, total, rate),
    }


def performance_of(agent_id: int, agent: Any, runtime_status: Any, period: str = "all") -> Dict[str, Any]:
    """The performance route's answer for ``agent``, with ``runtime_status`` the runtime's status as read."""
    raw_perf = getattr(agent, "performance_metrics", None)
    raw_stats = getattr(agent, "model_usage_stats", None)
    perf = raw_perf if isinstance(raw_perf, Mapping) else {}
    stats = raw_stats if isinstance(raw_stats, Mapping) else {}
    runtime = runtime_status if isinstance(runtime_status, dict) else {}
    active = runtime.get("status") == ACTIVE
    figures = _figures(perf)
    return {
        "agent_id": agent_id,
        "agent_name": agent.name,
        "period": period,
        "status": runtime.get("status", agent.status) if isinstance(runtime_status, dict) else agent.status,
        **figures,
        "average_tokens_per_task": _average_tokens(perf, stats, figures["total_tasks"]),
        "total_tokens_used": stats.get("total_tokens", 0),
        "total_cost": stats.get("total_cost", 0.0),
        "total_requests": stats.get("total_requests", 0),
        "runtime": runtime.get("runtime") if active else None,
        "llm_info": runtime.get("llm") if active else None,
        "raw_performance_metrics": perf,
        "raw_model_stats": stats,
    }


__all__ = ["EMPTY_USAGE", "model_usage_of", "performance_of", "record_task_metrics"]
