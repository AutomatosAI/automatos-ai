"""One agent's stored usage and performance, as ``GET /api/agents/{id}/model-usage`` and
``GET /api/agents/{id}/performance`` give them, and as ``platform_get_agent_usage`` gives both.

Both read the agent row's stored totals (``model_usage_stats``) and figures (``performance_metrics``):

- ``model_usage_of``: the agent's current model and its usage totals (zeros when none were stored);
- ``performance_of``: its success rate, average response time and task counts, its token and cost totals, and
  the in-process runtime status the caller read (``AgentFactory.get_agent_status``). An agent with no stored
  figures scores ``no_metrics_score``: the route keeps its 85, and the action answers no score (None).

Pure: new dicts from the row and the status it is given.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

ROUTE_NO_METRICS_SCORE = 85
EMPTY_USAGE = {"total_tokens": 0, "total_cost": 0.0, "total_requests": 0, "avg_tokens_per_request": 0,
               "last_used_at": None}
ACTIVE = "active"
PERCENT = 100
MS_PER_SECOND = 1000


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


def _figures(perf: Mapping[str, Any], no_metrics_score: Optional[int]) -> Dict[str, Any]:
    """The stored figures, rounded for display; zeros (and ``no_metrics_score``) when none were stored."""
    if not perf:
        return {"overall_score": no_metrics_score, "success_rate": 0, "average_response_time": 0,
                "total_tasks": 0, "completed_tasks": 0, "failed_tasks": 0}
    rate, total = perf.get("success_rate", 0), perf.get("total_tasks_executed", 0)
    return {
        "overall_score": min(PERCENT, int(rate * PERCENT)),
        "success_rate": round(rate * PERCENT, 2),
        "average_response_time": round(perf.get("avg_execution_time_ms", 0) / MS_PER_SECOND, 2),
        "total_tasks": total,
        "completed_tasks": int(total * perf.get("success_rate", 1)),
        "failed_tasks": int(total * (1 - perf.get("success_rate", 1))),
    }


def performance_of(agent_id: int, agent: Any, runtime_status: Any, period: str = "all",
                   no_metrics_score: Optional[int] = ROUTE_NO_METRICS_SCORE) -> Dict[str, Any]:
    """The performance route's answer for ``agent``, with ``runtime_status`` the runtime's status as read."""
    perf = getattr(agent, "performance_metrics", None) or {}
    stats = getattr(agent, "model_usage_stats", None) or {}
    runtime = runtime_status if isinstance(runtime_status, dict) else {}
    active = runtime.get("status") == ACTIVE
    return {
        "agent_id": agent_id,
        "agent_name": agent.name,
        "period": period,
        "status": runtime.get("status", agent.status) if isinstance(runtime_status, dict) else agent.status,
        **_figures(perf, no_metrics_score),
        "average_tokens_per_task": perf.get("avg_tokens_per_task", 0),
        "total_tokens_used": stats.get("total_tokens", 0),
        "total_cost": stats.get("total_cost", 0.0),
        "total_requests": stats.get("total_requests", 0),
        "runtime": runtime.get("runtime") if active else None,
        "llm_info": runtime.get("llm") if active else None,
        "raw_performance_metrics": perf,
        "raw_model_stats": stats,
    }


__all__ = ["EMPTY_USAGE", "ROUTE_NO_METRICS_SCORE", "model_usage_of", "performance_of"]
