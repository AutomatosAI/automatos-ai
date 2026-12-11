"""PRD-299 wave 4 (analytics): what a server key holding ``analytics:read`` reads of ``platform_get_agent_usage``.

The action gives one agent's stored usage and performance, as ``GET /api/agents/{id}/model-usage`` and
``GET /api/agents/{id}/performance`` give them (``services.agent_usage_view``). On a server key's turn the
answer is read through lists of the fields allowed:

- the agent by its id, and the row's created and updated times;
- its usage totals by their documented names only (``USAGE_FIELDS``: R5, the stored totals are a JSON blob);
- its figures: score, success rate, average response time, task counts and average tokens per task;
- its name, its status and its current model (provider, model id, temperature) only for a key that also holds
  ``agents:read``: they are the agents category's record (R2);
- never the stored blobs whole (``raw_performance_metrics``, ``raw_model_stats``), nor the in-process runtime
  and model client (``runtime``, ``llm_info``), which the handler does not read on a key's turn at all.

Pure: a new answer, built from the one the handler gives. Every other turn reads the answer as it is.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

FIELDS = ("agent_id", "overall_score", "success_rate", "average_response_time", "total_tasks", "completed_tasks",
          "failed_tasks", "average_tokens_per_task", "created_at", "updated_at")
AGENT_FIELDS = ("agent_name", "status", "current_model")
USAGE = "usage_stats"
USAGE_FIELDS = ("total_tokens", "total_cost", "total_requests", "avg_tokens_per_request", "last_used_at")


def _usage_seen(usage: Any) -> Dict[str, Any]:
    stored = usage if isinstance(usage, Mapping) else {}
    return {field: stored.get(field) for field in USAGE_FIELDS}


def usage_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """The handler's answer as a server key reads it (see the module); a refusal as it is. A new dict."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import key_reads

    if not answer.get("success"):
        return dict(answer)
    fields = (*FIELDS, *(AGENT_FIELDS if key_reads(AGENTS_READ) else ()))
    return {"success": True, **{field: answer.get(field) for field in fields},
            USAGE: _usage_seen(answer.get(USAGE))}


def reads_as_a_key(handler: Handler) -> Handler:
    """Wrap the handler: on a server key's turn its answer as ``usage_as_a_key_reads`` gives it; every other
    turn's answer as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn

        answer = await handler(db, workspace_id, params)
        return usage_as_a_key_reads(answer) if server_key_turn() else answer
    return wrapped


__all__ = ["AGENT_FIELDS", "FIELDS", "USAGE_FIELDS", "reads_as_a_key", "usage_as_a_key_reads"]
