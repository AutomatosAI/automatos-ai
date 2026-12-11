"""PRD-299 wave 4 (missions): what a server key holding ``missions:read`` reads of
``platform_get_agent_mission_history``.

The action gives one agent's Mission figures and its latest Mission steps (``services.agent_mission_history``),
as ``GET /api/agents/{id}/mission-history`` gives them. On a server key's turn the answer is read through lists
of the fields allowed, so a field a later change adds is not given:

- the agent by its id; its name only for a key that also holds ``agents:read`` (R2);
- the steps completed, the failure rate, and each latest step's Mission id, the first 100 characters of the
  Mission's goal, the Mission's state, the step's title and state and when it completed;
- the tokens (the average of a completed step, and each step's) only for a key that also holds
  ``analytics:read``, the scope the cost and usage actions are under;
- who started a Mission is not in the answer at all (R3).

Pure: a new answer, built from the one the handler gives. Every other turn reads the answer as it is.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

FIELDS = ("agent_id", "tasks_completed", "failure_rate")
NAME_FIELD = "agent_name"
TOKENS_FIELD = "avg_tokens_per_task"
STEP_FIELDS = ("mission_id", "goal", "mission_state", "task_title", "task_state", "completed_at")
STEP_TOKENS = "tokens_used"
STEPS = "recent_missions"


def _reads(scope: str) -> bool:
    from core.security.surface import key_reads

    return key_reads(scope)


def _step_seen(step: Mapping[str, Any], with_tokens: bool) -> Dict[str, Any]:
    fields = (*STEP_FIELDS, STEP_TOKENS) if with_tokens else STEP_FIELDS
    return {field: step.get(field) for field in fields}


def history_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """The handler's answer as a server key reads it (see the module); a refusal as it is. A new dict."""
    from core.auth.scopes import AGENTS_READ, ANALYTICS_READ

    if not answer.get("success"):
        return dict(answer)
    with_tokens = _reads(ANALYTICS_READ)
    fields = (*FIELDS, *((NAME_FIELD,) if _reads(AGENTS_READ) else ()), *((TOKENS_FIELD,) if with_tokens else ()))
    steps = answer.get(STEPS) if isinstance(answer.get(STEPS), list) else []
    return {"success": True, **{field: answer.get(field) for field in fields},
            STEPS: [_step_seen(step, with_tokens) for step in steps if isinstance(step, Mapping)]}


def reads_as_a_key(handler: Handler) -> Handler:
    """Wrap the handler: on a server key's turn its answer as ``history_as_a_key_reads`` gives it; every other
    turn's answer as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn

        answer = await handler(db, workspace_id, params)
        return history_as_a_key_reads(answer) if server_key_turn() else answer
    return wrapped


__all__ = ["FIELDS", "STEP_FIELDS", "history_as_a_key_reads", "reads_as_a_key"]
