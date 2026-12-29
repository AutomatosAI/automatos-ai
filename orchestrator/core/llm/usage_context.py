"""Usage attribution scope — which LANE is spending, and on whose behalf.

``llm_usage`` rows used to say ``request_type='orchestrator'`` for chat, board
tickets, missions and heartbeats alike, and ``execution_id`` was NULL on 99% of
rows: the manager only knew what it was constructed with, and one manager is
shared by every run of an agent. This module carries the attribution on a
``ContextVar`` instead, so it is task-local (two tickets of the same agent
running at once never overwrite each other) and every ``LLMManager`` used
inside the scope — the agent's own, a helper's, a fallback's — books the same
lane and execution.

Vocabulary (``request_type`` — the LANE that spent):

* ``chat``            a conversation turn (page, studio, widget, voice)
* ``board_task``      a Command Centre ticket run by an API agent
* ``mission``         a mission task (coordinator)
* ``heartbeat`` / ``scheduled_task`` / ``channel`` / ``webhook`` / ``composio``
* ``recipe`` / ``watch`` / ``planner`` / ``verifier`` / ``digest`` / …  (helpers keep
  the names they already used)
* ``session``         a Claude Code session on the user's own subscription
* ``embedding`` / ``rerank``  retrieval infrastructure
* ``media``           a Socials media job (PRD-251 D13): a render's seconds at $0,
  or footage, stills and voice paid on the workspace's own Composio toolkit

``execution_id`` is ``<kind>:<id>`` (``mission:42``, ``board_task:97``,
``chat:<conversation>``) so a lane's spend can be joined back to the thing
that spent it.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Mapping, Optional

LANE_CHAT = "chat"
LANE_BOARD_TASK = "board_task"
LANE_MISSION = "mission"
LANE_PLANNER = "planner"  # planning or re-planning a Mission (``execution_id`` is the Mission's)
LANE_SESSION = "session"
LANE_EMBEDDING = "embedding"
LANE_RERANK = "rerank"
# PRD-248: one typed decision (TypeSafe Jev, direct or via OpenRouter).
LANE_DECISION = "decision"
# PRD-251 D13 (S4.4): renders, footage, stills and voice for Socials.
LANE_MEDIA = "media"
# A Playbook run (``execution_id`` is the run's own id, e.g. ``exec-45d8ac862a79``).
LANE_RECIPE = "recipe"

# Context ``source`` values that name a lane directly (the callers of
# ``execute_with_prompt`` already pass these); anything else is passed through
# as-is so a new lane shows up under its own name rather than "orchestrator".
_SOURCE_ALIASES = {
    "manual": "manual_run",
    "cli": LANE_SESSION,
}

_scope_var: ContextVar[Optional[Mapping[str, Any]]] = ContextVar("llm_usage_scope", default=None)


def current_usage_scope() -> Mapping[str, Any]:
    """The attribution in force for this task (empty when nothing set it)."""
    return _scope_var.get() or {}


@contextmanager
def usage_scope(
    *,
    request_type: Optional[str] = None,
    execution_id: Optional[str] = None,
    agent_id: Optional[int] = None,
    workspace_id: Any = None,
    ask_id: Optional[str] = None,
    charge_class: Optional[str] = None,
    budget_reservation: Optional[str] = None,
    inherit: bool = True,
) -> Iterator[Dict[str, Any]]:
    """Attribute every LLM call made inside the block.

    Fields given as ``None`` inherit the enclosing scope, so a helper deep in a
    mission task (the verifier, a memory distil) keeps the mission's
    ``execution_id`` while naming its own ``request_type``. ``inherit=False``
    starts clean: F321 (night 9b) — a Playbook run Auto started from chat
    inherited the chat's scope, so run exec-45d8ac862a79's 16 model calls were
    booked as ``chat:dd0b6649…`` and its report said "LLM calls: 0".

    ``ask_id`` (PRD-265) names the ask — one user turn, or one run of scheduled
    work — every call in the block belongs to; ``services.credits.asks.ask_scope``
    sets it. ``execution_id`` can span many asks (``chat:<conversation>``).
    ``charge_class`` (``customer`` / ``overhead``) is set by ``LLMManager`` around
    the write of each model call's row, so the credit meter knows what to charge.
    ``budget_reservation`` (PRD-307) is what that call reserved against its workspace's spending limit, for the
    same write to delete.
    """
    merged: Dict[str, Any] = dict(current_usage_scope()) if inherit else {}
    for key, value in (
        ("request_type", request_type),
        ("execution_id", execution_id),
        ("agent_id", agent_id),
        ("workspace_id", workspace_id),
        ("ask_id", ask_id),
        ("charge_class", charge_class),
        ("budget_reservation", budget_reservation),
    ):
        if value is not None:
            merged[key] = value
    from core.services.prompt_registry import collect_prompt_reads  # imported here: that package reads this module

    token = _scope_var.set(merged)
    try:
        with collect_prompt_reads():  # a stored prompt read in the block is booked on its model call (PRD-294 §4.4)
            yield merged
    finally:
        try:
            _scope_var.reset(token)
        except ValueError:
            # An async generator closed from another task cannot reset a token
            # minted in its own context; clearing is the honest fallback.
            _scope_var.set(None)


def lane_for_context(context: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The ``request_type`` an ``execute_with_prompt`` context implies."""
    if not isinstance(context, Mapping):
        return None
    source = context.get("source")
    if isinstance(source, str) and source.strip():
        key = source.strip().lower()
        return _SOURCE_ALIASES.get(key, key)
    if context.get("mission_id") or context.get("run_id"):
        return LANE_MISSION
    if context.get("task_id"):
        return LANE_BOARD_TASK
    return None


def execution_ref_for_context(context: Optional[Mapping[str, Any]]) -> Optional[str]:
    """``<kind>:<id>`` for the thing this context executes on behalf of."""
    if not isinstance(context, Mapping):
        return None
    lane = lane_for_context(context)
    if context.get("workflow_run_id"):
        return f"workflow_run:{context['workflow_run_id']}"
    if context.get("mission_id"):
        return f"mission:{context['mission_id']}"
    if context.get("run_id"):
        return f"mission:{context['run_id']}"
    if context.get("execution_id"):
        return str(context["execution_id"])
    if context.get("task_id"):
        kind = lane if lane in (LANE_BOARD_TASK, "scheduled_task", "heartbeat") else "task"
        return f"{kind}:{context['task_id']}"
    for key in ("heartbeat_id", "schedule_id", "conversation_id", "chat_id"):
        if context.get(key):
            return f"{key.replace('_id', '')}:{context[key]}"
    return None
