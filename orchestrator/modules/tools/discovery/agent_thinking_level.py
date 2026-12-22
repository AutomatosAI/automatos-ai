"""platform_update_agent's ``thinking_level``: an agent's own thinking level, from Auto, MCP or the CLI.

The owner's decision of 18 Dec 2026 (PRD-293 D26 amended) gives every agent a thinking level, stored as its
configuration's ``thinking_level`` (``core.thinking_level``) and sent to the model at activation. The agent
API's update route checks it in its request model; this wrapper gives the tool the same check and the same
write, so a level reaches the row the same way whichever door it came through:

* a level that is not one of ``THINKING_LEVELS`` is refused, in words, and nothing changes;
* the call's other fields go through ``handlers_agents.update_agent`` first (a refusal there writes no level);
* a call that changes only the level never reaches it (it would answer "nothing changed").
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Mapping

from core.thinking_level import OFF, THINKING_LEVEL, THINKING_LEVELS, stored_thinking_level, thinking_level_problem

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

PARAMETER = THINKING_LEVEL
SCHEMA_PROPERTY: Dict[str, Any] = {
    "type": "string",
    "enum": list(THINKING_LEVELS),
    "description": (
        "How long the agent reasons before it answers: 'off' (the default), 'low', 'medium' or 'high'. "
        "A higher level costs more per answer. It reaches the model only when the agent's model takes a "
        "thinking level; on any other model it is kept and sends nothing."
    ),
}
LABEL = "thinking level"
CHANGE = "{label}: {old} → {new}"
# The keys that name the agent an update is for, not a change to it.
NAMES_THE_AGENT = frozenset({"agent_id", "agent_name"})


def _changes_more(rest: Mapping[str, Any]) -> bool:
    """Whether the call changes a field besides the level (a key that does not name the agent and that the
    server did not set)."""
    return any(key not in NAMES_THE_AGENT and not key.startswith("_") for key in rest)


def _the_agent(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Any:
    """The agent update_agent changes (its own lookup, in this workspace), or None."""
    from modules.tools.discovery.handlers_agents import _resolve_agent

    return _resolve_agent(db, workspace_id, params)[0]


def _write_level(db: Any, agent: Any, level: str) -> str:
    """The agent's configuration with ``level``, as a new object so the JSON column sees the change; the
    change log line."""
    old = stored_thinking_level(agent) or OFF
    agent.configuration = {**(agent.configuration or {}), THINKING_LEVEL: level}
    db.flush()
    return CHANGE.format(label=LABEL, old=old, new=level)


async def _update_with_level(db: Any, workspace_id: Any, params: Dict[str, Any], update: Handler) -> Dict[str, Any]:
    """The other fields through ``update`` (when the call has any), then the level."""
    level = params[PARAMETER]
    rest = {key: value for key, value in params.items() if key != PARAMETER}
    agent = _the_agent(db, workspace_id, rest)
    if agent is None:
        return await update(db, workspace_id, rest)  # its own "not found" answer
    result: Dict[str, Any] = {"success": True, "agent_id": agent.id, "changes": []}
    if _changes_more(rest):
        result = await update(db, workspace_id, rest)
        if not (isinstance(result, dict) and result.get("success")):
            return result
    change = _write_level(db, agent, level)
    logger.info("[PlatformExecutor] Agent %s %s", agent.id, change)
    logged = [*result.get("changes", []), change]
    return {**result, "changes": logged, "message": f"Agent '{agent.name}' updated: {', '.join(logged)}"}


def sets_the_thinking_level_on_update(update: Handler) -> Handler:
    """Wrap ``handlers_agents.update_agent``: a ``thinking_level`` is checked before anything changes, then
    written to the agent's configuration and named in the change log."""
    @functools.wraps(update)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if params.get(PARAMETER) is None:
            return await update(db, workspace_id, params)
        problem = thinking_level_problem(params)
        if problem:
            return {"success": False, "error": f"{problem} Nothing was changed."}
        return await _update_with_level(db, workspace_id, params, update)
    return wrapped


__all__ = ["PARAMETER", "SCHEMA_PROPERTY", "sets_the_thinking_level_on_update"]
