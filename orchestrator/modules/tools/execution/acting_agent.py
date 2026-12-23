"""PRD-313 US-103: what a tool call changes is recorded as its agent's doing, for the person whose turn it is.

``UnifiedToolExecutor.execute_tool`` is the one door every agent's tool goes through. A call with no agent
(a server key's, over MCP) holds none, so its changes stay with the request's caller.
"""
from __future__ import annotations

import functools
import inspect
from typing import Any, Awaitable, Callable, Dict, Optional

from core.workspaces.audit_actor import acting_for

Execute = Callable[..., Awaitable[Dict[str, Any]]]
DRIVING_USER = "driving_user_id"


def driving_person(caller_context: Any) -> Optional[int]:
    """The ``users.id`` of the person driving the turn (carried as text), or None when nobody is."""
    given = str((caller_context or {}).get(DRIVING_USER) or "") if isinstance(caller_context, dict) else ""
    return int(given) if given.isdigit() else None


def records_as_its_agent(execute: Execute) -> Execute:
    """Wrap ``execute_tool`` so its agent is held while the tool runs."""
    signature = inspect.signature(execute)

    @functools.wraps(execute)
    async def wrapped(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        given = signature.bind(*args, **kwargs).arguments
        agent_id = given.get("agent_id")
        if not agent_id:
            return await execute(*args, **kwargs)
        with acting_for(agent_id, driving_person(given.get("caller_context")), given.get("trace_id")):
            return await execute(*args, **kwargs)
    return wrapped


__all__ = ["driving_person", "records_as_its_agent"]
