"""PRD-299 US-301 (governance): what a server key's turn reads through ``platform_validate_agent``.

A key holding ``governance:read`` reads the workspace's blueprints and checks one of its agents against
one. The check's answer is governance's own: whether the agent passes, what it fails and what it is warned
of. It also names the agent, and an agent's name is the agents category's: on a server key's turn it is
given only where the key also holds ``agents:read``, as the agent ranking gives it
(``modules.tools.discovery.analytics_key_reads``). The key named the agent by its id, and reads the check
by that id.

Any other turn reads the answer exactly as before.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping

Handler = Callable[..., Awaitable[Dict[str, Any]]]

AGENT_NAME = "agent_name"  # the agents category's, in the check's answer


def _names_agents() -> bool:
    """Whether this turn reads an agent's name: any turn but a server key's, and a server key's whose key
    also holds ``agents:read``."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import key_reads, server_key_turn

    return not server_key_turn() or key_reads(AGENTS_READ)


def check_as_a_key_reads_it(answer: Dict[str, Any]) -> Dict[str, Any]:
    """``answer`` (``platform_validate_agent``'s) as this turn reads it: on a server key's turn without
    ``agents:read``, without the agent's name, in a new dict; on any other turn, ``answer`` itself."""
    if _names_agents() or not isinstance(answer, Mapping):
        return answer
    return {key: value for key, value in answer.items() if key != AGENT_NAME}


def agent_named_by_scope(handler: Handler) -> Handler:
    """Wrap ``handler`` (the agent's check) so its answer is read by ``check_as_a_key_reads_it``."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        return check_as_a_key_reads_it(await handler(db, workspace_id, params))
    return wrapped


__all__ = ["agent_named_by_scope", "check_as_a_key_reads_it"]
