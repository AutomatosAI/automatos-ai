"""What ``platform_get_agent`` adds when the call asks for it (PRD-299 wave 4): ``include``.

``include`` is a list of ``'persona'`` and ``'plugins'`` (none by default):

- ``'persona'`` adds ``persona``: the agent's persona as ``GET /api/agents/{id}/persona`` answers it
  (``services.agent_persona.agent_persona_view``), its prompt read only from a global persona or one of this
  workspace's;
- ``'plugins'`` adds ``assigned_plugins``: the Marketplace plugins it holds, first-used first, as
  ``GET /api/agents/{id}/plugins`` answers them (``services.agent_plugin_list.agent_plugins``).

Read once, off the event loop, after the agent was found in this workspace. Nothing is added on a visitor's
view of the agent (``visitor_view``: a widget turn, or a key without ``agents:read``). If what was asked cannot
be read, the answer stands without it, says so (``include_unread``) and that is logged.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional, Sequence

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Dict[str, Any]]]
INCLUDE = "include"
PERSONA, PLUGINS = "persona", "plugins"
CHOICES = (PERSONA, PLUGINS)
BAD_INCLUDE = "include is a list of 'persona' and 'plugins' (or leave it out). Nothing was read."
INCLUDE_UNREAD = "include_unread"
INCLUDE_UNREAD_NOTE = ("I could not read the agent's persona or plugins just now, so this answer does not say "
                       "them. Tell the person that; do not say it has none.")


def include_problem(wanted: Any) -> Optional[str]:
    """Why ``include`` is refused; None when it is left out or a list of the two choices."""
    if wanted is None:
        return None
    if not isinstance(wanted, list) or any(one not in CHOICES for one in wanted):
        return BAD_INCLUDE
    return None


def read_included(db: Any, workspace_id: Any, agent_id: int, wanted: Sequence[str]) -> Dict[str, Any]:
    """The fields ``wanted`` adds to agent ``agent_id`` of this workspace; empty when it is not here."""
    from core.models import Agent
    from services.agent_persona import agent_persona_view
    from services.agent_plugin_list import agent_plugins

    agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == workspace_id).first()
    if agent is None:
        return {}
    added: Dict[str, Any] = {}
    if PERSONA in wanted:
        added = {**added, "persona": agent_persona_view(db, agent, workspace_id)}
    if PLUGINS in wanted:
        added = {**added, "assigned_plugins": agent_plugins(db, agent.id)}
    return added


def _visitor() -> bool:
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import visitor_view

    return visitor_view(AGENTS_READ)


async def _with_included(db: Any, workspace_id: Any, result: Dict[str, Any], wanted: Sequence[str]) -> Dict[str, Any]:
    agent = result.get("agent")
    if not isinstance(agent, dict) or "id" not in agent or _visitor():
        return result
    try:
        added = await run_in_threadpool(read_included, db, workspace_id, agent["id"], tuple(wanted))
    except Exception:  # noqa: BLE001 — logged; the agent's answer stands and says what it lacks
        logger.exception("[agents] could not read the included fields of agent %s", agent.get("id"))
        return {**result, INCLUDE_UNREAD: True, "include_unread_note": INCLUDE_UNREAD_NOTE}
    return {**result, "agent": {**agent, **added}}


def with_include(handler: Handler) -> Handler:
    """Wrap platform_get_agent: the agent's persona and plugins, when ``include`` asks for them."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        wanted = params.get(INCLUDE) if isinstance(params, dict) else None
        problem = include_problem(wanted)
        if problem:
            return {"success": False, "error": problem}
        result = await handler(db, workspace_id, params)
        if not wanted or not isinstance(result, dict) or result.get("success") is not True:
            return result
        return await _with_included(db, workspace_id, result, wanted)
    return wrapped


__all__ = ["BAD_INCLUDE", "CHOICES", "INCLUDE", "INCLUDE_UNREAD", "INCLUDE_UNREAD_NOTE", "include_problem",
           "read_included", "with_include"]
