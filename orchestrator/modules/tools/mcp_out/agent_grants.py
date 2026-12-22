"""The agent side of an MCP-Out server's dual grant, kept by the server's own form (PRD-295).

A server's tools reach an agent only when both sides name each other: the server's ``agents`` and the
agent's ``configuration.mcp_servers`` (``registry.granted_mcp_servers``; the runner reads both again on
every call). The MCP server form's agent list sets both sides:

- installing or updating a server adds its name to each agent it lists, and takes it off each agent the
  server listed before and no longer does;
- removing a server takes its name off every agent of the workspace that lists it.

Every agent touched is one of the caller's workspace: an id that names no agent of it is refused, before
anything is written. Nothing here commits: the changes ride the server write's own transaction. An
agent's configuration is replaced with a new dict, never changed in place, so the session sees the change
and the rest of the configuration is kept as it was.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping
from uuid import UUID

from modules.tools.mcp_out.registry import AGENT_CONFIG_KEY, McpConfigError


def _uuid(val: Any) -> UUID:
    return val if isinstance(val, UUID) else UUID(str(val))


def _workspace_agents(db: Any, workspace_id: Any, agent_ids: Iterable[int]) -> List[Any]:
    """The workspace's agents with these ids, locked for this transaction so a concurrent edit of the
    same agent cannot write its whole configuration over this one; no query when there are none."""
    from core.models import Agent

    ids = sorted(set(agent_ids))
    if not ids:
        return []
    query = db.query(Agent).filter(Agent.workspace_id == _uuid(workspace_id), Agent.id.in_(ids))
    return query.with_for_update().all()


def checked_workspace_agents(
    db: Any, workspace_id: Any, agent_ids: Iterable[int], *, already: Iterable[int] = (),
) -> Dict[int, Any]:
    """The workspace's agents ``agent_ids`` name, by id; ``McpConfigError`` when a newly listed id names no
    agent of this workspace (another workspace's agent reads the same as a missing one). An id the server
    ``already`` listed whose agent is gone (deleted since) is dropped without a refusal, so the form can
    still be saved."""
    wanted = sorted(set(agent_ids))
    found = {int(agent.id): agent for agent in _workspace_agents(db, workspace_id, wanted)}
    stored = set(already)
    missing = [str(agent_id) for agent_id in wanted if agent_id not in found and agent_id not in stored]
    if missing:
        raise McpConfigError("These agent ids name no agent of this workspace: " + ", ".join(missing) + ".")
    return found


def _names_this_server(entry: Any, server_name: str) -> bool:
    """``entry`` of an agent's list names ``server_name``, as ``granted_mcp_servers`` reads it."""
    return isinstance(entry, str) and entry.strip().lower() == server_name


def _set_server(agent: Any, server_name: str, *, granted: bool) -> None:
    """Give ``agent``'s configuration a new ``mcp_servers`` list that names ``server_name`` once when
    ``granted`` and not at all otherwise; every other entry and key is kept. Unchanged lists are left."""
    configuration = agent.configuration if isinstance(agent.configuration, Mapping) else {}
    raw = configuration.get(AGENT_CONFIG_KEY)
    listed = list(raw) if isinstance(raw, (list, tuple)) else []
    others = [entry for entry in listed if not _names_this_server(entry, server_name)]
    wanted = [*others, server_name] if granted else others
    if wanted == listed and isinstance(raw, list):
        return
    agent.configuration = {**configuration, AGENT_CONFIG_KEY: wanted}


def grant_server_to_agents(
    db: Any,
    workspace_id: Any,
    server_name: str,
    agents: Mapping[int, Any],
    previous_ids: Iterable[int],
) -> None:
    """Name ``server_name`` on each of ``agents`` (``checked_workspace_agents``' answer) and take it off
    each agent of the workspace in ``previous_ids`` that ``agents`` no longer holds."""
    for agent in agents.values():
        _set_server(agent, server_name, granted=True)
    dropped = set(previous_ids) - set(agents)
    for agent in _workspace_agents(db, workspace_id, dropped):
        _set_server(agent, server_name, granted=False)


def revoke_server_from_agents(db: Any, workspace_id: Any, server_name: str) -> None:
    """Take ``server_name`` off every agent of the workspace that lists it."""
    from core.models import Agent

    for agent in db.query(Agent).filter(Agent.workspace_id == _uuid(workspace_id)).with_for_update().all():
        configuration = agent.configuration if isinstance(agent.configuration, Mapping) else {}
        raw = configuration.get(AGENT_CONFIG_KEY)
        if isinstance(raw, (list, tuple)) and any(_names_this_server(entry, server_name) for entry in raw):
            _set_server(agent, server_name, granted=False)


__all__ = ["checked_workspace_agents", "grant_server_to_agents", "revoke_server_from_agents"]
