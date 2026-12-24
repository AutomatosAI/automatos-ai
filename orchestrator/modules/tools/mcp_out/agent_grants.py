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

from typing import Any, Dict, Iterable, List, Mapping, Optional, Type
from uuid import UUID

from modules.tools.mcp_out.registry import AGENT_CONFIG_KEY, McpConfigError


def _uuid(val: Any) -> UUID:
    return val if isinstance(val, UUID) else UUID(str(val))


def _workspace_agents(db: Any, workspace_id: Any, agent_ids: Iterable[int]) -> List[Any]:
    """The workspace's agents with these ids, locked in ascending id order for this transaction so
    concurrent edits cannot overwrite each other or deadlock; no query when there are none."""
    from core.models import Agent

    ids = sorted(set(agent_ids))
    if not ids:
        return []
    query = db.query(Agent).filter(Agent.workspace_id == _uuid(workspace_id), Agent.id.in_(ids))
    if hasattr(query, "order_by"):
        query = query.order_by(Agent.id.asc())
    return query.with_for_update().all()


def checked_agents_for_grant(
    db: Any,
    workspace_id: Any,
    agent_ids: Iterable[int],
    *,
    already: Iterable[int] = (),
    error_cls: Type[Exception] = McpConfigError,
    missing_message: str = "These agent ids name no agent of this workspace: {ids}.",
) -> Dict[int, Any]:
    """Shared dual-grant lookup (PRD-295 MCP-Out · PRD-318 US-102): lock the union of requested
    and previously granted workspace agents in ascending id order, then return the requested ones.
    Raises ``error_cls`` when any newly listed id names no agent of this workspace; previously
    stored ids whose agent was since deleted are dropped cleanly."""
    wanted = sorted(set(agent_ids))
    stored = set(already)
    locked = {int(agent.id): agent for agent in _workspace_agents(db, workspace_id, set(wanted) | stored)}
    found = {agent_id: locked[agent_id] for agent_id in wanted if agent_id in locked}
    missing = [agent_id for agent_id in wanted if agent_id not in found and agent_id not in stored]
    if missing:
        raise error_cls(missing_message.format(ids=", ".join(str(i) for i in missing), missing=missing))
    return found


def checked_workspace_agents(
    db: Any, workspace_id: Any, agent_ids: Iterable[int], *, already: Iterable[int] = (),
) -> Dict[int, Any]:
    """The workspace's agents ``agent_ids`` name, by id; ``McpConfigError`` when a newly listed id names no
    agent of this workspace (another workspace's agent reads the same as a missing one). An id the server
    ``already`` listed whose agent is gone (deleted since) is dropped without a refusal, so the form can
    still be saved."""
    return checked_agents_for_grant(db, workspace_id, agent_ids, already=already, error_cls=McpConfigError)


def _names_entry(entry: Any, entry_name: str, *, case_insensitive: bool = True) -> bool:
    if not isinstance(entry, str):
        return False
    left = entry.strip().lower() if case_insensitive else entry.strip()
    right = entry_name.strip().lower() if case_insensitive else entry_name.strip()
    return left == right


def _set_config_list_entry(
    agent: Any,
    config_key: str,
    entry_name: str,
    *,
    granted: bool,
    case_insensitive: bool = True,
) -> None:
    """Replace ``agent.configuration[config_key]`` with a new list holding ``entry_name`` once when
    ``granted`` and not at all otherwise; every other entry and key is kept. Unchanged lists are left."""
    configuration = agent.configuration if isinstance(agent.configuration, Mapping) else {}
    raw = configuration.get(config_key)
    listed = list(raw) if isinstance(raw, (list, tuple)) else []
    others = [entry for entry in listed if not _names_entry(entry, entry_name, case_insensitive=case_insensitive)]
    wanted = [*others, entry_name] if granted else others
    if wanted == listed and isinstance(raw, list):
        return
    agent.configuration = {**configuration, config_key: wanted}


def sync_agent_config_grants(
    db: Any,
    workspace_id: Any,
    *,
    config_key: str,
    entry_name: str,
    agents: Mapping[int, Any],
    previous_ids: Iterable[int],
    max_per_agent: Optional[int] = None,
    error_cls: Type[Exception] = McpConfigError,
    item_noun: str = "items",
    case_insensitive: bool = True,
) -> None:
    """Shared dual-grant write (PRD-295 · PRD-318 US-102): validate ``max_per_agent`` across all
    target agents first (writing nothing on refusal), then add ``entry_name`` to ``agents`` and
    remove it from any agent in ``previous_ids`` no longer listed. Rides the caller's transaction."""
    if max_per_agent is not None:
        for agent in agents.values():
            cfg = agent.configuration if isinstance(agent.configuration, Mapping) else {}
            raw = cfg.get(config_key)
            listed = [e for e in raw if isinstance(e, str)] if isinstance(raw, (list, tuple)) else []
            already_has = any(_names_entry(e, entry_name, case_insensitive=case_insensitive) for e in listed)
            unique_count = len(dict.fromkeys(e.strip().lower() if case_insensitive else e.strip() for e in listed))
            if not already_has and unique_count >= max_per_agent:
                agent_label = str(getattr(agent, "name", "") or f"Agent #{agent.id}")
                raise error_cls(
                    f"Agent '{agent_label}' already has {max_per_agent} {item_noun} (the maximum); "
                    f"remove one before adding '{entry_name}'."
                )

    for agent in agents.values():
        _set_config_list_entry(agent, config_key, entry_name, granted=True, case_insensitive=case_insensitive)
    dropped = set(previous_ids) - set(agents)
    for agent in _workspace_agents(db, workspace_id, dropped):
        _set_config_list_entry(agent, config_key, entry_name, granted=False, case_insensitive=case_insensitive)


def revoke_agent_config_grant(
    db: Any,
    workspace_id: Any,
    *,
    config_key: str,
    entry_name: str,
    case_insensitive: bool = True,
) -> None:
    """Take ``entry_name`` off ``configuration[config_key]`` on every agent of the workspace."""
    from core.models import Agent

    query = db.query(Agent).filter(Agent.workspace_id == _uuid(workspace_id))
    if hasattr(query, "order_by"):
        query = query.order_by(Agent.id.asc())
    for agent in query.with_for_update().all():
        configuration = agent.configuration if isinstance(agent.configuration, Mapping) else {}
        raw = configuration.get(config_key)
        if isinstance(raw, (list, tuple)) and any(
            _names_entry(entry, entry_name, case_insensitive=case_insensitive) for entry in raw
        ):
            _set_config_list_entry(agent, config_key, entry_name, granted=False, case_insensitive=case_insensitive)


def grant_server_to_agents(
    db: Any,
    workspace_id: Any,
    server_name: str,
    agents: Mapping[int, Any],
    previous_ids: Iterable[int],
) -> None:
    """Name ``server_name`` on each of ``agents`` (``checked_workspace_agents``' answer) and take it off
    each agent of the workspace in ``previous_ids`` that ``agents`` no longer holds."""
    sync_agent_config_grants(
        db,
        workspace_id,
        config_key=AGENT_CONFIG_KEY,
        entry_name=server_name,
        agents=agents,
        previous_ids=previous_ids,
    )


def revoke_server_from_agents(db: Any, workspace_id: Any, server_name: str) -> None:
    """Take ``server_name`` off every agent of the workspace that lists it."""
    revoke_agent_config_grant(
        db,
        workspace_id,
        config_key=AGENT_CONFIG_KEY,
        entry_name=server_name,
    )


__all__ = [
    "checked_agents_for_grant",
    "checked_workspace_agents",
    "grant_server_to_agents",
    "revoke_agent_config_grant",
    "revoke_server_from_agents",
    "sync_agent_config_grants",
]
