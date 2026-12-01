"""A workspace's apps: which are connected, which its agents use, and which need connecting (PRD-286 §4.2).

``added`` ("in the workspace, not connected") is retired, so whether an app needs a person's
Connect is worked out, never stored:

    An app needs connecting when at least one agent of the workspace has it assigned and
    switched on (``agent_app_assignments.is_active``, an external app) and the workspace has
    no ``active`` connection for it.

``needs_connecting`` is that one rule. ``GET /api/tools/connected`` answers it beside the
connected apps, and Auto's ``platform_list_connected_apps`` names the agents from it. Every
read here is scoped to one workspace: its own Composio entity's rows and its own agents. Only
agents in use count: a legacy ``ephemeral`` clone is skipped as the agent list skips it
(``api/agents.py``), and so is an agent switched off (a status in
``core.agent_statuses.INACTIVE_AGENT_STATUSES``, the ones the agent factory refuses to run). A
deleted agent's assignments go with it (``ON DELETE CASCADE``).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from core.agent_statuses import INACTIVE_AGENT_STATUSES

from core.composio.pending_connections import CONNECTED
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import AgentAppAssignment, ComposioAppCache
from core.models.core import Agent

EXTERNAL_APP = "EXTERNAL"  # the assignments the executor counts as an agent's apps (core/composio/agent_apps.py)
EPHEMERAL_AGENT_TYPE = "ephemeral"  # legacy clone rows the agent list leaves out

AgentsByApp = Dict[str, List[Dict[str, Any]]]


def _app_key(name: Optional[str]) -> str:
    """An app name as connections store it: upper-case (assignments are not always)."""
    return (name or "").upper().strip()


def active_app_names(db: Session, workspace_id: Any) -> Set[str]:
    """The apps the workspace has an ``active`` connection for, upper-cased."""
    if workspace_id is None:
        return set()
    rows = (
        db.query(ComposioConnection.app_name)
        .join(ComposioEntity, ComposioConnection.entity_id == ComposioEntity.id)
        .filter(ComposioEntity.workspace_id == workspace_id, ComposioConnection.status == CONNECTED)
        .all()
    )
    return {_app_key(row.app_name) for row in rows if _app_key(row.app_name)}


def agent_assigned_apps(db: Session, agent_id: Optional[int]) -> Set[str]:
    """The apps this agent has assigned and switched on, upper-cased; none without an agent."""
    if agent_id is None:
        return set()
    rows = (
        db.query(AgentAppAssignment.app_name)
        .filter(AgentAppAssignment.agent_id == agent_id, AgentAppAssignment.is_active.is_(True))
        .all()
    )
    return {_app_key(row.app_name) for row in rows if _app_key(row.app_name)}


def _grouped(rows: Iterable[Any]) -> AgentsByApp:
    """``{APP: [{id, name}]}`` from assignment rows, each agent once per app, by name then id."""
    seen: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for row in rows:
        app = _app_key(row.app_name)
        if app:
            seen.setdefault(app, {}).setdefault(row.agent_id, {"id": row.agent_id, "name": row.agent_name})
    return {
        app: sorted(agents.values(), key=lambda agent: ((agent["name"] or "").lower(), agent["id"]))
        for app, agents in seen.items()
    }


def _agent_in_use():
    """An agent that can run work: not a legacy ephemeral clone, not switched off."""
    return (Agent.agent_type != EPHEMERAL_AGENT_TYPE) & or_(
        Agent.status.is_(None), func.lower(func.trim(Agent.status)).notin_(sorted(INACTIVE_AGENT_STATUSES)),
    )


def agents_by_app(db: Session, workspace_id: Any) -> AgentsByApp:
    """Each app this workspace's agents in use have assigned and switched on, with those agents
    as ``{id, name}``: only the workspace's own agents, only external apps."""
    rows = (
        db.query(AgentAppAssignment.app_name, Agent.id.label("agent_id"), Agent.name.label("agent_name"))
        .join(Agent, AgentAppAssignment.agent_id == Agent.id)
        .filter(
            Agent.workspace_id == workspace_id,
            AgentAppAssignment.is_active.is_(True),
            AgentAppAssignment.app_type == EXTERNAL_APP,
            _agent_in_use(),
        )
        .all()
    )
    return _grouped(rows)


def cached_triggers(cached: Optional[ComposioAppCache]) -> List[Any]:
    """An app's triggers as the catalogue cache holds them (``metadata.triggers``); none without
    an entry, or when the entry's triggers are not a list."""
    triggers = ((cached.app_metadata or {}) if cached else {}).get("triggers") or []
    return triggers if isinstance(triggers, list) else []


def _needs_entry(app: str, cached: Optional[ComposioAppCache], agents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One app that needs connecting, described from the catalogue cache as a connected app is
    (its upper-case name, no description and no triggers when the cache has no entry for it),
    with the agents that need it."""
    return {
        "app_name": app,
        "display_name": (cached.display_name if cached else None) or app,
        "description": cached.description if cached else None,
        "logo_url": cached.logo_url if cached else None,
        "categories": (cached.categories if cached else None) or [],
        "action_count": (cached.action_count if cached else None) or 0,
        "trigger_count": (cached.trigger_count if cached else None) or 0,
        "auth_schemes": (cached.auth_schemes if cached else None) or [],
        "triggers": cached_triggers(cached),
        "agents": list(agents),
    }


def needs_connecting(
    db: Session, workspace_id: Any, *,
    connected: Optional[Set[str]] = None, agents: Optional[AgentsByApp] = None,
) -> List[Dict[str, Any]]:
    """The apps the workspace's agents need that it has not connected, by app name. A caller
    that has read the connected apps or the agents already passes them in; anything not
    passed is read here, for this workspace only."""
    live = {_app_key(app) for app in (active_app_names(db, workspace_id) if connected is None else connected)}
    wanted_by = agents_by_app(db, workspace_id) if agents is None else agents
    wanted = sorted(app for app in wanted_by if app not in live)
    if not wanted:
        return []
    cache = {
        _app_key(row.app_name): row
        for row in db.query(ComposioAppCache).filter(ComposioAppCache.app_name.in_(wanted)).all()
    }
    return [_needs_entry(app, cache.get(app), wanted_by[app]) for app in wanted]


__all__ = [
    "AgentsByApp", "EXTERNAL_APP", "active_app_names", "agent_assigned_apps", "agents_by_app", "cached_triggers",
    "needs_connecting",
]
