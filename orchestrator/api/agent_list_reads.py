"""What the agent answers (``api/agents.py``) read from the database: once, however many agents are listed.

* ``roster_row``: what ``GET /api/agents/`` loads for its agents. The columns its answer never sends and that can
  be large (an agent's embedding and persona text, a skill's instructions, a plugin's long description) stay in the
  database.
* ``read_agent_apps``: the app assignments of all the agents, and the catalogue entries they name, in at most two
  statements; ``tools_and_mode`` works out one agent's ``tools`` and ``app_access_mode`` from them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Any, Dict, List, Mapping, Sequence, Tuple

from sqlalchemy.orm import Session, defer, selectinload

from core.composio.workspace_apps import EXTERNAL_APP
from core.models import Agent, Skill
from core.models.composio_cache import AgentAppAssignment, ComposioAppCache
from core.models.marketplace_plugins import AgentAssignedPlugin, MarketplacePlugin


def roster_row() -> Tuple[Any, ...]:
    """The loader options of the agents list. Built per call: the models' relationships are only complete once
    every model has been imported."""
    return (
        defer(Agent.semantic_embedding),
        defer(Agent.custom_persona_prompt),
        selectinload(Agent.skills).load_only(
            Skill.id, Skill.name, Skill.description, Skill.skill_type, Skill.category, Skill.is_active,
            Skill.created_at, Skill.updated_at,
        ),
        selectinload(Agent.assigned_plugins).joinedload(AgentAssignedPlugin.plugin).load_only(
            MarketplacePlugin.id, MarketplacePlugin.slug, MarketplacePlugin.name, MarketplacePlugin.version,
            MarketplacePlugin.description, MarketplacePlugin.skills_count, MarketplacePlugin.commands_count,
        ),
    )


@dataclass(frozen=True)
class AgentApps:
    """Some agents' app assignments, by agent id, and the catalogue entries of the switched-on ones, by app name."""

    assignments: Mapping[int, Sequence[AgentAppAssignment]]
    catalogue: Mapping[str, Any]


def read_agent_apps(db: Session, agent_ids: Sequence[int]) -> AgentApps:
    """The app assignments of ``agent_ids`` (agents the caller may already see), oldest first, and their
    catalogue entries: one statement each, and none for the catalogue when no app is switched on."""
    if not agent_ids:
        return AgentApps(assignments={}, catalogue={})
    rows = (
        db.query(AgentAppAssignment)
        .filter(AgentAppAssignment.agent_id.in_(agent_ids))
        .order_by(AgentAppAssignment.id)
        .all()
    )
    by_agent: Dict[int, List[AgentAppAssignment]] = {}
    for row in rows:
        by_agent.setdefault(row.agent_id, []).append(row)
    names = sorted({row.app_name.upper() for row in rows if row.is_active and row.app_name})
    return AgentApps(assignments=by_agent, catalogue=_catalogue_entries(db, names))


def _catalogue_entries(db: Session, app_names: Sequence[str]) -> Dict[str, Any]:
    """The catalogue cache's entry for each app, without its metadata (every trigger the app has)."""
    if not app_names:
        return {}
    entries = (
        db.query(ComposioAppCache.id, ComposioAppCache.app_name, ComposioAppCache.description,
                 ComposioAppCache.categories, ComposioAppCache.logo_url)
        .filter(ComposioAppCache.app_name.in_(app_names))
        .all()
    )
    return {entry.app_name: entry for entry in entries}


def tools_and_mode(agent_id: int, apps: AgentApps, connected: AbstractSet[str]) -> Tuple[List[Dict[str, Any]], str]:
    """One agent's switched-on apps as its answer lists them, and its ``app_access_mode``.

    An app is ``connected`` when the CALLER's workspace has it connected (``connected``, upper-case names). Any
    external assignment, switched on or off, means the agent was set up app by app (``'selected'``); with none it
    may use every connected app (``'all'``).
    """
    assignments = apps.assignments.get(agent_id, ())
    chosen = any(row.app_type == EXTERNAL_APP and (row.app_name or "").strip() for row in assignments)
    tools = [_tool(row, apps.catalogue, connected) for row in assignments if row.is_active]
    return tools, "selected" if chosen else "all"


def _tool(assignment: AgentAppAssignment, catalogue: Mapping[str, Any], connected: AbstractSet[str]) -> Dict[str, Any]:
    """One switched-on app, described from its catalogue entry when there is one."""
    app_name = (assignment.app_name or "").upper()
    entry = catalogue.get(app_name)
    return {
        "id": entry.id if entry else None,
        "assignment_id": assignment.id,
        "name": app_name,
        "description": (entry.description if entry else "") or "",
        "provider": "Composio" if entry else None,
        "category": (entry.categories or [None])[0] if entry else None,
        "icon": entry.logo_url if entry else None,
        "permissions": {},
        "configuration": assignment.config or {},
        "assigned_at": assignment.assigned_at,
        "connected": app_name in connected,
    }
