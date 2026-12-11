"""The plugins an agent has (PRD-42 US-012): what ``GET /api/agents/{id}/plugins`` and ``platform_get_agent``
(``include: ["plugins"]``) both read.

``agent_plugins`` gives each plugin assigned to the agent, first-used first (its priority), with the
Marketplace row's id, slug, name, version, description and counts, and when it was assigned. The caller has
already found the agent.
"""
from __future__ import annotations

from typing import Any, Dict, List

from sqlalchemy.orm import Session


def agent_plugins(db: Session, agent_id: int) -> List[Dict[str, Any]]:
    """Each plugin assigned to agent ``agent_id``, in priority order, in the route's ``AgentPluginOut`` shape."""
    from core.models.marketplace_plugins import AgentAssignedPlugin, MarketplacePlugin

    rows = (
        db.query(AgentAssignedPlugin, MarketplacePlugin)
        .join(MarketplacePlugin, MarketplacePlugin.id == AgentAssignedPlugin.plugin_id)
        .filter(AgentAssignedPlugin.agent_id == agent_id)
        .order_by(AgentAssignedPlugin.priority.asc())
        .all()
    )
    return [
        {
            "plugin_id": str(plugin.id),
            "slug": plugin.slug,
            "name": plugin.name,
            "version": plugin.version,
            "description": plugin.description,
            "skills_count": plugin.skills_count or 0,
            "commands_count": plugin.commands_count or 0,
            "token_estimate": plugin.token_estimate or 0,
            "priority": assigned.priority or 0,
            "assigned_at": assigned.assigned_at.isoformat() if assigned.assigned_at else None,
        }
        for assigned, plugin in rows
    ]


__all__ = ["agent_plugins"]
