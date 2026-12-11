"""Switching a Marketplace skill off for a workspace: ``DELETE /api/workspaces/{id}/skills/{skill_id}`` and
``platform_uninstall_skill`` call the one function, ``disable_skill``.

It deletes the workspace's switch for the skill (its ``workspace_enabled_skills`` row) and takes the skill from
every agent of the workspace that held it, in one commit. A skill the workspace has not switched on changes
nothing and answers None; the route turns that into its 404.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from sqlalchemy import and_, delete
from sqlalchemy.orm import Session


def switch_of(db: Session, workspace_id: Any, skill_id: int) -> Any:
    """The workspace's switch for the skill (its ``WorkspaceEnabledSkill`` row), or None."""
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    return db.query(WorkspaceEnabledSkill).filter(
        WorkspaceEnabledSkill.workspace_id == workspace_id,
        WorkspaceEnabledSkill.skill_id == skill_id,
    ).first()


def _take_from_the_agents(db: Session, workspace_id: Any, skill_id: int) -> int:
    """Take the skill from every agent of the workspace; how many held it."""
    from core.models.core import Agent, agent_skills

    agent_ids = [row.id for row in db.query(Agent.id).filter(Agent.workspace_id == workspace_id).all()]
    if not agent_ids:
        return 0
    removed = db.execute(delete(agent_skills).where(and_(agent_skills.c.agent_id.in_(agent_ids),
                                                         agent_skills.c.skill_id == skill_id)))
    return removed.rowcount


def disable_skill(db: Session, workspace_id: Any, skill_id: int) -> Optional[Dict[str, Any]]:
    """Switch the skill off for the workspace and take it from its agents, committed; None (nothing changed)
    when the workspace has not switched it on."""
    switch = switch_of(db, workspace_id, skill_id)
    if switch is None:
        return None
    removed = _take_from_the_agents(db, workspace_id, skill_id)
    db.delete(switch)
    db.commit()
    return {"skill_id": skill_id, "workspace_id": str(workspace_id), "agents_unassigned": removed}


__all__ = ["disable_skill", "switch_of"]
