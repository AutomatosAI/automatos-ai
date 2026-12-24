"""The skills a workspace can use, as ``GET /api/workspaces/{id}/skills`` and ``platform_list_workspace_skills``
read them.

- the workspace's own skills (``origin`` ``workspace``: made in the workspace or forked from a Marketplace
  skill, ``forked_from_skill_id`` naming the one it came from), by name;
- the Marketplace skills switched on for the workspace (``origin`` ``marketplace``), less one the workspace's
  own fork stands in for;
- on each, how many of the workspace's agents hold it (``assigned_agent_count``);
- and the Marketplace's size: its active global skills (``marketplace_total``).

``listed_skills`` gives each entry beside its stored row, so a reader can add what the route does not give.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel
from sqlalchemy.orm import Session

WORKSPACE_ORIGIN, MARKETPLACE_ORIGIN = "workspace", "marketplace"
CHARS_PER_TOKEN = 4

Listed = List[Tuple["WorkspaceSkillOut", Any]]


class WorkspaceSkillOut(BaseModel):
    skill_id: int
    name: str
    description: Optional[str] = None
    category: Optional[str] = None
    skill_version: Optional[str] = None
    tags: Optional[List[str]] = None
    estimated_tokens: int = 0
    skill_source: Optional[str] = None
    enabled_at: Optional[str] = None
    # Origin: 'marketplace' = enabled via junction (read-only original),
    # 'workspace' = workspace-owned (forked or user-created, editable).
    origin: str = MARKETPLACE_ORIGIN
    # If origin='workspace' and this skill was forked, the marketplace id it came from.
    forked_from_skill_id: Optional[int] = None
    # Number of agents in this workspace that have this skill assigned.
    assigned_agent_count: int = 0

    class Config:
        from_attributes = True


def assignment_counts(db: Session, workspace_id: Any) -> Dict[int, int]:
    """How many of the workspace's agents hold each skill, by skill id."""
    from sqlalchemy import func

    from core.models.core import Agent, agent_skills

    agents = db.query(Agent.id).filter(Agent.workspace_id == workspace_id).subquery()
    rows = (
        db.query(agent_skills.c.skill_id, func.count().label("agent_count"))
        .filter(agent_skills.c.agent_id.in_(agents))
        .group_by(agent_skills.c.skill_id)
        .all()
    )
    return {row.skill_id: row.agent_count for row in rows}


def _out(skill: Any, enabled_at: Any, origin: str, held: Dict[int, int], forked_from: Any = None) -> WorkspaceSkillOut:
    from modules.agents.services.skill_portability import tag_list

    return WorkspaceSkillOut(
        skill_id=skill.id, name=skill.name, description=skill.description, category=skill.category,
        skill_version=skill.skill_version, tags=tag_list(skill.tags),
        estimated_tokens=(len(skill.prompt_template) // CHARS_PER_TOKEN) if skill.prompt_template else 0,
        skill_source=skill.skill_source, enabled_at=enabled_at.isoformat() if enabled_at else None,
        origin=origin, forked_from_skill_id=forked_from, assigned_agent_count=held.get(skill.id, 0),
    )


def _owned(db: Session, workspace_id: Any, held: Dict[int, int]) -> Listed:
    """The workspace's own active skills, by name."""
    from core.models.core import Skill

    owned = (db.query(Skill).filter(Skill.workspace_id == workspace_id, Skill.is_active == True)  # noqa: E712
             .order_by(Skill.name).all())
    return [(_out(skill, skill.created_at, WORKSPACE_ORIGIN, held,
                  (skill.skill_metadata if isinstance(skill.skill_metadata, dict) else {})
                  .get("forked_from_skill_id")), skill)
            for skill in owned]


def _switched_on(db: Session, workspace_id: Any, owned: Listed, held: Dict[int, int]) -> Listed:
    """The Marketplace skills switched on for the workspace, less one listed already or shadowed by a fork."""
    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    seen: Set[int] = {out.skill_id for out, _skill in owned}
    forked: Set[int] = {out.forked_from_skill_id for out, _skill in owned if out.forked_from_skill_id is not None}
    rows = (db.query(WorkspaceEnabledSkill, Skill).join(Skill, Skill.id == WorkspaceEnabledSkill.skill_id)
            .filter(WorkspaceEnabledSkill.workspace_id == workspace_id).all())
    return [(_out(skill, enabled.enabled_at, MARKETPLACE_ORIGIN, held), skill)
            for enabled, skill in rows if skill.id not in seen and skill.id not in forked]


def listed_skills(db: Session, workspace_id: Any) -> Listed:
    """Each skill the workspace can use (see the module), beside its stored row."""
    held = assignment_counts(db, workspace_id)
    owned = _owned(db, workspace_id, held)
    return [*owned, *_switched_on(db, workspace_id, owned, held)]


def marketplace_total(db: Session) -> int:
    """How many active skills the Marketplace holds (global: no workspace)."""
    from core.models.core import Skill

    return db.query(Skill).filter(Skill.workspace_id.is_(None), Skill.is_active == True).count()  # noqa: E712


def workspace_skills(db: Session, workspace_id: Any) -> Dict[str, Any]:
    """The route's answer: ``{"items": [...], "marketplace_total": n}``."""
    return {"items": [out.model_dump() for out, _skill in listed_skills(db, workspace_id)],
            "marketplace_total": marketplace_total(db)}


__all__ = ["MARKETPLACE_ORIGIN", "WORKSPACE_ORIGIN", "WorkspaceSkillOut", "assignment_counts", "listed_skills",
           "marketplace_total", "workspace_skills"]
