"""PRD-290 §5.2, US-103 (D4) — a module's skills in a workspace, off while the module is off.

A module's skill (``module_skills``: ``skill_source`` ``module``, ``skill_metadata`` naming the module) is a
workspace skill, so the skill loader would keep handing it to the agents it was given to after the module is off.
So, beside its agents' pause (``module_paused``):

* **Off.** Switching the module off in a workspace, switching off its row with no package, or removing its package
  from the install (every workspace) disables each of its skills that is active there: ``is_active`` false, and
  ``skill_metadata`` marked (``DISABLED_KEY``), so it is known the module, not a person, turned it off
  (``disable_skills``). Links to agents and the workspace's enabling stay; nothing is deleted.
* **On.** Switching it on again re-enables only the skills it marked (``enable_skills``), and removes the mark. A
  skill a person turned off (inactive with no mark, or no longer enabled for the workspace) stays as the person left
  it, and ``module_skills.give_skills`` gives it to no agent (``person_turned_off``).

Rows are flushed, never committed: the switch's transaction commits them. Every query is scoped to the workspace
asked about, except the package removal's, which turns the module's skills off in every workspace as the removal
switches the module off in every workspace.
"""
from __future__ import annotations

from typing import Any, List, Optional

from sqlalchemy.orm import Session

from core.models.core import Skill
from core.models.marketplace_plugins import WorkspaceEnabledSkill

MODULE_SOURCE = "module"
MODULE_KEY = "module"
DISABLED_KEY = "disabled_by_module"


def _module_skills(db: Session, module_id: str, workspace_id: Optional[Any]) -> List[Skill]:
    """The skills the module brought, in ``workspace_id`` (every workspace when None)."""
    query = db.query(Skill).filter(Skill.skill_source == MODULE_SOURCE,
                                   Skill.skill_metadata[MODULE_KEY].astext == module_id)
    if workspace_id is not None:
        query = query.filter(Skill.workspace_id == workspace_id)
    return query.order_by(Skill.id).all()


def disable_skills(db: Session, module_id: str, workspace_id: Optional[Any] = None) -> int:
    """Turn off the module's active skills in ``workspace_id`` (every workspace when None), marked as the module's
    doing (module docstring). How many."""
    turned_off = [row for row in _module_skills(db, module_id, workspace_id) if row.is_active]
    for row in turned_off:
        row.is_active = False
        row.skill_metadata = {**(row.skill_metadata or {}), DISABLED_KEY: True}
    db.flush()
    return len(turned_off)


def enable_skills(db: Session, workspace_id: Any, module_id: str) -> int:
    """Turn on again the module's skills in ``workspace_id`` that it turned off, and only those (module
    docstring). How many."""
    marked = [row for row in _module_skills(db, module_id, workspace_id)
              if not row.is_active and (row.skill_metadata or {}).get(DISABLED_KEY)]
    for row in marked:
        row.is_active = True
        row.skill_metadata = {key: value for key, value in row.skill_metadata.items() if key != DISABLED_KEY}
    db.flush()
    return len(marked)


def person_turned_off(db: Session, workspace_id: Any, skill: Skill) -> bool:
    """Whether a person turned the module's skill off in the workspace: inactive with no module mark, or no longer
    enabled for the workspace."""
    if not skill.is_active:
        return not (skill.skill_metadata or {}).get(DISABLED_KEY)
    enabled = (db.query(WorkspaceEnabledSkill.skill_id)
               .filter(WorkspaceEnabledSkill.workspace_id == workspace_id, WorkspaceEnabledSkill.skill_id == skill.id)
               .first())
    return enabled is None


__all__ = ["DISABLED_KEY", "disable_skills", "enable_skills", "person_turned_off"]
