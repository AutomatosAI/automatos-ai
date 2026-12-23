"""PRD-290 §5.2 (US-102) — a module's SKILL.md, made a skill of the workspace that switched the module on.

Each SKILL.md a module brings (``brings.ModuleSkill``) becomes one workspace skill, as a person's pasted SKILL.md
does (``api/workspace_skills.create_workspace_skill``): a ``skills`` row of the workspace holding the whole text in
``prompt_template`` (what the skill loader reads), its frontmatter's description, category, tags and version, and
its frontmatter in ``skill_metadata``; enabled for the workspace (``workspace_enabled_skills``). It differs in where
it came from: ``skill_source`` is ``module`` and ``skill_metadata`` names the module (``MODULE_KEY``).

It is given (``agent_skills``) to each agent its ``agents`` key names: the workspace's copy of the module's agent
document with that externalId, and, for ``auto``, the workspace's own Auto.

Switching on again adds nothing twice: a skill is found by workspace, source, module and name, and an agent that
already has it keeps its link. A skill a person turned off (``module_skills_off.person_turned_off``) is given to no
agent; one the module turned off when it was switched off is on again first (``module_skills_off.enable_skills``). A skill the workspace has is never overwritten by a newer package. A workspace's skill
names are unique (``uq_skills_workspace_id_name``): a name another of the workspace's skills holds refuses the switch
(``SourceRefused``, ``NAME_TAKEN``) before the row is written, so the switch rolls back with a sentence. Rows are
flushed, never committed: the switch's transaction commits them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import insert
from sqlalchemy.orm import Session

from core.models.core import Agent, Skill, agent_skills
from core.models.marketplace_plugins import WorkspaceEnabledSkill
from core.workspaces.audit_capture import changes_to
from services.marketplace_bundles.module_items import SourceRefused
from services.module_host.brings import AUTO, Brought, ModuleSkill
from services.module_host.module_skills_off import MODULE_KEY, MODULE_SOURCE, person_turned_off

SKILL_TYPE = "cognitive"
DEFAULT_VERSION = "1.0.0"
SKILL_VERSION_MAX = 20
NAME_TAKEN = ("This workspace already has a skill called {name}. Rename or remove that skill, then switch the "
              "module on.")


@dataclass(frozen=True)
class GivenSkill:
    """A module skill in the workspace: its row, whether this switch added it, and the agents it was given now."""

    skill: Skill
    added: bool
    given_to: Tuple[int, ...]


def give_skills(db: Session, workspace_id: Any, module_id: str, skills: Iterable[Brought],
                copies: Dict[str, Agent], user_id: Optional[int]) -> List[GivenSkill]:
    """Each module skill made (or found) in the workspace, enabled, and given to the agents it names; ``copies``
    are the workspace's copies of the module's agents by externalId."""
    auto = _auto(db, workspace_id)
    given = []
    for item in skills:
        skill, added = _skill_row(db, workspace_id, module_id, item.skill, user_id)
        if not added and person_turned_off(db, workspace_id, skill):
            given.append(GivenSkill(skill=skill, added=False, given_to=()))
            continue
        holders = [agent for agent in (_holder(name, copies, auto) for name in item.skill.agents) if agent is not None]
        given.append(GivenSkill(skill=skill, added=added, given_to=_give(db, skill, holders)))
    return given


def module_skill(db: Session, workspace_id: Any, module_id: str, name: str) -> Optional[Skill]:
    """The workspace's skill ``name`` that the module brought, or None."""
    rows = (db.query(Skill)
            .filter(Skill.workspace_id == workspace_id, Skill.skill_source == MODULE_SOURCE, Skill.name == name)
            .order_by(Skill.id).all())
    return next((row for row in rows if (row.skill_metadata or {}).get(MODULE_KEY) == module_id), None)


def _skill_row(db: Session, workspace_id: Any, module_id: str, skill: ModuleSkill,
               user_id: Optional[int]) -> Tuple[Skill, bool]:
    found = module_skill(db, workspace_id, module_id, skill.name)
    if found is not None:
        return found, False
    if db.query(Skill.id).filter(Skill.workspace_id == workspace_id, Skill.name == skill.name).first() is not None:
        raise SourceRefused(NAME_TAKEN.format(name=skill.name))
    row = Skill(
        name=skill.name, description=skill.description, skill_type=SKILL_TYPE, category=skill.category,
        tags=list(skill.tags) if skill.tags is not None else None, prompt_template=skill.text,
        skill_source=MODULE_SOURCE, skill_version=(skill.version or DEFAULT_VERSION)[:SKILL_VERSION_MAX],
        workspace_id=workspace_id, is_active=True, created_by=str(user_id) if user_id else None,
        skill_metadata={**dict(skill.metadata), MODULE_KEY: module_id},
    )
    db.add(row)
    db.flush()
    db.add(WorkspaceEnabledSkill(workspace_id=workspace_id, skill_id=row.id, enabled_by=user_id))
    db.flush()
    return row, True


def _auto(db: Session, workspace_id: Any) -> Optional[Agent]:
    from services.orchestrator_auto_agent import auto_row

    return auto_row(db, workspace_id)


def _holder(name: str, copies: Dict[str, Agent], auto: Optional[Agent]) -> Optional[Agent]:
    return auto if name == AUTO else copies.get(name)


def _give(db: Session, skill: Skill, agents: List[Agent]) -> Tuple[int, ...]:
    """Link ``skill`` to each of ``agents`` that has no link to it yet; the ids linked now."""
    wanted = list(dict.fromkeys(agent.id for agent in agents))
    if not wanted:
        return ()
    held = {agent_id for (agent_id,) in db.query(agent_skills.c.agent_id).filter(
        agent_skills.c.skill_id == skill.id, agent_skills.c.agent_id.in_(wanted))}
    new = [agent_id for agent_id in wanted if agent_id not in held]
    if new:
        with changes_to(db, "agent_skills", skill_id=skill.id, agent_id=new):
            db.execute(insert(agent_skills), [{"agent_id": agent_id, "skill_id": skill.id, "priority": 0}
                                              for agent_id in new])
    return tuple(new)


__all__ = ["GivenSkill", "MODULE_KEY", "MODULE_SOURCE", "NAME_TAKEN", "give_skills", "module_skill"]
