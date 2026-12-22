"""Replace an agent's plugins (PRD-42 US-016, PRD-71): what ``PUT /api/agents/{id}/plugins`` and
``platform_set_agent_plugins`` both run.

``set_agent_plugins`` takes the agent's new plugin list, in the order it is used (the first first):

1. each id once, in the order first given; every one must be switched on for the workspace, else
   ``PluginsNotEnabled`` names those that are not and nothing changes;
2. the agent's assignments are replaced by the list, its priority the list's order;
3. the skills each plugin materialised are switched on for the workspace and given to the agent (those it
   does not hold already). A skill id the skills table no longer holds is skipped and logged.

It does not commit: the caller commits once, so a failure after it changes nothing.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Sequence, Set, Tuple

from sqlalchemy.orm import Session
from core.workspaces.audit_capture import changes_to

logger = logging.getLogger(__name__)


class PluginsNotEnabled(Exception):
    """Plugins the workspace has not switched on: ``not_enabled`` holds their ids as text."""

    def __init__(self, not_enabled: List[str]) -> None:
        super().__init__(", ".join(not_enabled))
        self.not_enabled = not_enabled


@dataclass(frozen=True)
class PluginsSet:
    """What a replacement set: the plugin ids in order, the skills the plugins named, and those given."""

    plugin_ids: Tuple[Any, ...]
    candidate_skill_ids: frozenset
    valid_skill_ids: frozenset


def once_each(plugin_ids: Sequence[Any]) -> List[Any]:
    """``plugin_ids`` with each id once, in the order first given."""
    seen: Set[Any] = set()
    unique: List[Any] = []
    for plugin_id in plugin_ids:
        if plugin_id not in seen:
            seen.add(plugin_id)
            unique.append(plugin_id)
    return unique


def _check_enabled(db: Session, workspace_id: Any, plugin_ids: List[Any]) -> None:
    """Raise ``PluginsNotEnabled`` for the ids ``workspace_id`` has not switched on."""
    from core.models.marketplace_plugins import WorkspaceEnabledPlugin

    if not plugin_ids:
        return
    enabled = {row.plugin_id for row in db.query(WorkspaceEnabledPlugin.plugin_id).filter(
        WorkspaceEnabledPlugin.workspace_id == workspace_id).all()}
    not_enabled = [str(plugin_id) for plugin_id in plugin_ids if plugin_id not in enabled]
    if not_enabled:
        raise PluginsNotEnabled(not_enabled)


def _replace(db: Session, agent_id: int, plugin_ids: List[Any]) -> None:
    """The agent's assignments dropped, and the new ones added with the list's order as their priority."""
    from core.models.marketplace_plugins import AgentAssignedPlugin

    with changes_to(db, "agent_assigned_plugins", agent_id=agent_id):
        db.query(AgentAssignedPlugin).filter(AgentAssignedPlugin.agent_id == agent_id).delete(
            synchronize_session="fetch")
        for priority, plugin_id in enumerate(plugin_ids):
            db.add(AgentAssignedPlugin(agent_id=agent_id, plugin_id=plugin_id, priority=priority))


def _link_skills(db: Session, agent_id: int, workspace_id: Any, valid_skill_ids: Set[int]) -> None:
    """The skills switched on for the workspace, and the ones the agent lacks given to it."""
    from sqlalchemy import select
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from core.models.core import agent_skills
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    with changes_to(db, "workspace_enabled_skills", workspace_id=workspace_id, skill_id=valid_skill_ids):
        for skill_id in valid_skill_ids:  # composite key (workspace_id, skill_id): ON CONFLICT DO NOTHING
            db.execute(pg_insert(WorkspaceEnabledSkill).values(workspace_id=workspace_id, skill_id=skill_id)
                       .on_conflict_do_nothing())
    held = {row[0] for row in db.execute(
        select(agent_skills.c.skill_id).where(agent_skills.c.agent_id == agent_id)).fetchall()}
    with changes_to(db, "agent_skills", agent_id=agent_id):
        for skill_id in valid_skill_ids - held:  # agent_skills has no unique constraint
            db.execute(agent_skills.insert().values(agent_id=agent_id, skill_id=skill_id))
    logger.info("Auto-assigned %d materialized skill(s) to agent %s", len(valid_skill_ids), agent_id)


def materialised_skills(db: Session, plugin_ids: List[Any]) -> Tuple[Set[int], Set[int]]:
    """(the skill ids the plugins materialised, those the skills table still holds)."""
    from core.models.core import Skill
    from core.models.marketplace_plugins import MarketplacePlugin

    candidates: Set[int] = set()
    if plugin_ids:
        for plugin in db.query(MarketplacePlugin).filter(MarketplacePlugin.id.in_(plugin_ids)).all():
            candidates.update(plugin.materialized_skill_ids or [])
    if not candidates:
        return candidates, set()
    valid = {row[0] for row in db.query(Skill.id).filter(Skill.id.in_(candidates)).all()}
    if len(valid) < len(candidates):
        logger.warning("Skipping %d stale materialized_skill_ids: %s", len(candidates - valid), candidates - valid)
    return candidates, valid


def set_agent_plugins(db: Session, workspace_id: Any, agent_id: int, plugin_ids: Sequence[Any]) -> PluginsSet:
    """Replace agent ``agent_id``'s plugins with ``plugin_ids`` (see the module). Not committed."""
    unique = once_each(plugin_ids)
    _check_enabled(db, workspace_id, unique)
    _replace(db, agent_id, unique)
    candidates, valid = materialised_skills(db, unique)
    if valid:
        _link_skills(db, agent_id, workspace_id, valid)
    return PluginsSet(plugin_ids=tuple(unique), candidate_skill_ids=frozenset(candidates),
                      valid_skill_ids=frozenset(valid))


def answer(agent_id: int, done: PluginsSet) -> dict:
    """The route's answer to a replacement."""
    return {
        "success": True,
        "message": f"Agent plugins updated ({len(done.plugin_ids)} assigned)",
        "agent_id": agent_id,
        "plugin_ids": [str(plugin_id) for plugin_id in done.plugin_ids],
        "materialized_skill_ids": (sorted(int(sid) for sid in done.valid_skill_ids)
                                   if done.candidate_skill_ids else []),
    }


__all__ = ["PluginsNotEnabled", "PluginsSet", "answer", "materialised_skills", "once_each", "set_agent_plugins"]
