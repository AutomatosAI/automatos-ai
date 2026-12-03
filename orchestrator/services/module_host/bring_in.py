"""PRD-290 §5.2 (US-102, D2, D3) — switching a module on brings its agents, Playbooks and skills into the workspace.

``bring_in`` runs inside ``switching.switch_on``'s transaction, after its refusals and before the module is marked on,
so the key, the module's rows, the copies and the audit row commit together or not at all:

1. **The quota (D3).** Under the workspace's agent-count lock (``bring_guards.hold_agent_count``, so two modules
   switched on at once can't both pass it), the agents to add are the module's agent documents the workspace has
   no copy of yet. ``agent_quota.require_agent_room(adding=N)`` answers for all of them at once, before anything is
   written: past the plan's agents it raises ``AgentLimitReached`` with the plan's sentence, and the switch is
   refused.
2. **The source rows.** Under the module's source-row lock (``bring_guards.hold_module_sources``, so two workspaces
   switching it on at once write each row once), each agent document, then each Playbook document, is written as
   the module's own source row (``marketplace_bundles.module_items``): new, or updated in place by a newer
   package. Never a Marketplace row.
3. **The workspace's copies,** through the one installer every Marketplace install uses
   (``package_installer.install_agent_from`` / ``install_playbook_from``): the copy (its model chosen by
   ``agent_install_model``, the rule every install follows), its skills, plugins and apps; a Playbook's helpers are
   the module's own agents, found by name among them. A copy that exists is reused, never overwritten, so switching
   on twice adds nothing twice.
4. **Resumed.** Copies paused when the module was switched off are active again (``module_paused.resume_copies``).
5. **The skills.** The module's skills it turned off when it was switched off are on again
   (``module_skills_off.enable_skills``; one a person turned off stays off). Each SKILL.md becomes a workspace
   skill, enabled and given to the agents it names (``module_skills.give_skills``), Auto included.

The installer is ``async`` (its skill and plugin steps are coroutines that never wait on I/O: they read and flush the
caller's session). A switch is a plain ``def`` route run in the threadpool, with no event loop in its thread, so the
installs run on a loop of their own (``bring_guards.run_without_a_loop``), in the same session and transaction.
Nothing in them commits. Called from inside a running loop, ``bring_in`` raises ``RuntimeError`` before it writes.

The answer lists what was added, by kind and name, for the switch's audit row.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from core.models.core import Agent
from services.marketplace_bundles import module_items
from services.module_host.bring_guards import (hold_agent_count, hold_module_sources, require_no_running_loop,
                                               run_without_a_loop)
from services.module_host.brings import KIND_AGENT, KIND_PLAYBOOK, KIND_SKILL, Brought
from services.module_host.module_paused import resume_copies
from services.module_host.module_skills import give_skills
from services.module_host.module_skills_off import enable_skills

ADDED_STATUS = "cloned"
BRING_IN = "Switching a module on"


@dataclass(frozen=True)
class BroughtIn:
    """What switching on added to the workspace, by name, how many paused copies it resumed and how many of its
    skills it turned on again."""

    agents: Tuple[str, ...] = ()
    playbooks: Tuple[str, ...] = ()
    skills: Tuple[str, ...] = ()
    resumed: int = 0
    skills_enabled: int = 0
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def as_details(self) -> Dict[str, Any]:
        """The audit row's account of it."""
        return {"agents_added": list(self.agents), "playbooks_added": list(self.playbooks),
                "skills_added": list(self.skills), "agents_resumed": self.resumed,
                "skills_enabled": self.skills_enabled}


def agents_to_add(db: Session, workspace_id: Any, module_id: str, brought: Sequence[Brought]) -> int:
    """How many of the module's agent documents the workspace has no copy of yet."""
    from modules.tools.discovery.cascade_installer import workspace_clone_of

    sources = module_items.source_agents(db, module_id)
    keys = [item.key for item in brought if item.kind == KIND_AGENT]
    return sum(1 for key in keys if key not in sources or workspace_clone_of(db, workspace_id, sources[key]) is None)


def bring_in(db: Session, workspace_id: Any, user_id: Optional[int], module_id: str,
             brought: Sequence[Brought]) -> BroughtIn:
    """Bring the module's files into the workspace (module docstring), in the caller's transaction.
    ``AgentLimitReached`` past the plan's agents, before anything is written; ``SourceRefused`` for a document that
    can't be written. The caller rolls back on either."""
    from services.agent_quota import require_agent_room

    if not brought:
        return BroughtIn()
    require_no_running_loop(BRING_IN)
    hold_agent_count(db, workspace_id)
    adding = agents_to_add(db, workspace_id, module_id, brought)
    if adding:
        require_agent_room(db, workspace_id, adding=adding)
    hold_module_sources(db, module_id)
    agents = [module_items.upsert_module_agent(db, module_id, item.document, item.revision)
              for item in brought if item.kind == KIND_AGENT]
    playbooks = [module_items.upsert_module_playbook(db, module_id, item.document, item.revision)
                 for item in brought if item.kind == KIND_PLAYBOOK]
    added_agents, added_playbooks, warnings = run_without_a_loop(
        BRING_IN, lambda: _install(db, workspace_id, user_id, module_id, agents, playbooks))
    resumed = resume_copies(db, workspace_id, module_id)
    skills_on = enable_skills(db, workspace_id, module_id)
    copies = _copies(db, workspace_id, module_id)
    skills = give_skills(db, workspace_id, module_id, [item for item in brought if item.kind == KIND_SKILL], copies,
                         user_id)
    return BroughtIn(agents=added_agents, playbooks=added_playbooks,
                     skills=tuple(given.skill.name for given in skills if given.added), resumed=resumed,
                     skills_enabled=skills_on, warnings=warnings)


async def _install(db: Session, workspace_id: Any, user_id: Optional[int], module_id: str, agents: List[Agent],
                   playbooks: List[Any]) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """Each source agent, then each source Playbook, installed by the shared installer; what was added, by name."""
    from services.package_installer import install_agent_from, install_playbook_from

    added_agents: List[str] = []
    added_playbooks: List[str] = []
    warnings: List[str] = []
    for agent in agents:
        manifest = await install_agent_from(db, workspace_id, agent, user_id)
        added_agents.extend(_added(manifest, KIND_AGENT))
        warnings.extend(manifest.warnings)
    helper_named = module_items.module_agent_named(module_id)
    for playbook in playbooks:
        manifest = await install_playbook_from(db, workspace_id, playbook, user_id, helper_named=helper_named)
        added_playbooks.extend(_added(manifest, KIND_PLAYBOOK))
        warnings.extend(manifest.warnings)
    return tuple(added_agents), tuple(added_playbooks), tuple(warnings)


def _added(manifest: Any, kind: str) -> List[str]:
    return [registration.name for registration in manifest.registrations
            if registration.type == kind and registration.status == ADDED_STATUS]


def _copies(db: Session, workspace_id: Any, module_id: str) -> Dict[str, Agent]:
    """The workspace's copy of each of the module's source agents, by the externalId it was written from."""
    from modules.tools.discovery.cascade_installer import workspace_clone_of

    found: Dict[str, Agent] = {}
    for external_id, source in module_items.source_agents(db, module_id).items():
        copy = workspace_clone_of(db, workspace_id, source)
        if copy is not None:
            found[external_id] = copy
    return found


__all__ = ["BroughtIn", "agents_to_add", "bring_in"]
