"""PRD-290 §5.2, US-103 (D4) — a module's agents and Playbooks in a workspace, paused while the module is off.

**Agents.** A workspace's copy of one of the module's source agents (``cloned_from_id`` a row ``owner_type``
``module``) is paused by its status: ``active`` becomes ``PAUSED`` when the module is switched off in that
workspace, when the package is removed from the install (every workspace), or when the workspace's row is switched
off with no package. An agent a person had set to another status (inactive, training) is left as it is. Switching
the module on again makes ``PAUSED`` ``active``, for those copies only. Every path that starts an agent and reads
its status (``status == 'active'``) already refuses a paused one; the paths that did not read it ask
``agent_pause_refusal`` (or, in SQL, ``NOT_PAUSED_SQL``). Nothing is deleted.

**Playbooks** have no status: their pause is derived. A Playbook whose ``cloned_from_id`` is one of a module's source
Playbooks cannot start while that module is not on in its workspace, or once the install no longer holds the
module's package (``playbook_pause_refusal``, asked by ``playbook_run_refusal.run_refusal``, the net every run
passes). A Playbook step on a paused agent cannot start either.

**A person** cannot set a paused agent to any status but inactive while its module is off (``activation_refusal``,
asked by the agent update route).

Every query is scoped to the workspace asked about, except the package removal's, which pauses the module's copies
in every workspace as the removal switches the module off in every workspace.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

from sqlalchemy import select, update
from sqlalchemy.orm import Session, aliased

from core.models.core import Agent, WorkflowTemplate
from core.models.module_host import ModulePackage, WorkspaceModule
from services.marketplace_bundles.resolve import MODULE_OWNER

PAUSED = "paused"
ACTIVE = "active"
INACTIVE = "inactive"
WORKSPACE_OWNER = "workspace"
# A board claim's filter: the ticket's agent is not paused (``board_dispatcher``); ``{alias}`` is the ticket's table.
NOT_PAUSED_SQL = ("NOT EXISTS (SELECT 1 FROM agents paused_agent WHERE paused_agent.id = {alias}.assigned_agent_id "
                  "AND paused_agent.status = 'paused')")

AGENT_PAUSED_OFF = "{name} is paused: its module {module} is off in this workspace. Switch the module on to use it."
AGENT_PAUSED_GONE = "{name} is paused: its module {module} is no longer on this install."
AGENT_PAUSED_UNKNOWN = "{name} is paused: the module that brought it is off."
PLAYBOOK_PAUSED_OFF = ('Playbook {id} "{name}" can\'t run: its module {module} is off in this workspace. Switch the '
                       "module on, then run it again.")
PLAYBOOK_PAUSED_GONE = 'Playbook {id} "{name}" can\'t run: its module {module} is no longer on this install.'
STEP_AGENT_PAUSED = 'Playbook {id} "{name}" can\'t run: {reason}'
STAYS_PAUSED = ("{name} stays paused while its module is off in this workspace. Switch the module on, and its "
                "agents run again.")


def _module_sources(module_id: str):
    """The ids of the module's source agents, as a subquery (on an alias, so it never correlates with the rows
    an update changes)."""
    source = aliased(Agent)
    return select(source.id).where(source.owner_type == MODULE_OWNER, source.owner_id == module_id)


def pause_copies(db: Session, module_id: str, workspace_id: Any = None) -> int:
    """Pause the active copies of the module's agents in ``workspace_id`` (every workspace when None), in the
    caller's transaction. How many."""
    statement = (update(Agent).where(Agent.owner_type == WORKSPACE_OWNER, Agent.status == ACTIVE,
                                     Agent.cloned_from_id.in_(_module_sources(module_id)))
                 .values(status=PAUSED).execution_options(synchronize_session=False))
    if workspace_id is not None:
        statement = statement.where(Agent.workspace_id == workspace_id)
    return db.execute(statement).rowcount or 0


def resume_copies(db: Session, workspace_id: Any, module_id: str) -> int:
    """Make the paused copies of the module's agents in ``workspace_id`` active again, in the caller's transaction."""
    statement = (update(Agent).where(Agent.owner_type == WORKSPACE_OWNER, Agent.status == PAUSED,
                                     Agent.workspace_id == workspace_id,
                                     Agent.cloned_from_id.in_(_module_sources(module_id)))
                 .values(status=ACTIVE).execution_options(synchronize_session=False))
    return db.execute(statement).rowcount or 0


def module_of(db: Session, row: Any, model: Any) -> Optional[str]:
    """The id of the module whose source row ``row`` (an Agent or a WorkflowTemplate, per ``model``) was cloned
    from; None for any other row."""
    source_id = getattr(row, "cloned_from_id", None)
    if source_id is None:
        return None
    source = db.query(model.owner_type, model.owner_id).filter(model.id == source_id).first()
    return source.owner_id if source is not None and source.owner_type == MODULE_OWNER else None


def module_is_on(db: Session, workspace_id: Any, module_id: str) -> bool:
    """Whether the install holds the module's package and the module is on in the workspace."""
    if db.query(ModulePackage.module_id).filter(ModulePackage.module_id == module_id).first() is None:
        return False
    choice = db.get(WorkspaceModule, (workspace_id, module_id))
    return choice is not None and bool(choice.is_on)


def _why_off(db: Session, workspace_id: Any, module_id: str, off: str, gone: str, **values: Any) -> str:
    held = db.query(ModulePackage.module_id).filter(ModulePackage.module_id == module_id).first() is not None
    return (off if held else gone).format(module=module_id, **values)


def agent_pause_refusal(db: Session, agent: Any) -> Optional[str]:
    """Why ``agent`` can't run now, when its module paused it; None when it is not paused."""
    if agent is None or getattr(agent, "status", None) != PAUSED:
        return None
    module_id = module_of(db, agent, Agent)
    if module_id is None:
        return AGENT_PAUSED_UNKNOWN.format(name=agent.name)
    return _why_off(db, agent.workspace_id, module_id, AGENT_PAUSED_OFF, AGENT_PAUSED_GONE, name=agent.name)


def agent_id_paused(db: Session, agent_id: Any) -> Optional[str]:
    """``agent_pause_refusal`` for the agent ``agent_id``; None for none, or one not paused."""
    if agent_id is None:
        return None
    return agent_pause_refusal(db, db.query(Agent).filter(Agent.id == agent_id).first())


def playbook_pause_refusal(db: Session, playbook: Any) -> Optional[str]:
    """Why ``playbook`` can't start because of a module: its module is not on in its workspace (or no longer on
    the install), or a step's agent is paused. None when no module stops it."""
    module_id = module_of(db, playbook, WorkflowTemplate)
    if module_id is not None and not module_is_on(db, playbook.workspace_id, module_id):
        return _why_off(db, playbook.workspace_id, module_id, PLAYBOOK_PAUSED_OFF, PLAYBOOK_PAUSED_GONE,
                        id=playbook.id, name=playbook.name)
    for agent in _paused_step_agents(db, playbook.workspace_id, getattr(playbook, "steps", None)):
        return STEP_AGENT_PAUSED.format(id=playbook.id, name=playbook.name, reason=agent_pause_refusal(db, agent))
    return None


def _paused_step_agents(db: Session, workspace_id: Any, steps: Any) -> Iterable[Agent]:
    ids = {step.get("agent_id") for step in (steps if isinstance(steps, list) else []) if isinstance(step, dict)}
    wanted = [agent_id for agent_id in ids if isinstance(agent_id, int) and not isinstance(agent_id, bool)]
    if not wanted:
        return []
    return (db.query(Agent).filter(Agent.id.in_(wanted), Agent.workspace_id == workspace_id, Agent.status == PAUSED)
            .order_by(Agent.id).all())


def activation_refusal(db: Session, agent: Any, new_status: Optional[str]) -> Optional[str]:
    """Why a person may not set ``agent`` to ``new_status``: a paused agent stays paused, or becomes inactive,
    while its module is off in its workspace. None when the change may be made."""
    if new_status in (None, INACTIVE, PAUSED) or getattr(agent, "status", None) != PAUSED:
        return None
    module_id = module_of(db, agent, Agent)
    if module_id is not None and module_is_on(db, agent.workspace_id, module_id):
        return None
    return STAYS_PAUSED.format(name=agent.name)


__all__ = [
    "ACTIVE", "NOT_PAUSED_SQL", "PAUSED", "activation_refusal", "agent_id_paused", "agent_pause_refusal",
    "module_is_on", "module_of", "pause_copies", "playbook_pause_refusal", "resume_copies",
]
