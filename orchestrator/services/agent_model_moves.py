"""Move the agents a person names (PRD-287 US-403 "Move them too", US-405 the one-press fix; R15, D9).

``POST /api/models/agents/move`` (``api.agent_model_moves``) serves both, by its ``to``:

- ``default``: each agent to the workspace's default, the model Auto runs on (D23,
  ``services.workspace_default_model``): "Move them too" after a key;
- ``fix``: each agent that cannot run to its fix, worked out again here as the read worked it out
  (``services.agent_model_fix``), never taken from the request.

Each agent is moved through the ordinary checked save, one by one (``model_limit_changes.move_agent``, the
same mover the owner's limit uses), so every rule a save obeys holds. Each move is committed as it succeeds; an
agent the save refuses is left as it was, named with the save's reason, and the session is rolled back at
once, so nothing a refused lookup began (a catalogue row for its target) is kept: ``moved`` is exactly what
was committed. Auto is moved only by
``fix``, through Auto's own save's check (``auto_model_move.checked_auto_move``), and only for someone who may
change Auto's model (``workspace:manage``). Only the caller's workspace's agents: an id from anywhere else is
answered "not found" and nothing changes for it. A session agent is never moved.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from core.cli_runtime import is_cli_agent
from core.llm.own_server_models import as_uuid
from core.models import Agent
from services import agent_model_fix
from services.agents_cannot_run import judge_agents
from services.auto_model_move import checked_auto_move
from services.model_limit_changes import AgentOnModel, MoveRefused, move_agent
from services.orchestrator_auto_agent import is_workspace_auto
from services.workspace_default_model import workspace_default_route

logger = logging.getLogger(__name__)

TO_DEFAULT = "default"
TO_FIX = "fix"
MOVE_TARGETS: Tuple[str, ...] = (TO_DEFAULT, TO_FIX)

NOT_FOUND = "No agent with this id in this workspace."
SESSION_AGENT = "This agent runs as a session on your machine. Its model is set there."
AUTO_IS_THE_DEFAULT = "Auto's model is the workspace's default. Change it in Settings → Models."
AUTO_NEEDS_MANAGER = "Only an owner or admin can change Auto's model."
NO_FIX = "No model can be offered for this agent now. Add a key for a provider, then try again."
CAN_RUN = "This agent can run on its model, so there is nothing to fix."


@dataclass(frozen=True)
class NotMoved:
    """An agent that was not moved, and why, in plain words."""

    agent_id: int
    name: Optional[str]
    reason: str


@dataclass(frozen=True)
class MoveOutcome:
    """The agents moved (on their new model) and those not moved."""

    moved: Tuple[AgentOnModel, ...] = ()
    not_moved: Tuple[NotMoved, ...] = ()


def _agents(db: Session, workspace_id: Any, agent_ids: Sequence[int]) -> Dict[int, Any]:
    """The named agents of the caller's workspace, in one query; an id of another workspace is absent."""
    return {agent.id: agent for agent in
            db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.id.in_(list(agent_ids))).all()}


def _fix_targets(db: Session, workspace_id: Any) -> Dict[int, Optional[agent_model_fix.Fix]]:
    """Each agent that cannot run, by id, with its fix (None: none can be offered), worked out as the read."""
    read, states = judge_agents(db, workspace_id)
    return agent_model_fix.fixes(db, workspace_id, read, states)


def _auto_fix(db: Session, workspace_id: Any, auto: Any, fix: agent_model_fix.Fix,
              can_manage: bool) -> AgentOnModel:
    """Auto to its fix through Auto's own save's check; raises ``MoveRefused`` with why not."""
    if not can_manage:
        raise MoveRefused(AUTO_NEEDS_MANAGER, reason=AUTO_NEEDS_MANAGER)
    refusal = checked_auto_move(db, workspace_id, auto, fix.row)
    if refusal is not None:
        raise MoveRefused(refusal, reason=refusal)
    return AgentOnModel(agent_id=auto.id, name=auto.name, provider=fix.provider, model_id=fix.model_id)


@dataclass(frozen=True)
class _Request:
    """One request's targets, read once."""

    workspace_id: Any
    to: str
    can_manage: bool
    default: Optional[Tuple[str, str]]
    fixes: Dict[int, Optional[agent_model_fix.Fix]]


def _move_one(db: Session, request: _Request, agent: Any) -> AgentOnModel:
    """Move one agent of the workspace; ``MoveRefused`` with the reason when it is not moved."""
    if is_cli_agent(agent.configuration):
        raise MoveRefused(SESSION_AGENT, reason=SESSION_AGENT)
    if request.to == TO_DEFAULT:
        if is_workspace_auto(agent):
            raise MoveRefused(AUTO_IS_THE_DEFAULT, reason=AUTO_IS_THE_DEFAULT)
        return move_agent(db, request.workspace_id, agent, *request.default)
    if agent.id not in request.fixes:
        raise MoveRefused(CAN_RUN, reason=CAN_RUN)
    fix = request.fixes[agent.id]
    if fix is None:
        raise MoveRefused(NO_FIX, reason=NO_FIX)
    if is_workspace_auto(agent):
        return _auto_fix(db, request.workspace_id, agent, fix, request.can_manage)
    return move_agent(db, request.workspace_id, agent, fix.provider, fix.model_id)


def _unique(agent_ids: Sequence[int]) -> List[int]:
    return list(dict.fromkeys(agent_ids))


def move_agents(db: Session, workspace_id: Any, agent_ids: Sequence[int], to: str, *,
                can_manage: bool) -> MoveOutcome:
    """Move each named agent of ``workspace_id`` (``to``: ``default`` or ``fix``) through the checked save,
    committing each move as it succeeds. A refused agent is left and named, and the session is rolled back
    after it. Any other failure rolls back what is uncommitted and is raised, logged."""
    workspace = as_uuid(workspace_id)
    ids = _unique(agent_ids)
    agents = _agents(db, workspace, ids)
    request = _Request(workspace_id=workspace, to=to, can_manage=can_manage,
                       default=workspace_default_route(db, workspace) if to == TO_DEFAULT else None,
                       fixes=_fix_targets(db, workspace) if to == TO_FIX else {})
    moved: List[AgentOnModel] = []
    not_moved: List[NotMoved] = []
    try:
        for agent_id in ids:
            agent = agents.get(agent_id)
            if agent is None:
                not_moved.append(NotMoved(agent_id=agent_id, name=None, reason=NOT_FOUND))
                continue
            name = agent.name
            try:
                one = _move_one(db, request, agent)
                db.commit()
                moved.append(one)
            except MoveRefused as refused:
                db.rollback()  # a catalogue row a lookup made for the refused target is not kept
                not_moved.append(NotMoved(agent_id=agent_id, name=name, reason=refused.reason))
    except Exception:
        logger.exception("Moving agents of workspace %s failed; the move in hand was not kept", workspace)
        db.rollback()
        raise
    logger.info("Workspace %s moved %d agent(s) to %s; %d not moved", workspace, len(moved), to, len(not_moved))
    return MoveOutcome(moved=tuple(moved), not_moved=tuple(not_moved))


__all__ = [
    "AUTO_IS_THE_DEFAULT", "AUTO_NEEDS_MANAGER", "CAN_RUN", "MOVE_TARGETS", "NOT_FOUND", "NO_FIX", "SESSION_AGENT",
    "TO_DEFAULT", "TO_FIX", "MoveOutcome", "NotMoved", "move_agents",
]
