"""Nothing stops without the owner seeing it first (PRD-287 §4.5 item 5, US-401, D21).

Switching the owner's limit on, and taking models off its list, each first NAME the agents that would stop
(``plan_switch``, ``plan_removal``: a preview, which changes nothing), and offer to move them to the
workspace's default (D23, ``services.workspace_default_model``). Only the confirm (``carry_out``) changes
anything: the change is made in the session first, then each agent is moved through the ordinary checked
save (``api.agent_model_config.checked_model_config``), so every rule a save obeys holds against the new
limit; one commit ends it. If a move is refused, the person is told which agent and why, the session is
rolled back, and neither the switch, the list nor any agent has changed.

An agent "would stop" when it is not a session agent and the route it runs on is outside the limit after
the change, judged as a call is (``model_limit.allowed_routes``): an agent with no model of its own runs on
the install's default, as the factory gives it. The default is offered as the move's target only when it is
itself on the list after the change; when it is not, the preview says so and offers no move.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, FrozenSet, List, Optional, Tuple

from fastapi import HTTPException
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from core.cli_runtime import is_cli_agent
from core.llm import new_agent_model
from core.llm.no_key import provider_label
from core.llm.own_server_models import as_uuid
from core.models import Agent
from core.models.workspaces import Workspace
from services import model_limit, model_limit_call
from services.model_choice import CONFIG_MODEL_ID, CONFIG_PROVIDER, current_route
from services.workspace_default_model import workspace_default_route

logger = logging.getLogger(__name__)

NO_MOVE = ("The workspace's default, {model} on {provider}, is not on the list after this change, so these "
           "agents cannot be moved to it. Add it to the list first, or choose a model for each agent.")
NOTHING_CHANGED = "Nothing was changed: {reason}"
MOVE_FAILED = "{name} could not be moved to {model}: {reason}"
NO_WORKSPACE = "This workspace could not be found."


class LimitChangeRefused(Exception):
    """A confirm that changed nothing: a move was refused, or no move could be offered. For the person."""


@dataclass(frozen=True)
class AgentOnModel:
    """An agent, by its name in this workspace, and the model it runs on."""

    agent_id: int
    name: str
    provider: str
    model_id: str


@dataclass(frozen=True)
class DefaultModel:
    """The workspace's default, and whether it is on the list after the change."""

    provider: str
    model_id: str
    inside: bool


@dataclass(frozen=True)
class StopPreview:
    """What a change would stop, and the move offered: to the default, only when it is on the list."""

    would_stop: Tuple[AgentOnModel, ...]
    default: DefaultModel
    move_offered: bool
    no_move_reason: Optional[str]


@dataclass(frozen=True)
class Plan:
    """A preview, with the agent rows it names, for the confirm to move."""

    preview: StopPreview
    agents: Tuple[Any, ...]


def agent_route(agent: Any) -> model_limit.Route:
    """The route ``agent`` runs on: its own model, else the install's default (as the factory gives it)."""
    provider, model_id = current_route(getattr(agent, "model_config", None))
    if not model_id:
        provider, model_id = new_agent_model.default_route()
    return model_limit.route_of(provider, model_id)


def stopping_agents(db: Session, workspace_id: Any,
                    allowed: Optional[FrozenSet[model_limit.Route]]) -> List[Tuple[Any, AgentOnModel]]:
    """This workspace's agents that would stop under ``allowed`` (None: the limit is off, nobody stops),
    by name. Session agents run on the person's machine and are never judged."""
    if allowed is None:
        return []
    agents = (db.query(Agent).filter(Agent.workspace_id == as_uuid(workspace_id))
              .order_by(Agent.name, Agent.id).all())
    stopping = []
    for agent in agents:
        provider, model_id = agent_route(agent)
        if is_cli_agent(agent.configuration) or model_limit.allows(allowed, provider, model_id):
            continue
        stopping.append((agent, AgentOnModel(agent_id=agent.id, name=agent.name, provider=provider,
                                             model_id=model_id)))
    return stopping


def plan_for(db: Session, workspace_id: Any, listed_after: Optional[FrozenSet[model_limit.Route]]) -> Plan:
    """What a change leaving ``listed_after`` as the list would stop (None: the limit is off after it)."""
    allowed = None if listed_after is None else model_limit.allowed_routes(listed_after)
    stopping = stopping_agents(db, workspace_id, allowed)
    provider, model_id = model_limit.route_of(*workspace_default_route(db, workspace_id))
    inside = listed_after is None or (provider, model_id) in listed_after
    preview = StopPreview(
        would_stop=tuple(named for _agent, named in stopping),
        default=DefaultModel(provider=provider, model_id=model_id, inside=inside),
        move_offered=bool(stopping) and inside,
        no_move_reason=None if inside else NO_MOVE.format(model=model_id, provider=provider_label(provider)),
    )
    return Plan(preview=preview, agents=tuple(agent for agent, _named in stopping))


def plan_switch(db: Session, workspace_id: Any, limited: bool) -> Plan:
    """Switching the limit on stops the agents outside the list the workspace has now; off stops nobody."""
    return plan_for(db, workspace_id, model_limit.listed_routes(db, workspace_id) if limited else None)


def plan_removal(db: Session, workspace_id: Any, removed: FrozenSet[model_limit.Route]) -> Plan:
    """Taking ``removed`` off the list stops the agents on them while the limit is on; with it off, nobody."""
    if not model_limit.is_limited(db, workspace_id):
        return plan_for(db, workspace_id, None)
    return plan_for(db, workspace_id, model_limit.listed_routes(db, workspace_id) - removed)


def set_switch(db: Session, workspace_id: Any, limited: bool) -> None:
    """Write the switch into the workspace's settings (a new dict), in the session; nothing is committed."""
    workspace = db.query(Workspace).filter(Workspace.id == as_uuid(workspace_id)).first()
    if workspace is None:
        raise LimitChangeRefused(NO_WORKSPACE)
    workspace.settings = model_limit.with_limit(workspace.settings, limited)
    flag_modified(workspace, "settings")


class MoveRefused(LimitChangeRefused):
    """The model-config save refused to move one agent. ``reason`` is the save's own sentence."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def move_agent(db: Session, workspace_id: Any, agent: Any, provider: str, model_id: str) -> AgentOnModel:
    """Move ``agent`` to (provider, model id) through the model-config save's own checks
    (``checked_model_config``), in the session; nothing is committed. Refused: ``MoveRefused``, which names
    the agent and gives the save's reason. The one mover: the limit's confirm, "Move them too" and the fix
    for an agent that cannot run (PRD-287 US-403, US-405) all move an agent here."""
    from api.agent_model_config import checked_model_config

    body = {**(agent.model_config or {}), CONFIG_PROVIDER: provider, CONFIG_MODEL_ID: model_id}
    try:
        stored = checked_model_config(db, workspace_id, agent, body)
    except HTTPException as exc:
        raise MoveRefused(MOVE_FAILED.format(name=agent.name, model=model_id, reason=exc.detail),
                          reason=str(exc.detail)) from exc
    agent.model_config = stored
    flag_modified(agent, "model_config")
    return AgentOnModel(agent_id=agent.id, name=agent.name, provider=stored[CONFIG_PROVIDER],
                        model_id=stored[CONFIG_MODEL_ID])


def _move(db: Session, workspace_id: Any, agent: Any, default: DefaultModel) -> AgentOnModel:
    """Move ``agent`` to the default (``move_agent``); refused, say which and why."""
    return move_agent(db, workspace_id, agent, default.provider, default.model_id)


def _moves(db: Session, workspace_id: Any, plan: Plan, move_agents: bool) -> Tuple[AgentOnModel, ...]:
    if not (move_agents and plan.agents):
        return ()
    if not plan.preview.move_offered:
        raise LimitChangeRefused(plan.preview.no_move_reason)
    return tuple(_move(db, workspace_id, agent, plan.preview.default) for agent in plan.agents)


def carry_out(db: Session, workspace_id: Any, plan: Plan, move_agents: bool,
              change: Callable[[Session], None]) -> Tuple[AgentOnModel, ...]:
    """The confirm: make ``change`` in the session, move the agents ``plan`` names when asked, and commit
    once. Any refusal or error rolls everything back: nothing changes. Clears the call check's memory of
    this workspace after the commit. Returns the agents moved, on their new model."""
    try:
        change(db)
        moved = _moves(db, workspace_id, plan, move_agents)
        db.commit()
    except LimitChangeRefused as exc:
        db.rollback()
        raise LimitChangeRefused(NOTHING_CHANGED.format(reason=exc)) from exc
    except Exception:
        logger.exception("Changing the model limit of workspace %s failed; nothing was changed", workspace_id)
        db.rollback()
        raise
    model_limit_call.forget(workspace_id)
    logger.info("Model limit of workspace %s changed; %d agent(s) moved to the default", workspace_id, len(moved))
    return moved


__all__ = [
    "AgentOnModel", "DefaultModel", "LimitChangeRefused", "MOVE_FAILED", "MoveRefused", "NOTHING_CHANGED",
    "NO_MOVE", "Plan", "StopPreview", "agent_route", "carry_out", "move_agent", "plan_for", "plan_removal",
    "plan_switch", "set_switch", "stopping_agents",
]
