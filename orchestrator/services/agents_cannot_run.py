"""Which of a workspace's agents cannot run, and why (PRD-287 §4.7, US-405; R6, R15).

Worked out, not stored, as "Needs connecting" is in PRD-286. An agent **cannot run** when it is not a
session agent and one of these holds, each with a stable code and the sentence the saves and the call
checks already use:

1. ``not_callable``: its model's provider cannot be called and no fallback serves it (``model_fallback``);
   the sentence is the saves' (``model_choice.refusal_sentence``: the no-key sentence where a key of the
   workspace's own would open it, else the access answer's own);
2. ``key_refused``: the key that would serve it was refused, where the edition bills (D26); the access
   answer's sentence, which names the key (``core.llm.refused_key``);
3. ``retired``: its model is retired, or its provider refused it for good
   (``model_refusals.unavailable_sentence``, the chat routing's own words);
4. ``outside_limit``: the owner's limit is on and its model is outside it, judged as a call is
   (``model_limit.allowed_routes``, the limit's sentence).

An agent with no model of its own runs on the install's default, as the factory gives it. One that runs
by the fallback can run: it is not listed, and ``served_by`` / ``running_through`` say which provider
serves it and why (R6).

What it reads, each once: the workspace's agents, the access answer, the limit (its switch, and its list
while on), and the retired rows among the models those agents name, in one query. Nothing per agent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy import or_
from sqlalchemy.orm import Session

from core.cli_runtime import is_cli_agent
from core.llm import new_agent_model
from core.llm.model_refusals import refusal_stamped, remembers_refusals, unavailable_sentence
from core.llm.own_server_models import as_uuid
from core.models import Agent
from core.models.core import LLMModel
from services import model_limit, provider_access
from services.model_choice import Reason, current_route, refusal_sentence
from services.model_fallback import CallState, call_state
from services.orchestrator_auto_agent import is_workspace_auto

REASON_NOT_CALLABLE = "not_callable"
REASON_KEY_REFUSED = provider_access.REASON_KEY_REFUSED
REASON_RETIRED = "retired"
REASON_OUTSIDE_LIMIT = model_limit.REASON_OUTSIDE_LIMIT
REASONS: Tuple[str, ...] = (REASON_NOT_CALLABLE, REASON_KEY_REFUSED, REASON_RETIRED, REASON_OUTSIDE_LIMIT)
# "Its model is not callable" (R15): the two reasons a key can open.
NOT_CALLABLE_REASONS = frozenset({REASON_NOT_CALLABLE, REASON_KEY_REFUSED})
# The catalogue state of a retired model (PRD-239 S5).
RETIRED_STATUS = "deprecated"


@dataclass(frozen=True)
class AgentModel:
    """An agent of the workspace, by its name, and the route it runs on."""

    agent_id: int
    name: str
    is_auto: bool
    provider: str
    model_id: str


@dataclass(frozen=True)
class RouteModel:
    """A model by its route, as ``model_choice.refusal_sentence`` reads one."""

    serving_provider: str
    model_id: str


@dataclass(frozen=True)
class AgentRunState:
    """One agent: why it cannot run (None: it can), and the fallback serving it, if one does (R6)."""

    agent: AgentModel
    reason: Optional[Reason] = None
    served_by: Optional[str] = None
    running_through: Optional[str] = None

    @property
    def cannot_run(self) -> bool:
        return self.reason is not None


@dataclass(frozen=True)
class WorkspaceRead:
    """What the judgement reads once for the workspace."""

    access: Mapping[str, provider_access.ProviderAccess]
    limited: bool
    allowed: Optional[FrozenSet[model_limit.Route]]   # the routes the limit lets a call take; None: off
    retired: FrozenSet[model_limit.Route]


def workspace_agents(db: Session, workspace_id: Any) -> List[Tuple[Any, AgentModel]]:
    """The workspace's agents that run on a model (never a session agent), by name, in one query; each with
    the route it runs on (its own model, else the install's default, read once)."""
    workspace = as_uuid(workspace_id)
    if workspace is None:
        return []
    rows = db.query(Agent).filter(Agent.workspace_id == workspace).order_by(Agent.name, Agent.id).all()
    rows = [agent for agent in rows if not is_cli_agent(agent.configuration)]
    default = new_agent_model.default_route() if any(not _own_route(agent)[1] for agent in rows) else None
    return [(agent, _named(agent, default)) for agent in rows]


def _own_route(agent: Any) -> model_limit.Route:
    provider, model_id = current_route(getattr(agent, "model_config", None))
    return provider or "", model_id or ""


def _named(agent: Any, default: Optional[Tuple[str, str]]) -> AgentModel:
    provider, model_id = _own_route(agent)
    if not model_id and default is not None:
        provider, model_id = default
    slug, name = model_limit.route_of(provider, model_id)
    return AgentModel(agent_id=agent.id, name=agent.name, is_auto=is_workspace_auto(agent), provider=slug,
                      model_id=name)


def retired_routes(db: Session, workspace_id: Any, routes: Sequence[model_limit.Route]) -> FrozenSet[model_limit.Route]:
    """Those of ``routes`` whose catalogue row is retired, in one query over the install's rows and the
    workspace's own. Never on a provider whose refusals are not remembered (``remembers_refusals``)."""
    wanted = {route for route in routes if route[1] and remembers_refusals(route[0])}
    if not wanted:
        return frozenset()
    rows = (
        db.query(LLMModel.serving_provider, LLMModel.model_id)
        .filter(LLMModel.serving_provider.in_(sorted({p for p, _m in wanted})),
                LLMModel.model_id.in_(sorted({m for _p, m in wanted})),
                LLMModel.status == RETIRED_STATUS,
                or_(LLMModel.workspace_id.is_(None), LLMModel.workspace_id == as_uuid(workspace_id)))
        .all()
    )
    return frozenset((row.serving_provider, row.model_id) for row in rows) & frozenset(wanted)


def read_workspace(db: Session, workspace_id: Any, agents: Sequence[Tuple[Any, AgentModel]]) -> WorkspaceRead:
    """The access answer, the limit and the retired routes the agents name, each read once."""
    limited = model_limit.is_limited(db, workspace_id)
    allowed = model_limit.allowed_routes(model_limit.listed_routes(db, workspace_id)) if limited else None
    routes = [(named.provider, named.model_id) for _agent, named in agents]
    return WorkspaceRead(access=provider_access.workspace_provider_access(db, workspace_id), limited=limited,
                         allowed=allowed, retired=retired_routes(db, workspace_id, routes))


def _not_served(named: AgentModel, state: CallState) -> Reason:
    """Why a call on the agent's model finds no provider: its refused key (D26), else the saves' sentence."""
    access = state.access
    if access is not None and access.reason == REASON_KEY_REFUSED:
        return Reason(code=REASON_KEY_REFUSED, message=access.message)
    return Reason(code=REASON_NOT_CALLABLE,
                  message=refusal_sentence(RouteModel(named.provider, named.model_id), access))


def _reason(agent: Any, named: AgentModel, read: WorkspaceRead, state: CallState) -> Optional[Reason]:
    """The first of the four reasons that holds for the agent, or None when it can run."""
    if not state.served:
        return _not_served(named, state)
    route = (named.provider, named.model_id)
    if route in read.retired or refusal_stamped(getattr(agent, "model_config", None)):
        return Reason(code=REASON_RETIRED, message=unavailable_sentence(named.name, named.model_id))
    if read.allowed is not None and not model_limit.allows(read.allowed, *route):
        return Reason(code=REASON_OUTSIDE_LIMIT,
                      message=model_limit.outside_limit_sentence(named.provider, named.model_id))
    return None


def run_state(agent: Any, named: AgentModel, read: WorkspaceRead) -> AgentRunState:
    """One agent judged from what was read once."""
    state = call_state(named.provider, named.model_id, read.access)
    return AgentRunState(agent=named, reason=_reason(agent, named, read, state), served_by=state.served_by,
                         running_through=state.running_through)


def judge_agents(db: Session, workspace_id: Any) -> Tuple[WorkspaceRead, List[AgentRunState]]:
    """Every agent of the workspace that runs on a model, judged; with what was read for it."""
    agents = workspace_agents(db, workspace_id)
    read = read_workspace(db, workspace_id, agents)
    return read, [run_state(agent, named, read) for agent, named in agents]


__all__ = [
    "NOT_CALLABLE_REASONS", "REASONS", "REASON_KEY_REFUSED", "REASON_NOT_CALLABLE", "REASON_OUTSIDE_LIMIT",
    "REASON_RETIRED", "RETIRED_STATUS", "AgentModel", "AgentRunState", "RouteModel", "WorkspaceRead",
    "judge_agents", "read_workspace", "retired_routes", "run_state", "workspace_agents",
]
