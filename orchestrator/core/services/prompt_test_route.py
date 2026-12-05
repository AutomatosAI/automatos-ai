"""Which model a stored prompt's test run asks (PRD-294 §4.5, D13).

A run asks the model its prompt's call site asks: ``create_llm_manager`` with the contract's service name
and the provider and model that call site passes, read here from the setting the contract names
(``PromptRoute.model_setting``):

* none: the service's own settings (provider and model None, as the call site passes them);
* ``agent.model_config``: the model Auto runs on in the operator's workspace
  (``workspace_default_model.workspace_default_route``). An agent with no model of its own runs on it too, so
  it is the model for ``agent-identity``'s cases, which name no agent;
* ``PLANNER_MODEL``: ``config.PLANNER_MODEL``, as the planner passes it;
* ``MEMORY_DISTILL_MODEL``: ``caller_routes.distill_route``, as memory distilling passes it;
* ``coordination.verifier_model_mapping``: the verifier model for a run with no executor, the fallback
  (``verification._select_verifier_model(None)``): a test case has no executor.

``where_it_goes`` reads, with no model call, the provider and model those arguments reach
(``call_map.manager_route``): what a run records and what its estimate names. An expectation is judged on the
install's default model (D13): ``core.llm.new_agent_model.default_route``, on the orchestrator's service.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from config import config
from core.llm.call_map import STATE_ON, Route, manager_route
from core.services.prompt_contracts import get_contract
from core.services.prompt_contracts.auto_chat import AUTO_CHAT_ROUTE
from core.services.prompt_contracts.reviews_summaries import DISTILL_ROUTE, VERIFIER_SETTING
from core.services.prompt_contracts.routing_missions import PLANNER_ROUTE

JUDGE_SERVICE = "orchestrator"

Pair = Tuple[Optional[str], Optional[str]]
Resolver = Callable[[Session, Any], Pair]


@dataclass(frozen=True)
class CallArgs:
    """What a call site gives ``create_llm_manager``: its service name, and the provider and model it passes
    (None: the service's own settings choose)."""

    service: str
    provider: Optional[str] = None
    model: Optional[str] = None


def _workspace_model(db: Session, workspace_id: Any) -> Pair:
    from services.workspace_default_model import workspace_default_route

    return workspace_default_route(db, workspace_id)


def _planner_model(_db: Session, _workspace_id: Any) -> Pair:
    return None, config.PLANNER_MODEL


def _distill_model(_db: Session, _workspace_id: Any) -> Pair:
    from core.llm.caller_routes import distill_route

    return distill_route()


def _verifier_model(_db: Session, _workspace_id: Any) -> Pair:
    from modules.coordination.verification import _select_verifier_model

    return None, _select_verifier_model(None)


# The model setting a contract names, and how its call site reads it.
RESOLVERS: Mapping[str, Resolver] = MappingProxyType({
    AUTO_CHAT_ROUTE.model_setting: _workspace_model,
    PLANNER_ROUTE.model_setting: _planner_model,
    DISTILL_ROUTE.model_setting: _distill_model,
    VERIFIER_SETTING: _verifier_model,
})


def call_args(slug: str, db: Session, workspace_id: Any) -> CallArgs:
    """The arguments ``slug``'s call site gives ``create_llm_manager``, for a run in ``workspace_id``."""
    route = get_contract(slug).route
    if route.model_setting is None:
        return CallArgs(route.service)
    provider, model = RESOLVERS[route.model_setting](db, workspace_id)
    return CallArgs(route.service, provider or None, model or None)


def judge_args() -> CallArgs:
    """The install's default model, on which an expectation is judged (D13)."""
    from core.llm.new_agent_model import default_route

    provider, model = default_route()
    return CallArgs(JUDGE_SERVICE, provider or None, model or None)


def where_it_goes(args: CallArgs) -> Route:
    """The provider and model ``args`` reach, and whether a call can be made there (``STATE_ON``)."""
    return manager_route(args.service, args.provider, args.model)


def is_usable(route: Route) -> bool:
    return route.state == STATE_ON


__all__ = ["JUDGE_SERVICE", "RESOLVERS", "CallArgs", "call_args", "is_usable", "judge_args", "where_it_goes"]
