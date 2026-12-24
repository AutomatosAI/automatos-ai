"""Spoken turns answer on a fast model (``SPOKEN_MODE_MODEL``); typed turns keep the agent's own.

28 Oct 2026: a spoken quick ask (``POST /api/chat`` with ``spokenMode``) took 26-32 s a turn on
Auto's own model, claude-opus-5-5. The 11 Oct benchmark scored claude-haiku-5-5 the same (51/65)
at about 3% of the cost, and a person waiting on a spoken answer hears every second of the wait.

``StreamingChatService._stream_response_with_agent_scoped`` is wrapped. On a spoken turn (Auto
Live's too) the agent the turn activates answers on the spoken model: its first call, every tool
round and any retry. Only the model changes. The agent's persona, tools, memory, prompt and locale
line are the turn's as before. Every call is booked, and its credits charged, on the model that
answered it, because the manager that makes the call names that model. The agent the factory
holds is never changed: the turn gets a copy.

The spoken model is reached by the factory's own rules for the agent's model: the provider/model
correction, the orchestrator seat's model policy (both spoken surfaces are Auto's), and the key
that pays (the workspace's own key first; its own keys only when its credits can't pay for the
platform's). The turn stays on the agent's own model, and says why once at info, when the setting
is empty, when the agent runs on it already, when the policy blocks it, when no key for its
provider is open to the workspace (a BYO-key-only provider in this edition, or no key at all), or
when the agent runs on the workspace's own key and the spoken model would run on the platform's.

``SPOKEN_MODE_PROVIDER=own_server`` (PRD-285 US-202) sends spoken turns to your own model server,
on ``SPOKEN_MODE_MODEL`` as the server names it. The model must be a row on the server that
serves the turn (the workspace's own server when it saved one, else the install's): without one
the turn stays on the agent's own model, said once at info.

A lean turn's request may name its model instead, from the agent's allow-list
(``consumers.chatbot.lean_request``). It moves the same way, held to the agent's policy (not
Auto's seat), and stays on the agent's own model for the same reasons, said once at info.

PRD-300: a turn sent from the Dashboards page to Auto by an owner or admin answers on the workspace's model for
dashboards, when one is stored (``api.chat_dashboards_model``). It moves the same way, held to Auto's seat
(the same approval rules as Auto's model), keeping Auto's thinking level as a requested model does, and stays
on Auto's model for the same reasons, said once at info. A lean request's model, then the spoken model on a
spoken turn, come first.

PRD-293 US-204: the spoken model's thinking level is Off, always, and its output budget is the
agent's own, never the one Auto's level enlarged. A requested model keeps the agent's level, its
budget derived for that model.

Every turn logs the model it answers on: the id, never the person's words.
"""
from __future__ import annotations

import dataclasses
import functools
import logging
from contextlib import aclosing
from typing import Any, AsyncGenerator, Callable, Optional

from config import config
from core.llm.request_scope import QUICK_ASK, set_spoken_turn, spoken_turn
from core.monitoring import turn_clock

logger = logging.getLogger(__name__)

TURN_MODEL_LOG = "[chat] turn model=%s spoken=%s"
STAYS_LOG = "[%s] %s not used (%s): the turn answers on the agent's model %s"
# The spoken model is held to Auto's seat: the quick ask and Auto Live both talk to Auto.
ORCHESTRATOR_SEAT = True
# The label a spoken turn's move is logged under; a spoken turn never waits on thinking.
SPOKEN_LABEL = "spoken"
# PRD-300: the label a turn's move onto the model for dashboards is logged under; it answers in Auto's seat.
DASHBOARDS_LABEL = "dashboards"

Stream = Callable[..., AsyncGenerator[Any, None]]


@dataclasses.dataclass(frozen=True)
class SpokenModel:
    """Where a spoken turn's calls go: a provider and the provider's own id for the model."""

    provider: str
    model: str


def spoken_model() -> Optional[SpokenModel]:
    """The configured spoken model, or None when the setting is off (an empty model or provider)."""
    model = (config.SPOKEN_MODE_MODEL or "").strip()
    provider = (config.SPOKEN_MODE_PROVIDER or "").strip().lower()
    return SpokenModel(provider=provider, model=model) if model and provider else None


def model_of(runtime: Any) -> Optional[str]:
    """The model an agent runtime's calls go to."""
    return getattr(getattr(getattr(runtime, "llm_manager", None), "config", None), "model", None)


async def spoken_turn_runtime(factory: Any, runtime: Any, workspace_id: Any) -> Any:
    """``runtime`` on the spoken model, for one spoken turn: a copy whose manager calls and books
    that model on the key that pays for it. ``runtime`` itself when the turn can't use it (off,
    already on it, or the reason logged once at info)."""
    return await runtime_on(factory, runtime, workspace_id, spoken_model(),
                            orchestrator_seat=ORCHESTRATOR_SEAT, label=SPOKEN_LABEL)


async def runtime_on(factory: Any, runtime: Any, workspace_id: Any, wanted: Any, *,
                     orchestrator_seat: bool, label: str) -> Any:
    """``runtime`` on ``wanted`` (a provider and model) for one turn, by the factory's rules and
    the model policy for ``orchestrator_seat``; ``runtime`` itself when there is none, it runs
    on it already, or the reason it can't is logged once at info under ``label``."""
    if wanted is None:
        return runtime
    provider, model = factory._resolve_provider_for_model(wanted.provider, wanted.model)
    agent_model = model_of(runtime)
    if model == agent_model:
        return runtime
    workspace = factory._effective_workspace(workspace_id, runtime)
    reason = (_policy_refusal(factory, workspace, provider, model, orchestrator_seat)
              or _row_refusal(factory, workspace, provider, model))
    resolved = None if reason else await _spoken_key(factory, runtime, provider, workspace)
    reason = reason or _key_refusal(runtime, provider, resolved)
    if reason:
        logger.info(STAYS_LOG, label, model, reason, agent_model)
        return runtime
    manager = await _turn_manager(factory, runtime, provider, model, resolved, workspace,
                                  keeps_level=label != SPOKEN_LABEL)
    return dataclasses.replace(runtime, llm_manager=manager, is_byok=resolved.is_byok,
                               resolved_provider=resolved.provider or provider)


def _policy_refusal(factory: Any, workspace: Any, provider: str, model: str, orchestrator_seat: bool) -> Optional[str]:
    """Why the model may not answer in this workspace, or None when it may."""
    from core.llm.model_policy import check_model_for_agent
    from core.llm.providers import enum_for

    if enum_for(provider) is None:
        return f"{provider} has no chat client"
    allowed, reason = check_model_for_agent(
        factory.db_session, workspace, model, orchestrator_seat=orchestrator_seat, provider=provider,
    )
    return None if allowed else reason


def _row_refusal(factory: Any, workspace: Any, provider: str, model: str) -> Optional[str]:
    """Why a model on your own model server can't answer here: it has no row on the server that
    serves this workspace (its own server when it saved one, else the install's), PRD-285 US-202.
    A call for it would be refused (``own_server_models.refuse_a_model_not_added``), so the turn
    stays on the agent's model instead. A row that cannot be read (a database error) is logged and
    counts as no row: the turn stays on the agent's model. None for any other provider."""
    from core.llm import own_server_models as own
    from core.llm.model_size import is_own_server

    if not is_own_server(provider):
        return None
    try:
        row = own.own_server_row(factory.db_session, model, workspace)
    except Exception:  # logged; the turn keeps the agent's model
        logger.exception("[spoken] the own model server row for %s could not be read", model)
        row = None
    if row is None:
        return f"{model} is not on the model server that serves this workspace"
    return None


async def _spoken_key(factory: Any, runtime: Any, provider: str, workspace: Any) -> Any:
    """The key that pays for the spoken model's calls, by the factory's own rule (PRD-265: the
    workspace's own keys only when its credits can't pay for the platform's)."""
    own_keys_only = factory._platform_unfunded(workspace) is not None
    return await factory._resolve_api_key(
        provider, runtime.metadata.name, workspace_id=workspace, own_keys_only=own_keys_only,
    )


def _key_refusal(runtime: Any, provider: str, resolved: Any) -> Optional[str]:
    """Why the key found can't carry the turn, or None when it can."""
    from core.llm.key_resolver import carries_calls

    if not carries_calls(resolved):  # a key, or the pod's own role (PRD-278 US-103)
        return f"no {provider} key is open to this workspace"
    if runtime.is_byok and not resolved.is_byok:
        return "the agent runs on the workspace's own key"
    return None


async def _turn_manager(factory: Any, runtime: Any, provider: str, model: str, resolved: Any, workspace: Any,
                        *, keeps_level: bool) -> Any:
    """The turn model's manager: the agent's settings and its own output budget (saved before any
    thinking level enlarged it), capped by the turn model's own ceiling, on the resolved key, booked
    to the agent and the workspace. PRD-293 US-204: a spoken turn's level is Off, always: a spoken
    answer never waits on thinking. A requested model (``keeps_level``) keeps the agent's level, its
    budget derived for that model (``with_thinking_level_async``, off the event loop)."""
    from core.llm import LLMConfig, LLMManager
    from core.llm.key_resolver import is_workload_identity
    from core.llm.providers import enum_for, workload_identity_region
    from core.llm.reasoning_request import level_off_tokens, with_thinking_level_async

    agent = runtime.llm_manager.config
    ceiling = factory._model_ceiling(model, provider, workspace)  # PRD-285 §5.4: the row for its server
    llm_config = LLMConfig(
        provider=enum_for(provider), model=model,
        base_url=workload_identity_region(provider, resolved.base_url, on_role=is_workload_identity(resolved)),  # PRD-278 US-105
        temperature=agent.temperature,
        max_tokens=factory._output_budget(level_off_tokens(agent), ceiling), output_ceiling=ceiling,
        api_key=resolved.api_key, top_p=agent.top_p, frequency_penalty=agent.frequency_penalty,
        presence_penalty=agent.presence_penalty, stop=agent.stop, timeout=agent.timeout,
        workload_identity=is_workload_identity(resolved),
    )
    if keeps_level:
        llm_config = await with_thinking_level_async(llm_config, getattr(agent, "reasoning_effort", None))
    return LLMManager(config=llm_config, workspace_id=workspace, agent_id=runtime.agent_id,
                      is_byok=resolved.is_byok)


class TurnAgents:
    """The turn's agent factory: everything is the service's own factory's, except that the agent
    it activates answers on the turn's model (a lean request's model, else the spoken model on a
    spoken turn, else the model for dashboards on a turn that names one), and says which."""

    def __init__(self, factory: Any, *, spoken: bool, requested: Any = None, dashboards: Any = None) -> None:
        self._factory = factory
        self._spoken = spoken
        self._requested = requested
        self._dashboards = dashboards

    def __getattr__(self, name: str) -> Any:
        return getattr(self._factory, name)

    async def activate_agent(self, agent_id: int, **kwargs: Any) -> Any:
        runtime = await self._factory.activate_agent(agent_id, **kwargs)
        turn_clock.mark(turn_clock.MARK_AGENT)
        if runtime is None:
            return None
        if self._requested is not None:
            runtime = await self._on_the_requested_model(runtime, kwargs.get("workspace_id"))
        elif self._spoken:
            runtime = await self._on_the_spoken_model(runtime, kwargs.get("workspace_id"))
        elif self._dashboards is not None:
            runtime = await self._on_the_dashboards_model(runtime, kwargs.get("workspace_id"))
        turn_clock.mark(turn_clock.MARK_TURN_MODEL)
        logger.info(TURN_MODEL_LOG, model_of(runtime), str(self._spoken).lower())
        return runtime

    async def _on_the_requested_model(self, runtime: Any, workspace_id: Any) -> Any:
        try:
            return await runtime_on(self._factory, runtime, workspace_id, self._requested,
                                    orchestrator_seat=False, label="requested")
        except Exception:  # a lookup that failed keeps the turn on the agent's own model
            logger.exception("[requested] the requested model could not be set up; the turn answers on %s",
                             model_of(runtime))
            return runtime

    async def _on_the_dashboards_model(self, runtime: Any, workspace_id: Any) -> Any:
        try:
            return await runtime_on(self._factory, runtime, workspace_id, self._dashboards,
                                    orchestrator_seat=ORCHESTRATOR_SEAT, label=DASHBOARDS_LABEL)
        except Exception:  # a lookup that failed keeps the turn on the agent's own model
            logger.exception("[dashboards] the model for dashboards could not be set up; the turn answers on %s",
                             model_of(runtime))
            return runtime

    async def _on_the_spoken_model(self, runtime: Any, workspace_id: Any) -> Any:
        try:
            return await spoken_turn_runtime(self._factory, runtime, workspace_id)
        except Exception:  # a lookup that failed keeps the turn on the agent's own model
            logger.exception("[spoken] the spoken model could not be set up; the turn answers on %s",
                             model_of(runtime))
            return runtime


def answers_on_the_turns_model(turn: Stream) -> Stream:
    """Wrap ``StreamingChatService._stream_response_with_agent_scoped``: the agent the turn
    activates answers on the turn's model, the spoken model on a spoken turn. The service is
    built for one turn; its own factory is put back when the turn ends. A service built
    without a factory runs its turn as it is. Every turn also says which spoken surface its
    model calls answer (``core.llm.request_scope``): a quick ask, the surface it was started
    in (Auto Live), or none on a turn that is read; what was there before is put back."""
    @functools.wraps(turn)
    async def wrapped(chat: Any, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        factory = getattr(chat, "agent_factory", None)
        before = set_spoken_turn((spoken_turn() or QUICK_ASK) if kwargs.get("spoken_mode") else "")
        if factory is not None:
            chat.agent_factory = TurnAgents(factory, spoken=bool(kwargs.get("spoken_mode")),
                                            requested=_requested_model(chat),
                                            dashboards=getattr(chat, "_dashboards_model", None))
        try:
            async with aclosing(turn(chat, *args, **kwargs)) as chunks:
                async for chunk in chunks:
                    yield chunk
        finally:
            set_spoken_turn(before)
            if factory is not None:
                chat.agent_factory = factory
    return wrapped


def _requested_model(chat: Any) -> Any:
    """A lean turn's requested model (consumers.chatbot.lean_request); None on any other turn."""
    if getattr(chat, "_lean_actions", None) is None:
        return None
    return getattr(getattr(chat, "_lean_request", None), "model", None)


__all__ = [
    "DASHBOARDS_LABEL", "SpokenModel", "TurnAgents", "answers_on_the_turns_model", "model_of", "runtime_on", "spoken_model",
    "spoken_turn_runtime",
]
