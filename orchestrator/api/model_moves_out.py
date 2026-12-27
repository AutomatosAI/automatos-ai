"""The answers of the model moves (PRD-287 US-402, US-403, US-405), shared by the key routes
(``api.user_api_keys``) and the agents' routes (``api.agent_model_moves``), so the screens read one shape
wherever a key is saved (R16). Builders turn the services' frozen dataclasses into these."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, model_serializer

from core.llm.no_key import provider_label
from services.agent_model_fix import Fix
from services.agents_cannot_run import AgentModel, AgentRunState
from services.auto_model_move import AutoMove
from services.key_follow_up import AGENTS_LISTED_MAX, AgentsToMove, KeyFollowUp
from services.model_limit_changes import AgentOnModel


class ReasonOut(BaseModel):
    code: str
    message: str


class AutoMoveOut(BaseModel):
    """What a passing key did to Auto (US-402). ``reason`` says why Auto, which cannot run, did not move."""

    moved: bool
    code: str                       # moved | auto_can_run | no_suggested_model | refused | no_auto | failed
    provider: Optional[str] = None  # where Auto is now (moved, auto_can_run) or the model it was refused
    model_id: Optional[str] = None
    reason: Optional[str] = None
    suggested_provider: Optional[str] = None
    suggested_model_id: Optional[str] = None

    @model_serializer(mode="plain")
    def _serialize(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "moved": self.moved,
            "code": self.code,
            "provider": self.provider,
            "model_id": self.model_id,
            "reason": self.reason,
        }
        if self.suggested_provider is not None and self.suggested_model_id is not None:
            payload["suggested_provider"] = self.suggested_provider
            payload["suggested_model_id"] = self.suggested_model_id
        return payload


class AgentModelOut(BaseModel):
    agent_id: int
    name: str
    provider: str
    provider_label: str
    model_id: str


class AgentNotCallableOut(AgentModelOut):
    is_auto: bool = False
    reason: ReasonOut


class AgentsToMoveOut(BaseModel):
    """The agents whose model still cannot be called after a key (US-403), for "Move them too"."""

    agents: List[AgentNotCallableOut]
    total: int
    more: int                       # how many were not listed (at most ``listed_max`` are)
    listed_max: int = AGENTS_LISTED_MAX
    error: Optional[str] = None     # the list could not be read; the key is saved all the same


class FixOut(BaseModel):
    provider: str
    provider_label: str
    model_id: str
    display_name: str


class AgentCannotRunOut(AgentNotCallableOut):
    fix: Optional[FixOut] = None    # None: no provider can be called, or no model a save would take


class AgentByFallbackOut(AgentModelOut):
    is_auto: bool = False
    served_by: str
    served_by_label: str
    message: str                    # "running through OpenRouter (no Anthropic key)" (R6)


def model_out(named: AgentModel) -> dict:
    return {"agent_id": named.agent_id, "name": named.name, "provider": named.provider,
            "provider_label": provider_label(named.provider), "model_id": named.model_id}


def moved_out(agent: AgentOnModel) -> AgentModelOut:
    return AgentModelOut(agent_id=agent.agent_id, name=agent.name, provider=agent.provider,
                         provider_label=provider_label(agent.provider), model_id=agent.model_id)


def not_callable_out(state: AgentRunState) -> AgentNotCallableOut:
    return AgentNotCallableOut(**model_out(state.agent), is_auto=state.agent.is_auto,
                               reason=ReasonOut(code=state.reason.code, message=state.reason.message))


def fix_out(fix: Optional[Fix]) -> Optional[FixOut]:
    if fix is None:
        return None
    return FixOut(provider=fix.provider, provider_label=fix.provider_label, model_id=fix.model_id,
                  display_name=fix.display_name)


def cannot_run_out(state: AgentRunState, fix: Optional[Fix]) -> AgentCannotRunOut:
    return AgentCannotRunOut(**not_callable_out(state).model_dump(), fix=fix_out(fix))


def by_fallback_out(state: AgentRunState) -> AgentByFallbackOut:
    return AgentByFallbackOut(**model_out(state.agent), is_auto=state.agent.is_auto, served_by=state.served_by,
                              served_by_label=provider_label(state.served_by), message=state.running_through)


def auto_move_out(move: AutoMove) -> AutoMoveOut:
    return AutoMoveOut(
        moved=move.moved,
        code=move.code,
        provider=move.provider,
        model_id=move.model_id,
        reason=move.reason,
        suggested_provider=move.suggested_provider,
        suggested_model_id=move.suggested_model_id,
    )


def agents_to_move_out(offer: AgentsToMove) -> AgentsToMoveOut:
    return AgentsToMoveOut(agents=[not_callable_out(state) for state in offer.agents], total=offer.total,
                           more=offer.more, error=offer.error)


def follow_up_fields(follow_up: Optional[KeyFollowUp]) -> dict:
    """The two fields a key's answer carries (R16): ``auto_move`` and ``agents_to_move``; empty when nothing
    ran (the key did not pass, or keys are kept to the install)."""
    if follow_up is None:
        return {}
    return {"auto_move": auto_move_out(follow_up.auto_move),
            "agents_to_move": agents_to_move_out(follow_up.agents_to_move)}


__all__ = [
    "AgentByFallbackOut", "AgentCannotRunOut", "AgentModelOut", "AgentNotCallableOut", "AgentsToMoveOut",
    "AutoMoveOut", "FixOut", "ReasonOut", "agents_to_move_out", "auto_move_out", "by_fallback_out",
    "cannot_run_out", "fix_out", "follow_up_fields", "model_out", "moved_out", "not_callable_out",
]
