"""Which provider would serve a call on a model, and when none would, why (PRD-287 R1, R6, D26).

The agent factory runs a model on its own provider when that provider has a key for the workspace, and
otherwise moves the call to OpenRouter when OpenRouter has one (``AgentFactory._activation_key``). It never
moves a call for a provider the install's role signs for or one whose calls are never rerouted
(``AgentFactory._stays_put``), nor, where the edition bills, one whose own key its provider refused: the
resolver stops that call (D26). R6 names the fallback: "running through OpenRouter (no Anthropic key)".

``call_state`` answers it from the access answer the caller read once (``services.provider_access``), so
nothing here reads the database. A model OpenRouter has no name for (``providers.openrouter_model_id``
gives no ``vendor/model`` id) is not served by it, the rule the owner's limit already judges a call by
(``model_limit.allowed_routes``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from core.llm import providers as registry
from core.llm.no_key import provider_label
from services.model_limit import FALLBACK_PROVIDER, route_of  # the provider a call falls back to (R6)
from services.provider_access import REASON_KEY_REFUSED, REASON_LOCKED, ProviderAccess

# A provider closed for one of these is never served by the fallback: a refused key stops the call where
# the edition bills (D26), and under an install lock only the lock's models run.
NOT_FALLEN_BACK_FROM = frozenset({REASON_KEY_REFUSED, REASON_LOCKED})
# R6's words, built from the providers' labels.
RUNNING_THROUGH = "running through {served_by} (no {provider} key)"


@dataclass(frozen=True)
class CallState:
    """How a call on a model would go for this workspace: served (by its own provider, or by the
    fallback named in ``served_by``), or not, with the access answer of its own provider."""

    provider: str
    served: bool
    served_by: Optional[str] = None            # the fallback that serves it; None on its own provider
    access: Optional[ProviderAccess] = None    # its own provider's answer (None: the registry has none)

    @property
    def running_through(self) -> Optional[str]:
        """R6's words while the fallback serves it, else None."""
        if self.served_by is None:
            return None
        return RUNNING_THROUGH.format(served_by=provider_label(self.served_by),
                                      provider=provider_label(self.provider))


def slug_of(provider: Optional[str]) -> str:
    """The provider as the registry names it, or as given when the registry does not know it."""
    return route_of(provider, None)[0]


def fallback_serves(provider: str, model_id: str, access: Mapping[str, ProviderAccess]) -> bool:
    """Would OpenRouter serve a call on ``model_id`` whose own ``provider`` cannot be called? Only when
    the factory would move it there and OpenRouter can be called with a name for it."""
    own = access.get(provider)
    if provider == FALLBACK_PROVIDER or (own is not None and own.reason in NOT_FALLEN_BACK_FROM):
        return False
    if registry.runs_on_workload_identity(provider) or registry.never_rerouted(provider):
        return False
    if "/" not in registry.openrouter_model_id(provider, model_id or ""):
        return False
    fallback = access.get(FALLBACK_PROVIDER)
    return fallback is not None and fallback.is_callable


def call_state(provider: Optional[str], model_id: Optional[str],
               access: Mapping[str, ProviderAccess]) -> CallState:
    """How a call on (provider, model id) would go, from ``access`` (read once by the caller)."""
    slug = slug_of(provider)
    own = access.get(slug)
    if own is not None and own.is_callable:
        return CallState(provider=slug, served=True, access=own)
    if fallback_serves(slug, model_id or "", access):
        return CallState(provider=slug, served=True, served_by=FALLBACK_PROVIDER, access=own)
    return CallState(provider=slug, served=False, access=own)


__all__ = ["FALLBACK_PROVIDER", "NOT_FALLEN_BACK_FROM", "RUNNING_THROUGH", "CallState", "call_state",
           "fallback_serves", "slug_of"]
