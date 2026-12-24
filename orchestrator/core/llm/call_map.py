"""Where model calls go (PRD-285 US-203, §5.11, D-11).

An agent's own model is chosen on the agent. Eight other callers choose their provider by their own
settings: the orchestrator and system tiers, memory distilling, the decision engine, the spoken
model, the blog cover image, embeddings and rerank. Outside an install lock this list is the only
place a person can see where each of them goes, and whether that is this install's own model
server. ``GET /api/models/where-calls-go`` returns it. Under an install lock (PRD-284, PRD-285 §5.9)
a caller whose route the lock refuses reads "refused", the blog cover image always under a lock on
the install's own model server, and rerank "off".

Each caller is read through its own resolver, never a second copy of its rule:

- the tiers, memory distilling and the decision engine's manager routes build the manager the
  caller builds (``create_llm_manager``), with no call made: its config is where the call would go,
  after ``vendor_fit``'s fit and its no-key move to OpenRouter;
- the decision engine's dials and route (``decisions.engine.route_kind`` / ``route_model``);
- the spoken model (``spoken_model.spoken_model``), the cover image (``caller_routes``), embeddings
  (``embedding_manager.read_embedding_choice``) and rerank (``RerankManager``).

Each entry also names the setting that moves its caller (``setting``, PRD-315 1.4), so the page can
link to the card that changes it; None when only the server's configuration does.

It names providers and models only: never a key, never an address's path, nothing from a
workspace's own keys. The install's own server is named by scheme, host and port
(``endpoint_check.address_label``). It reads settings and the database: call it off the event loop.
The settings are read once for the whole answer (``settings_snapshot``).
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import config
from core.llm.endpoint_check import address_label
from core.llm.providers import get_spec, normalize_slug
from core.llm.settings_snapshot import settings_snapshot

logger = logging.getLogger(__name__)

OWN_SERVER = "own_server"
COHERE = "cohere"  # rerank's one provider (core/llm/rerank_manager.py)
STATE_ON = "on"
STATE_OFF = "off"
STATE_NOT_SET = "not_set"
STATE_REFUSED = "refused"  # the install's model lock (PRD-284) refuses the caller's model
STATE_UNREADABLE = "unreadable"  # reading the caller failed: logged, the other callers still answer
ORCHESTRATOR_SERVICE = "orchestrator"
SYSTEM_SERVICE = "planner"  # any System LLM service: the tier is what it reads
MEMORY_SERVICE = "memory_integration"
# The purpose of the managers built here (PRD-265 D-3, services/credits/classification.py): overhead.
# They are built only to read where a call would go and never call a model, so they spend nothing.
ROUTE_READ_PURPOSE = "route_read"
# Providers a caller can name that the registry does not hold.
OTHER_PROVIDER_LABELS = {"typesafe": "TypeSafe"}


@dataclasses.dataclass(frozen=True)
class Route:
    """Where one caller's calls go now, and whether it runs."""

    provider: Optional[str]
    model: Optional[str]
    state: str


@dataclasses.dataclass(frozen=True)
class Caller:
    """One caller: its key, the words a person reads, the settings that move it, and its reader.

    ``setting`` is the one setting a person changes to move it, as ``(category, key)`` in the settings
    register; None when no screen changes it, only the server's configuration."""

    key: str
    label: str
    set_by: str
    read: Callable[[], Route]
    setting: Optional[Tuple[str, str]] = None


def _lock_refuses(provider: Optional[str], model: Optional[str]) -> bool:
    """Does the install's model lock (PRD-284, PRD-285 §5.9) refuse ``provider`` and ``model``? Never
    when the install is not locked."""
    from core.llm.model_policy_install import check_install_chat_model

    return not check_install_chat_model(provider, model)[0]


def manager_route(service_name: str, provider: Optional[str] = None, model: Optional[str] = None) -> Route:
    """Where a manager the caller builds sends its calls. Building it makes no call; a tier with
    no provider or model set refuses with ``ValueError``, which is "not set". The install's model
    lock refusing the model (``DisallowedModelError``, itself a ``ValueError``) is "refused", and so
    is a built route the lock refuses: the lock refuses it when the client is built, at the call."""
    from core.llm.manager import create_llm_manager
    from core.llm.model_policy_install import DisallowedModelError

    try:
        built = create_llm_manager(service_name=service_name, provider=provider, model=model,
                                   request_type=ROUTE_READ_PURPOSE).config
    except DisallowedModelError:
        return Route(provider, model, STATE_REFUSED)
    except ValueError:
        return Route(provider, model, STATE_NOT_SET)
    state = STATE_REFUSED if _lock_refuses(built.provider.value, built.model) else STATE_ON
    return Route(built.provider.value, built.model, state)


def _orchestrator() -> Route:
    return manager_route(ORCHESTRATOR_SERVICE)


def _system() -> Route:
    return manager_route(SYSTEM_SERVICE)


def _memory_distilling() -> Route:
    from core.llm.caller_routes import distill_route

    provider, model = distill_route()
    return manager_route(MEMORY_SERVICE, provider, model)


def _decision_route(dials: Any, policy: Any) -> Route:
    from core.llm.decisions import engine
    from core.llm.decisions.llm_adapter import SERVICE_NAME

    kind = engine.route_kind(dials, policy)
    model = engine.route_model(dials, policy)
    if kind == engine.ROUTE_SYSTEM_LLM:
        return manager_route(SERVICE_NAME)
    if kind == engine.ROUTE_MANAGER:
        return manager_route(SERVICE_NAME, dials.provider, model) if model else Route(dials.provider, None, STATE_NOT_SET)
    state = STATE_REFUSED if kind == engine.ROUTE_REFUSED else STATE_ON  # refused: only under a lock
    return Route(dials.provider, model, state)


def _decision_engine() -> Route:
    """The route the engine's dials name; off while every one of its modes is off (the default)."""
    from core.llm.decisions import engine
    from core.llm.model_policy_install import current_install_policy

    dials = engine.get_decision_engine().dials()
    route = _decision_route(dials, current_install_policy())
    return route if dials.any_on else dataclasses.replace(route, state=STATE_OFF)


def _spoken_model() -> Route:
    from consumers.chatbot.spoken_model import spoken_model

    chosen = spoken_model()
    if chosen is None:  # SPOKEN_MODE_PROVIDER or SPOKEN_MODE_MODEL empty: spoken turns keep the agent's model
        return Route(None, None, STATE_OFF)
    # A spoken model the install's lock refuses is never used: spoken turns keep the agent's model.
    state = STATE_REFUSED if _lock_refuses(chosen.provider, chosen.model) else STATE_ON
    return Route(chosen.provider, chosen.model, state)


def _blog_cover() -> Route:
    """Off when its provider makes no images (your own model server); refused under an install lock
    that refuses it, and under a lock on the install's own model server whatever it names: that
    server answers chat, not images, and every other provider is the lock's refusal (PRD-285 §5.9)."""
    from core.llm.caller_routes import cover_image_refusal, cover_image_route
    from core.llm.model_policy_install import current_install_policy
    from core.llm.own_server_lock import locks_to_own_server

    provider, model = cover_image_route()
    if _lock_refuses(provider, model) or locks_to_own_server(current_install_policy()):
        return Route(provider, model, STATE_REFUSED)
    return Route(provider, model, STATE_OFF if cover_image_refusal(provider) else STATE_ON)


def _embeddings() -> Route:
    from core.llm.embedding_manager import read_embedding_choice

    choice = read_embedding_choice()
    if not choice.provider:
        return Route(None, choice.model or None, STATE_NOT_SET)
    return Route(choice.provider, choice.model, STATE_ON if choice.is_set else STATE_OFF)


def _rerank() -> Route:
    from core.llm.rerank_manager import get_rerank_manager

    manager = get_rerank_manager()
    return Route(COHERE, manager.model, STATE_ON if manager.is_available() else STATE_OFF)


CALLERS: tuple = (
    Caller("orchestrator", "Auto's default and the heartbeat", "the orchestrator_llm system settings", _orchestrator,
           ("orchestrator_llm", "model")),
    Caller("system", "Background work: planning, documents and checks",
           "the system_llm system settings", _system, ("system_llm", "model")),
    Caller("memory_distilling", "Memory distilling",
           "memory.distill_provider and memory.distill_model (MEMORY_DISTILL_PROVIDER, MEMORY_DISTILL_MODEL)",
           _memory_distilling, ("memory", "distill_model")),
    Caller("decision_engine", "The decision engine", "the decision_engine system settings", _decision_engine,
           ("decision_engine", "provider")),
    Caller("spoken_model", "Spoken turns", "SPOKEN_MODE_PROVIDER and SPOKEN_MODE_MODEL", _spoken_model),
    Caller("blog_cover_image", "Blog cover images",
           "content_creation.blog_cover_provider and content_creation.blog_cover_model "
           "(BLOG_COVER_PROVIDER, BLOG_COVER_MODEL)", _blog_cover, ("content_creation", "blog_cover_model")),
    Caller("embeddings", "Embeddings, for document search",
           "the embeddings system settings (EMBEDDING_PROVIDER, EMBEDDING_MODEL)", _embeddings,
           ("embeddings", "model")),
    Caller("rerank", "Rerank, for search results",
           "the install's Cohere key (else COHERE_API_KEY) and embeddings.rerank_model", _rerank,
           ("embeddings", "rerank_model")),
)


def provider_label(provider: Optional[str]) -> Optional[str]:
    """The name a person reads for ``provider``: the registry's label, else the provider as named."""
    if not provider:
        return None
    spec = get_spec(provider)
    return spec.label if spec is not None else OTHER_PROVIDER_LABELS.get(provider, provider)


def read_route(caller: Caller) -> Route:
    """``caller``'s route; "unreadable", with no provider or model, when reading it fails (logged),
    so one caller that cannot be read never hides the others."""
    try:
        return caller.read()
    except Exception:
        logger.exception("Reading where the %s caller's model calls go failed", caller.key)
        return Route(None, None, STATE_UNREADABLE)


def setting_of(caller: Caller) -> Optional[Dict[str, str]]:
    """The setting that moves ``caller``, as the page links to it; None when no screen changes it."""
    if caller.setting is None:
        return None
    category, key = caller.setting
    return {"category": category, "key": key}


def caller_entry(caller: Caller) -> Dict[str, Any]:
    """One caller's line: where it goes now, whether that is this install's own server, and what moves it."""
    route = read_route(caller)
    provider = normalize_slug(route.provider) or route.provider
    return {
        "key": caller.key,
        "label": caller.label,
        "provider": provider,
        "provider_label": provider_label(provider),
        "model": route.model,
        "on_own_server": provider == OWN_SERVER,
        "set_by": caller.set_by,
        "setting": setting_of(caller),
        "state": route.state,
    }


def own_server_summary() -> Dict[str, Any]:
    """The install's own server (``OWN_MODEL_BASE_URL``): set or not, and its scheme, host and port.
    The route answers only a caller who may read the install's settings."""
    address = (config.OWN_MODEL_BASE_URL or "").strip()
    return {"configured": bool(address), "host": address_label(address) if address else None}


def where_calls_go() -> Dict[str, Any]:
    """The answer of ``GET /api/models/where-calls-go``: the install's own server, then each caller."""
    with settings_snapshot():
        callers: List[Dict[str, Any]] = [caller_entry(caller) for caller in CALLERS]
    return {"own_server": own_server_summary(), "callers": callers}


__all__ = [
    "CALLERS", "Caller", "Route", "STATE_NOT_SET", "STATE_OFF", "STATE_ON", "STATE_REFUSED", "STATE_UNREADABLE",
    "caller_entry", "manager_route", "own_server_summary", "provider_label", "read_route", "where_calls_go",
]
