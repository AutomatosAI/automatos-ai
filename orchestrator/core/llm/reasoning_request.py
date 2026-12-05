"""PRD-293 US-204: Auto's thinking level, sent to the model in the shape its provider asks for.

Auto's dial (Settings → Auto, ``thinking_level``: off, low, medium or high) is saved on the workspace's
Auto row (``services.orchestrator_auto_agent``). Agent activation puts it on Auto's config as
``LLMConfig.reasoning_effort`` (``with_thinking_level``), for Auto only: no other agent has a dial
(PRD-293 D26). Off is the default (D23).

* ``effort_for`` is the one rule for whether a call carries it: never when the level is off or unset,
  and never unless the catalogue (``llm_models.supports_reasoning``, the fact the model listing shows)
  marks this provider's model as reasoning. A stored ``minimal`` is read as ``low``. A failover clone
  of the config (``dataclasses.replace``) keeps the level, and the rule is asked again for the model it
  calls. The catalogue's answer is cached in this process for ``CACHE_SECONDS``; a miss is one indexed
  read, made where a client builds its request (in the call's thread).
* ``request_fragment`` is what a Chat Completions request carries:

  - OpenRouter: ``reasoning: {"effort": ...}`` in the request body (OpenRouter's unified parameter,
    sent through the SDK's ``extra_body``);
  - OpenAI, Azure and your own model server: ``reasoning_effort`` at the top of the body. OpenAI and
    Azure then send the request a reasoning model takes (``asks_reasoning_model``: no sampling
    parameters, the budget as ``max_completion_tokens``);
  - Google, Grok, HuggingFace, DeepSeek and NVIDIA: nothing. Anthropic and Bedrock build their own
    request (their clients) from ``effort_for``.

* A 400 whose answer names the parameter is asked once more without it (``create_without_refused``),
  logged at warning: a model that will not think never fails Auto's turn for that reason.
* The output budget is enlarged once, when the level reaches the model (``thinking_budget``): by the
  catalogue's own thinking allowance (``output_budget.with_thinking``) for a model it already treats as
  thinking, else by the same ratio, capped by the model's own maximum. A config that already carries a
  level is not enlarged again.
"""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import replace
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from cachetools import TTLCache

from config import config as platform_config
from core.llm import budget_snapshot, output_budget
from core.llm import providers as registry
from core.llm.clients.base import LLMConfig, LLMProvider

logger = logging.getLogger(__name__)

OFF = "off"
# The dial's levels, in order (Settings → Auto and the save route's vocabulary).
THINKING_LEVELS = (OFF, "low", "medium", "high")
# The effort each stored level asks for; ``minimal`` was offered before the dial reached a model.
_EFFORTS: Mapping[str, str] = {"minimal": "low", "low": "low", "medium": "medium", "high": "high"}

REASONING_EFFORT = "reasoning_effort"
EXTRA_BODY = "extra_body"
OPENROUTER_REASONING = "reasoning"
EFFORT = "effort"
# The word a provider's refusal of either parameter names.
REFUSAL_WORD = "reasoning"
HTTP_BAD_REQUEST = 400
SAID_CHARS = 200

# The routes ``request_fragment`` serves, and the two of them whose reasoning models take no sampling.
_TOP_LEVEL_ROUTES = frozenset({LLMProvider.OPENAI, LLMProvider.AZURE, LLMProvider.OWN_SERVER})
_REASONING_MODEL_ROUTES = frozenset({LLMProvider.OPENAI, LLMProvider.AZURE})
_FRAGMENT_ROUTES = _TOP_LEVEL_ROUTES | {LLMProvider.OPENROUTER}

CACHE_SECONDS = 60
CACHE_ENTRIES = 512
_cache: TTLCache = TTLCache(maxsize=CACHE_ENTRIES, ttl=CACHE_SECONDS)
_cache_lock = threading.Lock()

CatalogueKey = Tuple[str, str, Optional[str]]


# ── the level ────────────────────────────────────────────────────────────────


def level_effort(level: Any) -> Optional[str]:
    """The effort a stored level asks for (``low``, ``medium`` or ``high``); None for off, unset or a
    word the dial does not offer."""
    return _EFFORTS.get(str(level or "").strip().lower())


def effort_for(config: LLMConfig) -> Optional[str]:
    """The effort this call sends: None when the config's level is off or unset, or when the catalogue
    does not mark this provider's model ``supports_reasoning is True``; else ``low``, ``medium`` or
    ``high``. The catalogue is asked only for a level that is on."""
    effort = level_effort(getattr(config, "reasoning_effort", None))
    if effort is None or not catalogue_marks_reasoning(config):
        return None
    return effort


def with_thinking_level(config: LLMConfig, level: Any) -> LLMConfig:
    """A NEW config carrying ``level`` as its ``reasoning_effort``, its output budget enlarged once
    when the level reaches the model (``thinking_budget``). Off or unset leaves the config as it is; a
    config that already carries a level is returned as it is, so the budget is never enlarged twice."""
    effort = level_effort(level)
    if effort is None or getattr(config, "reasoning_effort", None):
        return config
    leveled = replace(config, reasoning_effort=effort)
    if effort_for(leveled) is None:
        return leveled
    return replace(leveled, max_tokens=thinking_budget(leveled))


def thinking_budget(config: LLMConfig) -> int:
    """``config.max_tokens`` with room for the thinking: the catalogue's allowance for a model it
    already treats as thinking (``output_budget.with_thinking``, applied once), else the same ratio
    (``LLM_THINKING_ALLOWANCE_RATIO``); capped by the model's own maximum when known."""
    budget = config.max_tokens
    if budget_snapshot.model_facts(config.model).thinks:
        enlarged = output_budget.with_thinking(budget, config.model)
    else:
        enlarged = budget + int(budget * platform_config.LLM_THINKING_ALLOWANCE_RATIO)
    ceiling = config.output_ceiling
    return min(enlarged, ceiling) if ceiling else enlarged


# ── the catalogue ────────────────────────────────────────────────────────────


def _owner(value: Any) -> Optional[uuid.UUID]:
    """The workspace whose own rows a call may also read (``LLMConfig.endpoint_owner``), or None."""
    if not value:
        return None
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except ValueError:
        return None


def catalogue_marks_reasoning(config: Any) -> bool:
    """Does the catalogue mark the config's model on its provider as reasoning? The install's rows,
    and the rows of the workspace whose own address the call goes to (``endpoint_owner``). Cached for
    ``CACHE_SECONDS``; a read that fails is logged and answers no, uncached."""
    slug = registry.normalize_slug(getattr(getattr(config, "provider", None), "value", None))
    model = getattr(config, "model", None)
    if not slug or not model:
        return False
    owner = _owner(getattr(config, "endpoint_owner", None))
    key: CatalogueKey = (slug, model, str(owner) if owner else None)
    with _cache_lock:
        known = _cache.get(key)
    if known is not None:
        return known
    marked = _read_mark(slug, model, owner)
    if marked is None:
        return False
    with _cache_lock:
        _cache[key] = marked
    return marked


def _read_mark(slug: str, model: str, owner: Optional[uuid.UUID]) -> Optional[bool]:
    """One read: a row for ``model`` on ``slug`` marked as reasoning. None when the read failed."""
    from sqlalchemy import or_

    from core.database.database import SessionLocal
    from core.models.core import LLMModel

    rows = LLMModel.workspace_id.is_(None)
    if owner is not None:
        rows = or_(rows, LLMModel.workspace_id == owner)
    db = SessionLocal()
    try:
        found = (db.query(LLMModel.id)
                 .filter(LLMModel.serving_provider == slug, LLMModel.model_id == model,
                         LLMModel.supports_reasoning.is_(True), rows)
                 .first())
        return found is not None
    except Exception:  # noqa: BLE001 — logged; the call goes out without the level
        logger.exception("[thinking] could not read whether %s on %s reasons; sent without the thinking level",
                         model, slug)
        return None
    finally:
        db.close()


def forget() -> None:
    """Clear the catalogue's cached answers (a catalogue sync, tests)."""
    with _cache_lock:
        _cache.clear()


# ── the request ──────────────────────────────────────────────────────────────


def request_fragment(config: LLMConfig) -> Dict[str, Any]:
    """What a Chat Completions request to the config's route carries for its level: OpenRouter's
    ``extra_body`` reasoning, ``reasoning_effort`` for OpenAI, Azure and your own model server, and
    nothing for any other route or when ``effort_for`` answers None."""
    provider = getattr(config, "provider", None)
    if provider not in _FRAGMENT_ROUTES:
        return {}
    effort = effort_for(config)
    if effort is None:
        return {}
    if provider == LLMProvider.OPENROUTER:
        return {EXTRA_BODY: {OPENROUTER_REASONING: {EFFORT: effort}}}
    return {REASONING_EFFORT: effort}


def asks_reasoning_model(config: LLMConfig, fragment: Mapping[str, Any]) -> bool:
    """True when ``fragment`` asks OpenAI or Azure to think: the request then takes a reasoning model's
    shape (no sampling parameters, ``max_completion_tokens``)."""
    return bool(fragment) and getattr(config, "provider", None) in _REASONING_MODEL_ROUTES


def merged(kwargs: Mapping[str, Any], fragment: Mapping[str, Any]) -> Dict[str, Any]:
    """NEW request keyword arguments: ``kwargs`` with ``fragment``, its ``extra_body`` merged key by key."""
    out = {**kwargs, **{key: value for key, value in fragment.items() if key != EXTRA_BODY}}
    if EXTRA_BODY in fragment:
        out[EXTRA_BODY] = {**dict(kwargs.get(EXTRA_BODY) or {}), **fragment[EXTRA_BODY]}
    return out


def sends_reasoning(kwargs: Mapping[str, Any]) -> bool:
    """Does the request carry either parameter?"""
    body = kwargs.get(EXTRA_BODY)
    return REASONING_EFFORT in kwargs or (isinstance(body, Mapping) and OPENROUTER_REASONING in body)


def without_reasoning(kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """NEW request keyword arguments with neither parameter; an ``extra_body`` left empty goes too."""
    out = {key: value for key, value in kwargs.items() if key not in (REASONING_EFFORT, EXTRA_BODY)}
    body = kwargs.get(EXTRA_BODY)
    if isinstance(body, Mapping):
        rest = {key: value for key, value in body.items() if key != OPENROUTER_REASONING}
        if rest:
            out[EXTRA_BODY] = rest
    return out


def _said(exc: Exception) -> str:
    """The provider's answer: its body (message, param, code) and the error's own text, lower case."""
    body: Any = getattr(exc, "body", None)
    if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
        body = body["error"]
    parts = [str(value) for value in (body.values() if isinstance(body, Mapping) else [body]) if value]
    return " ".join([*parts, str(exc)]).lower()


def refuses_reasoning(exc: Exception) -> bool:
    """A 400 whose answer names the reasoning parameter; False for any other error."""
    return getattr(exc, "status_code", None) == HTTP_BAD_REQUEST and REFUSAL_WORD in _said(exc)


def create_without_refused(create: Callable[..., Any], kwargs: Mapping[str, Any], model: str) -> Any:
    """``create(**kwargs)``; when the request carried the thinking level and the provider answered a
    400 naming it, asked once more without it, with a warning. Any other error is raised as it was."""
    try:
        return create(**kwargs)
    except Exception as exc:  # noqa: BLE001 — re-raised unless it is the refusal the retry is for
        if not (sends_reasoning(kwargs) and refuses_reasoning(exc)):
            raise
        logger.warning("[thinking] %s refused the thinking level (%s); asked once more without it",
                       model, _said(exc)[:SAID_CHARS])
    return create(**without_reasoning(kwargs))


__all__ = [
    "OFF", "THINKING_LEVELS", "asks_reasoning_model", "catalogue_marks_reasoning", "create_without_refused",
    "effort_for", "forget", "level_effort", "merged", "refuses_reasoning", "request_fragment",
    "sends_reasoning", "thinking_budget", "with_thinking_level", "without_reasoning",
]
