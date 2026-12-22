"""PRD-293 US-204: an agent's thinking level, sent to the model in the shape its provider asks for.

The level (``thinking_level``: off, low, medium or high) is saved on the agent's row
(``core.thinking_level``): Auto's by Settings → Auto, any other agent's by its Model tab (D26 as the owner
amended it on 18 Dec 2026). Agent activation puts it on the agent's config as
``LLMConfig.reasoning_effort`` (``with_thinking_level_async``, off the event loop). Off is the default (D23).

* ``takes_level`` is the one rule for whether a route and model take a level at all: OpenRouter,
  OpenAI, Azure and your own model server for a model the catalogue (``llm_models.supports_reasoning``)
  marks as reasoning; Anthropic and Bedrock for such a model when it is a Claude model the thinking
  patterns know (``reasoning_claude.thinking_mode``); nothing for Google, Grok, HuggingFace, DeepSeek
  or NVIDIA. ``level_reaches`` is the same rule over a catalogue row: the dial is locked from it
  (``takes_thinking_level`` on the catalogue's answer).
* ``effort_for`` is whether this call carries the level: never when it is off or unset, when the route
  and model take none (``takes_level``), or when the route refused it for this model within the last
  few minutes (``reasoning_retry.refusal_remembered``). A stored ``minimal`` is read as ``low``.
* The catalogue's answer is cached in this process for ``CACHE_SECONDS``; a miss is one indexed read,
  made where a client builds its request (in the call's thread). A read that fails is kept for
  ``FAILED_READ_SECONDS`` and logged once while it is kept: the calls in that time go without the level.
* ``request_fragment`` is what a Chat Completions request carries:

  - OpenRouter: ``reasoning: {"effort": ...}`` in the request body (OpenRouter's unified parameter,
    sent through the SDK's ``extra_body``); when the level is explicitly ``off`` on a model the
    catalogue marks as reasoning, it sends ``reasoning: {"effort": "none"}`` so think-by-default
    models actually turn thinking off rather than burning hidden reasoning tokens (issue #2110).
    Unset (``None``) leaves the request unchanged.
  - OpenAI, Azure and your own model server: ``reasoning_effort`` at the top of the body. OpenAI and
    Azure then send the request a reasoning model takes (``asks_reasoning_model``: no sampling
    parameters, the budget as ``max_completion_tokens``).

* A refusal of the level (or of disabling reasoning on a mandatory-reasoning model) is asked once
  more without ``reasoning`` (``create_without_refused``), and remembered in separate scopes so a
  mandatory-reasoning model refusing ``effort: "none"`` never suppresses ``low``/``medium``/``high``.
* The output budget is enlarged once, when the level reaches the model (``thinking_budget``), by the
  route's own rule, and the saved one is kept (``LLMConfig.max_tokens_level_off``): a request that goes
  without the level asks for that. A failover clone, or a turn moved to another model, re-derives its
  budget for the model it lands on (``for_its_model``).
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import replace
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from cachetools import TTLCache

from config import config as platform_config
from core.llm import budget_snapshot, output_budget
from core.llm import providers as registry
from core.llm.clients.anthropic_limits import nonstreaming_max_tokens
from core.llm.clients.base import LLMConfig, LLMProvider, run_blocking
from core.llm.reasoning_claude import THINKING_BUDGETS, thinking_mode
from core.llm.reasoning_retry import (REFUSAL_SCOPE_OFF, REFUSAL_SCOPE_ON, forget_refusals,
                                      is_masked_openrouter_400, refusal_remembered, refuses_thinking,
                                      remember_refusal)
from core.thinking_level import OFF, THINKING_LEVELS

logger = logging.getLogger(__name__)

# The effort each stored level asks for; ``minimal`` was offered before the dial reached a model.
_EFFORTS: Mapping[str, str] = {"minimal": "low", "low": "low", "medium": "medium", "high": "high"}

REASONING_EFFORT = "reasoning_effort"
EXTRA_BODY = "extra_body"
OPENROUTER_REASONING = "reasoning"
EFFORT = "effort"
OPENROUTER_EFFORT_NONE = "none"
SAID_CHARS = 200

# The routes, by catalogue slug: those a Chat Completions fragment serves, and those to Claude.
_OPENROUTER = "openrouter"
_FRAGMENT_SLUGS = frozenset({_OPENROUTER, "openai", "azure", "own_server"})
_CLAUDE_SLUGS = frozenset({"anthropic", "bedrock"})
# The two Chat Completions routes whose reasoning models take no sampling.
_REASONING_MODEL_ROUTES = frozenset({LLMProvider.OPENAI, LLMProvider.AZURE})
_BUDGET_MODE = "budget"

CACHE_SECONDS = 60
CACHE_ENTRIES = 512
# How long a catalogue read that failed is kept (no read, no log, no level), in seconds.
FAILED_READ_SECONDS = 10


def _now() -> float:
    return time.monotonic()


_cache: TTLCache = TTLCache(maxsize=CACHE_ENTRIES, ttl=CACHE_SECONDS)
_failed: TTLCache = TTLCache(maxsize=CACHE_ENTRIES, ttl=FAILED_READ_SECONDS, timer=lambda: _now())
_cache_lock = threading.Lock()

CatalogueKey = Tuple[str, str, Optional[str]]


# ── the level ────────────────────────────────────────────────────────────────


def _is_off(level: Any) -> bool:
    """True when ``level`` explicitly asks for thinking to be off (``"off"``)."""
    return str(level or "").strip().lower() == OFF


def level_effort(level: Any) -> Optional[str]:
    """The effort a stored level asks for (``low``, ``medium`` or ``high``); None for off, unset or a
    word the dial does not offer."""
    return _EFFORTS.get(str(level or "").strip().lower())


def _slug(config: Any) -> Optional[str]:
    return registry.normalize_slug(getattr(getattr(config, "provider", None), "value", None))


def level_reaches(provider: Optional[str], model: Optional[str], marked: bool) -> bool:
    """The rule, over a route and model the catalogue marks (``marked``) or not: does a level reach
    it? The routes a Chat Completions fragment serves, for a marked model; Anthropic and Bedrock for a
    marked Claude model the thinking patterns know; no other route."""
    slug = registry.normalize_slug(provider)
    if not marked or not model:
        return False
    if slug in _CLAUDE_SLUGS:
        return thinking_mode(model) is not None
    return slug in _FRAGMENT_SLUGS


def takes_level(config: Any) -> bool:
    """Does the config's route and model take a thinking level? ``level_reaches`` with the catalogue's
    mark, asked only for a route and model the rule could let through."""
    slug, model = _slug(config), getattr(config, "model", None)
    return level_reaches(slug, model, True) and catalogue_marks_reasoning(config)


def effort_for(config: LLMConfig) -> Optional[str]:
    """The effort this call sends: None when the config's level is off or unset, when the route and
    model take no level (``takes_level``), or when the route refused it for this model within
    ``reasoning_retry.REFUSAL_MEMORY_SECONDS``; else ``low``, ``medium`` or ``high``."""
    effort = level_effort(getattr(config, "reasoning_effort", None))
    if effort is None or refusal_remembered(_slug(config), getattr(config, "model", None)):
        return None
    return effort if takes_level(config) else None


def disables_reasoning(config: Any) -> bool:
    """True when this call should explicitly ask OpenRouter to keep reasoning off
    (``reasoning: {"effort": "none"}``): the route is OpenRouter, the config's level is explicitly
    ``off``, disabling was not refused recently for this model, and the catalogue marks the model as
    reasoning."""
    if _slug(config) != _OPENROUTER:
        return False
    if not _is_off(getattr(config, "reasoning_effort", None)):
        return False
    if refusal_remembered(_OPENROUTER, getattr(config, "model", None), scope=REFUSAL_SCOPE_OFF):
        return False
    return takes_level(config)


def with_thinking_level(config: LLMConfig, level: Any) -> LLMConfig:
    """A NEW config carrying ``level`` as its ``reasoning_effort``, its output budget enlarged once
    when the route and model take the level (``thinking_budget``), the saved one kept as
    ``max_tokens_level_off``. Explicit ``off`` is kept as ``"off"`` without enlarging the budget or
    reading the catalogue so OpenRouter can send ``reasoning: {"effort": "none"}`` to think-by-default
    models. Unset or unknown leaves the config as it is; a config that already carries a level is
    returned as it is, so the budget is never enlarged twice. It may read the catalogue: call it off
    the event loop (``with_thinking_level_async``)."""
    if getattr(config, "reasoning_effort", None):
        return config
    if _is_off(level):
        return replace(config, reasoning_effort=OFF)
    effort = level_effort(level)
    if effort is None:
        return config
    leveled = replace(config, reasoning_effort=effort)
    if not takes_level(leveled):
        return leveled
    return replace(leveled, max_tokens=thinking_budget(leveled), max_tokens_level_off=config.max_tokens)


async def with_thinking_level_async(config: LLMConfig, level: Any) -> LLMConfig:
    """``with_thinking_level`` from the event loop: its catalogue read runs in a worker thread, and only
    for a level that is on."""
    if getattr(config, "reasoning_effort", None):
        return config
    if _is_off(level):
        return replace(config, reasoning_effort=OFF)
    if level_effort(level) is None:
        return config
    return await run_blocking(with_thinking_level, config, level)


def level_off_tokens(config: Any) -> int:
    """The config's output budget with the level off: the saved one when its level enlarged it."""
    return getattr(config, "max_tokens_level_off", None) or config.max_tokens


def rederived(config: LLMConfig) -> LLMConfig:
    """A NEW config whose budget is derived for its own route and model: the saved budget, enlarged
    again only when this model takes the config's level. A config with no level is returned as it is.
    It may read the catalogue: call it off the event loop (``for_its_model``)."""
    level = getattr(config, "reasoning_effort", None)
    if not level:
        return config
    level_off = replace(config, reasoning_effort=None, max_tokens=level_off_tokens(config),
                        max_tokens_level_off=None)
    return with_thinking_level(level_off, level)


async def for_its_model(config: LLMConfig) -> LLMConfig:
    """``rederived`` from the event loop (a failover clone): off it, and only for a config with a level
    that needs a catalogue read or budget reset."""
    level = getattr(config, "reasoning_effort", None)
    if level_effort(level) is None and getattr(config, "max_tokens_level_off", None) is None:
        return config
    return await run_blocking(rederived, config)


# ── the budget ───────────────────────────────────────────────────────────────


def _thinking_room(config: LLMConfig, saved: int) -> int:
    """What the level adds to ``saved``. A Claude model that takes a fixed budget takes it from inside
    max_tokens, so it gets its level's budget on top (the answer keeps all of ``saved``). Any other
    route counts the reasoning against the completion limit: the catalogue's own allowance for a model
    it treats as thinking (``output_budget.with_thinking``), else ``LLM_THINKING_ALLOWANCE_RATIO``."""
    effort = level_effort(config.reasoning_effort)
    if effort and _slug(config) in _CLAUDE_SLUGS and thinking_mode(config.model) == _BUDGET_MODE:
        return THINKING_BUDGETS[effort]
    if budget_snapshot.model_facts(config.model).thinks:
        return output_budget.with_thinking(saved, config.model) - saved
    return int(saved * platform_config.LLM_THINKING_ALLOWANCE_RATIO)


def _route_cap(config: LLMConfig) -> Optional[int]:
    """The most the route's call that is not streamed accepts, when it has a limit of its own: the
    Anthropic SDK's (``anthropic_limits``)."""
    return nonstreaming_max_tokens(config.model) if config.provider == LLMProvider.ANTHROPIC else None


def thinking_budget(config: LLMConfig) -> int:
    """``config.max_tokens`` with room for the thinking (``_thinking_room``), capped by the model's own
    maximum when known and by the most the route's call accepts; never below ``config.max_tokens``."""
    saved = config.max_tokens
    caps = [cap for cap in (config.output_ceiling, _route_cap(config)) if cap]
    return max(saved, min([saved + _thinking_room(config, saved), *caps]))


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
    ``CACHE_SECONDS``; a read that fails answers no, and is kept (no read, no log) for
    ``FAILED_READ_SECONDS``."""
    slug, model = _slug(config), getattr(config, "model", None)
    if not slug or not model:
        return False
    owner = _owner(getattr(config, "endpoint_owner", None))
    key: CatalogueKey = (slug, model, str(owner) if owner else None)
    with _cache_lock:
        known = _cache.get(key)
        failed = key in _failed
    if known is not None:
        return known
    if failed:
        return False
    marked = _read_mark(slug, model, owner)
    with _cache_lock:
        if marked is None:
            _failed[key] = True
        else:
            _cache[key] = marked
    return bool(marked)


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
    except Exception:  # noqa: BLE001 — logged once; kept for FAILED_READ_SECONDS, sent without the level
        logger.exception("[thinking] could not read whether %s on %s reasons; sent without the thinking level "
                         "for %ss", model, slug, FAILED_READ_SECONDS)
        return None
    finally:
        db.close()


def forget() -> None:
    """Clear what this process holds about which models think: the catalogue's cached answers, the
    failed reads kept, and the refusals remembered. A catalogue sync calls it after it writes the
    catalogue's reasoning marks (``ProviderCatalogSync.sync``)."""
    with _cache_lock:
        _cache.clear()
        _failed.clear()
    forget_refusals()


# ── the request ──────────────────────────────────────────────────────────────


def request_fragment(config: LLMConfig) -> Dict[str, Any]:
    """What a Chat Completions request to the config's route carries for its level: OpenRouter's
    ``extra_body`` reasoning (including ``{"effort": "none"}`` when the level is explicitly ``off`` on
    a reasoning-marked model), ``reasoning_effort`` for OpenAI, Azure and your own model server, and
    nothing for any other route or when the level is unset."""
    slug = _slug(config)
    if slug not in _FRAGMENT_SLUGS:
        return {}
    effort = effort_for(config)
    if effort is not None:
        if slug == _OPENROUTER:
            return {EXTRA_BODY: {OPENROUTER_REASONING: {EFFORT: effort}}}
        return {REASONING_EFFORT: effort}
    if disables_reasoning(config):
        return {EXTRA_BODY: {OPENROUTER_REASONING: {EFFORT: OPENROUTER_EFFORT_NONE}}}
    return {}


def asks_thinking(fragment: Mapping[str, Any]) -> bool:
    """True when ``fragment`` asks the model to think (``low``, ``medium``, ``high``), not to keep
    thinking off (OpenRouter's ``effort: "none"``)."""
    if REASONING_EFFORT in fragment:
        return fragment[REASONING_EFFORT] not in (None, OPENROUTER_EFFORT_NONE)
    body = fragment.get(EXTRA_BODY)
    if isinstance(body, Mapping):
        reasoning = body.get(OPENROUTER_REASONING)
        if isinstance(reasoning, Mapping):
            return reasoning.get(EFFORT) not in (None, OPENROUTER_EFFORT_NONE)
    return False


def replays_reasoning(config: Any, fragment: Mapping[str, Any]) -> bool:
    """True when the request asks OpenRouter to think: its answer's ``reasoning_details`` then
    go back on the next tool round (``reasoning_openrouter``)."""
    return asks_thinking(fragment) and _slug(config) == _OPENROUTER


def asks_reasoning_model(config: LLMConfig, fragment: Mapping[str, Any]) -> bool:
    """True when ``fragment`` asks OpenAI or Azure to think: the request then takes a reasoning model's
    shape (no sampling parameters, ``max_completion_tokens``)."""
    return asks_thinking(fragment) and getattr(config, "provider", None) in _REASONING_MODEL_ROUTES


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


LevelOff = Callable[[Mapping[str, Any]], Dict[str, Any]]


def _sends_disable_reasoning(kwargs: Mapping[str, Any]) -> bool:
    """True when ``kwargs`` explicitly asks OpenRouter to disable reasoning (``effort: "none"``)."""
    body = kwargs.get(EXTRA_BODY)
    if isinstance(body, Mapping):
        reasoning = body.get(OPENROUTER_REASONING)
        if isinstance(reasoning, Mapping):
            return reasoning.get(EFFORT) == OPENROUTER_EFFORT_NONE
    return False


def _record_refusal(config: Any, kwargs: Mapping[str, Any], exc: Exception) -> None:
    model = getattr(config, "model", None)
    disabling = _sends_disable_reasoning(kwargs)
    scope = REFUSAL_SCOPE_OFF if disabling else REFUSAL_SCOPE_ON
    if remember_refusal(_slug(config), model, scope=scope):
        what = "disabling reasoning" if disabling else "the thinking level"
        logger.warning("[thinking] %s refused %s (%s); asked once more without it",
                       model, what, _said(exc)[:SAID_CHARS])


def create_without_refused(create: Callable[..., Any], kwargs: Mapping[str, Any], config: Any,
                           level_off: LevelOff) -> Any:
    """``create(**kwargs)``; when the request carried a reasoning setting and the provider refused it
    (``reasoning_retry.refuses_thinking``, the rule every route reads), the refusal is remembered for
    the route and model (logged once, at warning, scoped separately for disabling vs. enabling) and
    the call is asked once more without ``reasoning`` (``level_off(kwargs)``: the route's own rebuild).

    When OpenRouter's server-tool wrapper masks a 400 as ``Model call failed: invalid request (400)``
    (``is_masked_openrouter_400``), the call is retried once without ``reasoning`` and the refusal is
    remembered only if the retry succeeds — so an unrelated 400 never poisons refusal memory.
    Any other error is raised."""
    try:
        return create(**kwargs)
    except Exception as exc:  # noqa: BLE001 — re-raised unless it is the refusal the retry is for
        if not sends_reasoning(kwargs):
            raise
        if refuses_thinking(exc):
            _record_refusal(config, kwargs, exc)
            return create(**level_off(kwargs))
        if _slug(config) == _OPENROUTER and is_masked_openrouter_400(exc):
            result = create(**level_off(kwargs))
            _record_refusal(config, kwargs, exc)
            return result
        raise


__all__ = [
    "FAILED_READ_SECONDS", "OFF", "OPENROUTER_EFFORT_NONE", "THINKING_LEVELS", "asks_reasoning_model",
    "asks_thinking", "catalogue_marks_reasoning", "create_without_refused", "disables_reasoning",
    "effort_for", "for_its_model", "forget", "level_effort", "level_off_tokens", "level_reaches",
    "merged", "rederived", "replays_reasoning", "request_fragment", "sends_reasoning", "takes_level",
    "thinking_budget", "with_thinking_level", "with_thinking_level_async", "without_reasoning",
]
