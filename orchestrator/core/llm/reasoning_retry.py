"""A call refused for its thinking setting is asked once more without it (PRD-293 US-206).

A model that turns the setting down answers 400 naming it ("thinking.type.enabled is not
supported", "budget_tokens must be less than max_tokens", "output_config.effort ...",
"Unsupported parameter: 'reasoning_effort'"). Without this, every one of Auto's turns on that
model would fail. The second ask is the request as it would have been with the level off.

``refuses_thinking`` is the one rule for every route: these helpers use it for Anthropic and
Bedrock, and ``reasoning_request.create_without_refused`` for the Chat Completions routes
(``reasoning_effort``, OpenRouter's ``reasoning``). It reads the parameter's name as the provider
writes it, at the top of the request: a 400 about a block inside a replayed message (a thinking
block's ``signature``, ``messages.1.content.0.thinking``) is not a refusal of the level and is
raised as it came. The errors are read by shape, not by SDK class: the Anthropic and OpenAI SDKs'
carry ``status_code``; botocore's ``ClientError`` carries
``response["ResponseMetadata"]["HTTPStatusCode"]``.

A refusal is remembered in this process for ``REFUSAL_MEMORY_SECONDS`` per (route, model, scope)
(``refusal_remembered``): the calls after it go without that setting, and without the failed call.
Each remembered refusal is logged once, at warning, with what the provider said.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Awaitable, Callable, Optional, Tuple, TypeVar

from cachetools import TTLCache

logger = logging.getLogger(__name__)

_BAD_REQUEST = 400
# The parameters a refusal names, as the providers write them: a word of its own, never part of a
# model's id ("x-reasoning") or of a dotted path ("messages.1.content.0.thinking", a replayed block's).
_NAMES_PARAMETER = re.compile(
    r"(?<![\w./-])(?:reasoning_effort|reasoning|thinking|budget_tokens|output_config)(?![\w-])", re.IGNORECASE)
# What a 400 about a replayed message says instead: a block's signature, a block by name, a message path.
_ABOUT_A_REPLAYED_BLOCK = re.compile(r"signature|thinking block|redacted_thinking|messages\.\d", re.IGNORECASE)
# OpenRouter's server-tool wrapper (e.g. openrouter:web_search) masks upstream 400s — including
# mandatory-reasoning refusals of reasoning.effort="none" — behind this generic error string.
_MASKED_OPENROUTER_400 = "model call failed: invalid request (400)"
_DETAIL_CHARS = 300

# How long a refusal is remembered for its route and model, in seconds.
REFUSAL_MEMORY_SECONDS = 300
REFUSAL_MEMORY_ENTRIES = 256
# Refusal scopes: refusing to enable thinking (low/medium/high) is tracked separately from refusing
# to disable it (OpenRouter's effort: "none" on mandatory-reasoning models), so a mandatory-reasoning
# model refusing "none" never suppresses explicit low/medium/high calls.
REFUSAL_SCOPE_ON = "on"
REFUSAL_SCOPE_OFF = "off"


def _now() -> float:
    return time.monotonic()


_refusals: TTLCache = TTLCache(maxsize=REFUSAL_MEMORY_ENTRIES, ttl=REFUSAL_MEMORY_SECONDS, timer=lambda: _now())
_refusals_lock = threading.Lock()

_T = TypeVar("_T")


def _status(error: BaseException) -> Optional[int]:
    """The HTTP status of a provider's error, from either SDK's shape; None when it has none."""
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(error, "response", None)
    meta = response.get("ResponseMetadata") if isinstance(response, dict) else None
    code = meta.get("HTTPStatusCode") if isinstance(meta, dict) else None
    return code if isinstance(code, int) else None


def refuses_thinking(error: BaseException) -> bool:
    """Whether ``error`` is a 400 that names the thinking parameter itself, and not a replayed block."""
    if _status(error) != _BAD_REQUEST:
        return False
    said = f"{error} {getattr(error, 'body', '') or ''}"
    return bool(_NAMES_PARAMETER.search(said)) and not _ABOUT_A_REPLAYED_BLOCK.search(said)


def is_masked_openrouter_400(error: BaseException) -> bool:
    """True when OpenRouter's server-tool wrapper returned its generic 400 without upstream details."""
    if _status(error) != _BAD_REQUEST:
        return False
    said = f"{error} {getattr(error, 'body', '') or ''}".lower()
    return _MASKED_OPENROUTER_400 in said


# ── the memory ───────────────────────────────────────────────────────────────


def _key(route: Optional[str], model: Optional[str], scope: str = REFUSAL_SCOPE_ON) -> Tuple[str, str, str]:
    return (str(route or ""), str(model or ""), scope)


def remember_refusal(route: Optional[str], model: Optional[str], *, scope: str = REFUSAL_SCOPE_ON) -> bool:
    """Remember that ``route`` refused the thinking setting for ``model`` in ``scope``; True when it
    was not remembered already (the caller logs it then, once)."""
    key = _key(route, model, scope)
    with _refusals_lock:
        if key in _refusals:
            return False
        _refusals[key] = True
    return True


def refusal_remembered(route: Optional[str], model: Optional[str], *, scope: str = REFUSAL_SCOPE_ON) -> bool:
    """Did ``route`` refuse the thinking setting for ``model`` in ``scope`` within
    ``REFUSAL_MEMORY_SECONDS``?"""
    with _refusals_lock:
        return _key(route, model, scope) in _refusals


def forget_refusals() -> None:
    """Forget every remembered refusal (a catalogue sync, tests)."""
    with _refusals_lock:
        _refusals.clear()


def _refused(route: str, model: str, error: BaseException) -> None:
    """Remember the refusal; log it when it is newly remembered."""
    if remember_refusal(route, model):
        logger.warning("[thinking] route=%s model=%s refused the thinking setting; asked once more without it, "
                       "and without it for %ss: %s", route, model, REFUSAL_MEMORY_SECONDS,
                       str(error)[:_DETAIL_CHARS])


# ── asked once more ──────────────────────────────────────────────────────────


def asked_once_more(first: Callable[[], _T], again: Callable[[], _T], *, route: str, model: str) -> _T:
    """``first()``; ``again()`` once when it raised a refusal of the thinking setting, which is
    remembered. Any other error, and an error from ``again()``, is the caller's."""
    try:
        return first()
    except Exception as error:  # noqa: BLE001 — re-raised unless it is the thinking refusal
        if not refuses_thinking(error):
            raise
        _refused(route, model, error)
    return again()


async def asked_once_more_async(first: Callable[[], Awaitable[_T]], again: Callable[[], Awaitable[_T]], *,
                                route: str, model: str) -> _T:
    """``asked_once_more`` for a call that is awaited (a stream read on the event loop)."""
    try:
        return await first()
    except Exception as error:  # noqa: BLE001 — re-raised unless it is the thinking refusal
        if not refuses_thinking(error):
            raise
        _refused(route, model, error)
    return await again()


def at_level(call: Callable[[Optional[str]], _T], effort: Optional[str], *, route: str, model: str) -> _T:
    """``call(effort)``, asked once more as ``call(None)`` when the provider refuses the setting.
    With no level, ``call(None)`` alone: the request as it is with the level off."""
    if effort is None:
        return call(None)
    return asked_once_more(lambda: call(effort), lambda: call(None), route=route, model=model)


async def at_level_async(call: Callable[[Optional[str]], Awaitable[_T]], effort: Optional[str], *,
                         route: str, model: str) -> _T:
    """``at_level`` for a call that is awaited."""
    if effort is None:
        return await call(None)
    return await asked_once_more_async(lambda: call(effort), lambda: call(None), route=route, model=model)


__all__ = [
    "REFUSAL_MEMORY_SECONDS", "REFUSAL_SCOPE_OFF", "REFUSAL_SCOPE_ON", "asked_once_more",
    "asked_once_more_async", "at_level", "at_level_async", "forget_refusals", "is_masked_openrouter_400",
    "refusal_remembered", "refuses_thinking", "remember_refusal",
]
