"""A call refused for its thinking setting is asked once more without it (PRD-293 US-206).

A model that turns the setting down answers 400 naming it ("thinking.type.enabled is not
supported", "budget_tokens must be less than max_tokens", "output_config.effort ..."). Without
this, every one of Auto's turns on that model would fail. The second ask is logged at warning
with what the provider said, and is the request as it was before the thinking level existed.

``refuses_thinking`` is the one rule for every route: these helpers use it for Anthropic and
Bedrock, and ``reasoning_request.create_without_refused`` for the Chat Completions routes
(``reasoning_effort``, OpenRouter's ``reasoning``). The errors are read by shape, not by SDK class:
the Anthropic and OpenAI SDKs' carry ``status_code``; botocore's ``ClientError`` carries
``response["ResponseMetadata"]["HTTPStatusCode"]``.
"""
from __future__ import annotations

import logging
import re
from typing import Awaitable, Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

_BAD_REQUEST = 400
# The words a refusal of the thinking setting names: the fields themselves, or the reasoning they ask for.
_NAMES_THINKING = re.compile(r"thinking|budget_tokens|output_config|effort|reasoning", re.IGNORECASE)
_DETAIL_CHARS = 300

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
    """Whether ``error`` is a 400 whose text names the thinking setting."""
    if _status(error) != _BAD_REQUEST:
        return False
    said = f"{error} {getattr(error, 'body', '') or ''}"
    return bool(_NAMES_THINKING.search(said))


def _log_refusal(route: str, model: str, error: BaseException) -> None:
    logger.warning("[thinking] route=%s model=%s refused the thinking setting; asked once more without it: %s",
                   route, model, str(error)[:_DETAIL_CHARS])


def asked_once_more(first: Callable[[], _T], again: Callable[[], _T], *, route: str, model: str) -> _T:
    """``first()``; ``again()`` once when it raised a refusal of the thinking setting. Any other
    error, and an error from ``again()``, is the caller's."""
    try:
        return first()
    except Exception as error:  # noqa: BLE001 — re-raised unless it is the thinking refusal
        if not refuses_thinking(error):
            raise
        _log_refusal(route, model, error)
    return again()


async def asked_once_more_async(first: Callable[[], Awaitable[_T]], again: Callable[[], Awaitable[_T]], *,
                                route: str, model: str) -> _T:
    """``asked_once_more`` for a call that is awaited (a stream read on the event loop)."""
    try:
        return await first()
    except Exception as error:  # noqa: BLE001 — re-raised unless it is the thinking refusal
        if not refuses_thinking(error):
            raise
        _log_refusal(route, model, error)
    return await again()


def at_level(call: Callable[[Optional[str]], _T], effort: Optional[str], *, route: str, model: str) -> _T:
    """``call(effort)``, asked once more as ``call(None)`` when the provider refuses the setting.
    With no level, ``call(None)`` alone: the request as it was before the dial existed."""
    if effort is None:
        return call(None)
    return asked_once_more(lambda: call(effort), lambda: call(None), route=route, model=model)


async def at_level_async(call: Callable[[Optional[str]], Awaitable[_T]], effort: Optional[str], *,
                         route: str, model: str) -> _T:
    """``at_level`` for a call that is awaited."""
    if effort is None:
        return await call(None)
    return await asked_once_more_async(lambda: call(effort), lambda: call(None), route=route, model=model)


__all__ = ["asked_once_more", "asked_once_more_async", "at_level", "at_level_async", "refuses_thinking"]
