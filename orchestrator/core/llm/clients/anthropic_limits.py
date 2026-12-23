"""The most ``max_tokens`` a Messages API call that is not streamed may ask for.

The Anthropic Python SDK refuses, before sending, a ``messages.create`` (and ``beta.messages.create``)
that is not streamed, is given no ``timeout`` and runs on the client's default timeout, when
``max_tokens`` implies more than ten minutes: ``3600 * max_tokens / 128_000 > 600``, that is above
21,333 tokens, or above the SDK's own figure for a few models (``MODEL_NONSTREAMING_TOKENS``). It
raises ``ValueError("Streaming is required for operations that may take longer than 10 minutes")``
(``BaseClient._calculate_nonstreaming_timeout``). That is no 400: nothing retries it, and the turn
fails. The streamed call (``messages.stream``) has no such check.

So a call that is not streamed never asks for more than ``nonstreaming_max_tokens``.
"""
from __future__ import annotations

from typing import Mapping, Optional

try:
    from anthropic._constants import MODEL_NONSTREAMING_TOKENS as _SDK_MODEL_LIMITS
except ImportError:  # pragma: no cover — the SDK is a hard dependency in production
    _SDK_MODEL_LIMITS = {}

# The SDK's rule: a call may take at most ten minutes at its expected 128,000 tokens an hour.
_SECONDS_AN_HOUR = 60 * 60
_MOST_SECONDS = 60 * 10
_TOKENS_AN_HOUR = 128_000
NONSTREAMING_MAX_TOKENS = _MOST_SECONDS * _TOKENS_AN_HOUR // _SECONDS_AN_HOUR  # 21,333
MODEL_LIMITS: Mapping[str, int] = dict(_SDK_MODEL_LIMITS)


def nonstreaming_max_tokens(model: Optional[str]) -> int:
    """The most ``max_tokens`` a call to ``model`` that is not streamed may ask for."""
    own = MODEL_LIMITS.get(model or "")
    return min(NONSTREAMING_MAX_TOKENS, own) if own else NONSTREAMING_MAX_TOKENS


def within_nonstreaming(max_tokens: int, model: Optional[str]) -> int:
    """``max_tokens``, lowered to what a call to ``model`` that is not streamed may ask for."""
    return min(max_tokens, nonstreaming_max_tokens(model))


__all__ = ["MODEL_LIMITS", "NONSTREAMING_MAX_TOKENS", "nonstreaming_max_tokens", "within_nonstreaming"]
