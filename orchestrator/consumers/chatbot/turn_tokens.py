"""The tokens a chat turn used, over every model call it made.

A turn that runs tools calls the model once per round, and the later rounds carry the tools'
results, so they are usually the larger ones. ``counts_the_tokens`` notes each reply as it comes
back; ``turn_tokens`` is their sum, for the agent's figures.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, TypeVar

T = TypeVar("T")


def usage_tokens(response: Any) -> Optional[int]:
    """Total tokens reported on ``response.usage``, falling back to prompt/completion sums."""
    usage = getattr(response, "usage", None)
    if not isinstance(usage, Mapping):
        return None
    total = usage.get("total_tokens")
    if _is_count(total):
        return int(total)
    for in_key, out_key in (("prompt_tokens", "completion_tokens"), ("input_tokens", "output_tokens")):
        parts = [value for value in (usage.get(in_key), usage.get(out_key)) if _is_count(value)]
        if parts:
            return int(sum(parts))
    return None


def _is_count(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def starts_the_count(chat: Any) -> None:
    """A new turn: nothing counted yet."""
    chat._turn_tokens = 0


def counts_the_tokens(chat: Any, response: T) -> T:
    """Add one model reply's tokens to the turn's; the reply is handed back unchanged."""
    chat._turn_tokens = (getattr(chat, "_turn_tokens", None) or 0) + (usage_tokens(response) or 0)
    return response


def turn_tokens(chat: Any, response: Any) -> Optional[int]:
    """What the turn's model calls used together. When none was counted, what ``response`` says."""
    return getattr(chat, "_turn_tokens", None) or usage_tokens(response)


__all__ = ["counts_the_tokens", "starts_the_count", "turn_tokens", "usage_tokens"]
