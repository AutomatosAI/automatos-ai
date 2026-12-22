"""What a refusal of a call's parameters may repeat: never a name or a value shaped like a key.

A refusal's text goes back to the model and is kept by the turn's tracker, and its log line is kept too, so
a key the model put in a parameter's name or value is replaced by a fixed placeholder wherever the refusal
names or shows the parameter (``key_card.looks_like_a_key`` is the test). Stdlib only.
"""
from __future__ import annotations

from typing import Any

from modules.tools.execution.key_card import looks_like_a_key
from modules.tools.execution.server_params import SERVER_PARAMS

KEY_PLACEHOLDER = "[key hidden]"


def is_callers(name: Any, value: Any) -> bool:
    """Whether a parameter is the caller's to be refused: not one the executor sets itself, and, with a
    leading underscore, only when its name or value looks like a key (other such names are dropped quietly)."""
    if name in SERVER_PARAMS:
        return False
    return not str(name).startswith("_") or looks_like_a_key(str(name)) or looks_like_a_key(value)


def masked_name(name: Any) -> str:
    """``name`` as a string, or the placeholder when it looks like a key."""
    text = str(name)
    return KEY_PLACEHOLDER if looks_like_a_key(text) else text


def masked(value: Any) -> Any:
    """A copy of ``value`` with every string that looks like a key (a value, or a name inside a dict or
    list) replaced by the placeholder. Nothing is changed in place."""
    if isinstance(value, str):
        return KEY_PLACEHOLDER if looks_like_a_key(value) else value
    if isinstance(value, dict):
        return {masked_name(key) if isinstance(key, str) else key: masked(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [masked(item) for item in value]
    return value


__all__ = ["KEY_PLACEHOLDER", "is_callers", "masked", "masked_name"]
