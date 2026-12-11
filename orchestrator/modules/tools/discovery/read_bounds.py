"""The bounds of a number a read tool is given: a look-back in days, a list's length, a walk's depth.

A tool's numbers come from the model or a key's caller. Each is read as a whole number from 1 to a
named maximum; one that is absent or not a number reads as the tool's default, so a bad value gives
the tool's usual answer rather than an exception.
"""
from __future__ import annotations

from typing import Any

# How far back the analytics reads look (platform_get_llm_usage, platform_get_cost_breakdown and the
# enhanced analytics): a month by default, at most a year.
LOOK_BACK_DAYS_DEFAULT = 30
LOOK_BACK_DAYS_MAX = 366


def bounded_whole_number(value: Any, default: int, maximum: int) -> int:
    """``value`` as a whole number from 1 to ``maximum``; ``default`` when it is absent or not a number."""
    if value is None or isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(1, min(number, maximum))


__all__ = ["LOOK_BACK_DAYS_DEFAULT", "LOOK_BACK_DAYS_MAX", "bounded_whole_number"]
