"""The bounds of a read action's parameters, checked before anything is read.

Two sets of readers live here.

**A number that falls back to its default** (the analytics reads, the activity feed, a graph walk): a look-back
in days, a list's length, a walk's depth. A tool's numbers come from the model or a key's caller. Each is read
as a whole number from 1 to a named maximum; one that is absent or not a number reads as the tool's default, so
a bad value gives the tool's usual answer rather than an exception (``bounded_whole_number``).

**A parameter that is refused in one sentence** (PRD-299 wave 4: the reads of the widget Marketplace, skills and
modules). The executor refuses a call that leaves out a required parameter or sends one the action does not
declare, but it does not check a value's type or bounds. These reads check theirs here, on every turn, each in
one sentence that names the parameter:

- ``whole``: a whole number from ``low`` to ``high``. A bool, a fraction and a string are refused on a server key's
  turn (``strict``); every other turn also takes a string of digits alone, as a model often sends one;
- ``words``: text of at most ``max_chars`` characters (and at least one, when ``required``);
- ``one_of``: one of a closed list of words;
- ``yes_or_no``: true or false.

A value sent as null is not sent: its default is used, or, for a required one, ``REQUIRED`` is said. Pure.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

# How far back the analytics reads look (platform_get_llm_usage, platform_get_cost_breakdown and the
# enhanced analytics): a month by default, at most a year.
LOOK_BACK_DAYS_DEFAULT = 30
LOOK_BACK_DAYS_MAX = 366

MAX_ROW_ID = 2_147_483_647  # a Postgres integer id: a larger number names no row
NOT_WHOLE = "{name} must be a whole number from {low} to {high}; it was {said!r}."
NOT_WORDS = "{name} must be text of at most {most} characters."
REQUIRED = "{name} is required."
NOT_ONE_OF = "{name} must be one of: {options}; it was {said!r}."
NOT_YES_OR_NO = "{name} must be true or false; it was {said!r}."


class OutOfBounds(ValueError):
    """A parameter outside its bounds; ``str()`` is the sentence the caller reads."""


def whole(params: Mapping[str, Any], name: str, *, default: Optional[int], low: int, high: int,
          strict: bool) -> Optional[int]:
    """``params[name]`` as a whole number from ``low`` to ``high``, or ``default`` when it is not sent."""
    said = params.get(name)
    if said is None:
        return default
    value = said if isinstance(said, int) and not isinstance(said, bool) else None
    if value is None and not strict and isinstance(said, str) and said.isdigit():
        value = int(said)
    if value is None or not low <= value <= high:
        raise OutOfBounds(NOT_WHOLE.format(name=name, low=low, high=high, said=said))
    return value


def words(params: Mapping[str, Any], name: str, *, max_chars: int, required: bool = False) -> Optional[str]:
    """``params[name]`` as text of at most ``max_chars`` characters; None when it is not sent (or is empty and not
    required)."""
    said = params.get(name)
    if said is None or (said == "" and not required):
        if required:
            raise OutOfBounds(REQUIRED.format(name=name))
        return None
    if not isinstance(said, str) or len(said) > max_chars:
        raise OutOfBounds(NOT_WORDS.format(name=name, most=max_chars))
    if required and not said.strip():
        raise OutOfBounds(REQUIRED.format(name=name))
    return said


def one_of(params: Mapping[str, Any], name: str, options: Sequence[str], default: Optional[str] = None) -> Optional[str]:
    """``params[name]`` when it is one of ``options``; ``default`` when it is not sent."""
    said = params.get(name)
    if said is None:
        return default
    if said not in options:
        raise OutOfBounds(NOT_ONE_OF.format(name=name, options=", ".join(options), said=said))
    return said


def yes_or_no(params: Mapping[str, Any], name: str, default: bool = False) -> bool:
    """``params[name]`` when it is true or false; ``default`` when it is not sent."""
    said = params.get(name)
    if said is None:
        return default
    if not isinstance(said, bool):
        raise OutOfBounds(NOT_YES_OR_NO.format(name=name, said=said))
    return said


def bounded_whole_number(value: Any, default: int, maximum: int) -> int:
    """``value`` as a whole number from 1 to ``maximum``; ``default`` when it is absent or not a number."""
    if value is None or isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(1, min(number, maximum))


__all__ = ["LOOK_BACK_DAYS_DEFAULT", "LOOK_BACK_DAYS_MAX", "NOT_ONE_OF", "NOT_WHOLE", "NOT_WORDS", "NOT_YES_OR_NO",
           "OutOfBounds", "REQUIRED", "bounded_whole_number", "one_of", "whole", "words", "yes_or_no"]
