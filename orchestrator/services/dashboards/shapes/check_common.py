"""PRD-300 §5.6: the small checks every part of a shape is made of, each refusing with one sentence.

Each sentence starts with ``where`` (the feed, as the caller names it) and names the ``subject``, the part of the
shape that is wrong ("the count shape", "the shape's \"x\"", "where test 2"), then says what it should be.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

from services.dashboards.shapes.errors import ShapeRefused, shown
from services.dashboards.shapes.pointers import pointer_problem

NOT_AN_OBJECT = "{where}: {subject} is {value}: it is an object with {keys}."
KEY_NOT_TAKEN = "{where}: {subject} has the key {key}, which it does not take: it takes {keys}."
KEY_MISSING = "{where}: {subject} has no \"{key}\": it needs {keys}."
BAD_POINTER = "{where}: {subject} is {value}, which {problem}."
NOT_A_CHOICE = "{where}: {subject} is {value}, which is not one of {choices}."
NOT_WHOLE = "{where}: {subject} is {value}: it is a whole number from {low} to {high}."


def listed(names: Sequence[str]) -> str:
    """Names as a person writes a list: "a", "a and b", "a, b and c"."""
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def checked_object(value: Any, keys: Tuple[Tuple[str, ...], Tuple[str, ...]], where: str,
                   subject: str) -> Dict[str, Any]:
    """``value`` as an object with every required key and no key outside ``required + optional``: a new dict with
    the keys in that order. The values are not checked here."""
    required, optional = keys
    allowed = required + optional
    if not isinstance(value, dict):
        raise ShapeRefused(NOT_AN_OBJECT.format(where=where, subject=subject, value=shown(value),
                                                keys=listed(allowed)))
    extra = next((key for key in value if key not in allowed), None)
    if extra is not None:
        raise ShapeRefused(KEY_NOT_TAKEN.format(where=where, subject=subject, key=shown(extra),
                                                keys=listed(allowed)))
    missing = next((key for key in required if key not in value), None)
    if missing is not None:
        raise ShapeRefused(KEY_MISSING.format(where=where, subject=subject, key=missing, keys=listed(required)))
    return {key: value[key] for key in allowed if key in value}


def checked_pointer(value: Any, where: str, subject: str) -> str:
    """``value`` as a JSON Pointer (``pointers.pointer_problem``)."""
    problem = pointer_problem(value)
    if problem is not None:
        raise ShapeRefused(BAD_POINTER.format(where=where, subject=subject, value=shown(value), problem=problem))
    return value


def checked_choice(value: Any, choices: Sequence[str], where: str, subject: str) -> str:
    """``value`` as one of ``choices``."""
    if not isinstance(value, str) or value not in choices:
        raise ShapeRefused(NOT_A_CHOICE.format(where=where, subject=subject, value=shown(value),
                                               choices=listed(choices)))
    return value


def checked_whole(value: Any, bounds: Tuple[int, int], where: str, subject: str) -> int:
    """``value`` as a whole number within ``bounds`` (``7.0`` counts; a boolean never does)."""
    low, high = bounds
    whole = isinstance(value, int) or (isinstance(value, float) and math.isfinite(value) and value.is_integer())
    if isinstance(value, bool) or not whole or not low <= value <= high:
        raise ShapeRefused(NOT_WHOLE.format(where=where, subject=subject, value=shown(value), low=low, high=high))
    return int(value)


__all__ = ["checked_choice", "checked_object", "checked_pointer", "checked_whole", "listed"]
