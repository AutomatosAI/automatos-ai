"""PRD-300 §5.9 and D7: the outline of an answer, its structure and never a value of it.

Auto composes a dashboard from outlines only, so no value from a connected app reaches a model. The outline of:

* an object whose keys are all names (``KEY_FORM``: a letter, ``_``, ``$`` or ``@``, then letters, digits, ``_``,
  ``-``, ``.``, ``:`` or ``$``, at most 64 characters, and no run of ``DIGIT_RUN`` digits) is an object with the
  same keys, each holding the outline of its value; past ``OUTLINE_MAX_KEYS`` keys the rest are cut and the key
  ``"…"`` says how many ("12 more keys");
* an object with any other key is a map whose keys are data (a customer's name, an e-mail address, a date, an id):
  ``{"map": <how many entries>, "each": <the outline of its first entry's value>}``, so no key of it is shown;
* a list is ``{"list": <its length>, "first": <the outline of its first item>}``, or ``{"list": 0}`` when empty;
* anything else is the name of its type: ``"text"``, ``"number"``, ``"boolean"`` or ``"nothing"`` (``"other"`` for
  a value JSON does not have).

An object or a list deeper than ``OUTLINE_MAX_DEPTH`` levels, or past the first ``OUTLINE_MAX_NODES`` objects and
lists, is ``"…"``. Every text, number and boolean of the answer becomes a type's name, and a key that looks like
data is never copied, so no value of the answer can appear in the outline.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from services.dashboards.shapes.values import type_name

OUTLINE_MAX_DEPTH = 6
OUTLINE_MAX_KEYS = 60
OUTLINE_MAX_NODES = 2000
KEY_FORM = re.compile(r"[A-Za-z_$@][A-Za-z0-9_\-.:$]{0,63}")
DIGIT_RUN = 4
DIGITS = re.compile(rf"[0-9]{{{DIGIT_RUN}}}")
CUT = "…"
MORE_KEYS = "{count} more keys"
LIST_KEY, FIRST_KEY = "list", "first"
MAP_KEY, EACH_KEY = "map", "each"


class _Budget:
    """How many more objects and lists one outline may describe. Made new for each call, never shared."""

    def __init__(self) -> None:
        self.left = OUTLINE_MAX_NODES

    def spend(self) -> bool:
        """Take one from the budget; False once it is spent."""
        self.left -= 1
        return self.left >= 0


def outline_of(value: Any) -> Any:
    """The structure of ``value`` and never a value of it: an object's keys with the outline of each, a list's
    length and the outline of its first item, and for anything else the name of its type ("text", "number",
    "boolean", "nothing"). An object whose keys look like data is a map (module docstring)."""
    return _outline(value, 1, _Budget())


def is_name_key(key: Any) -> bool:
    """True for a key that names a field (``KEY_FORM``, no long run of digits), not one that is itself data."""
    return isinstance(key, str) and KEY_FORM.fullmatch(key) is not None and DIGITS.search(key) is None


def _outline(value: Any, depth: int, budget: _Budget) -> Any:
    """The outline of ``value`` at ``depth`` (the top is 1)."""
    if not isinstance(value, (dict, list, tuple)):
        return type_name(value)
    if depth > OUTLINE_MAX_DEPTH or not budget.spend():
        return CUT
    if isinstance(value, dict):
        return _object_outline(value, depth, budget)
    if not value:
        return {LIST_KEY: 0}
    return {LIST_KEY: len(value), FIRST_KEY: _outline(value[0], depth + 1, budget)}


def _object_outline(value: Dict[Any, Any], depth: int, budget: _Budget) -> Dict[str, Any]:
    """An object's keys, each with the outline of its value; a map when a key looks like data."""
    items: List[Any] = list(value.items())
    if not all(is_name_key(key) for key, _ in items):
        return {MAP_KEY: len(items), EACH_KEY: _outline(items[0][1], depth + 1, budget)}
    outline = {key: _outline(item, depth + 1, budget) for key, item in items[:OUTLINE_MAX_KEYS]}
    if len(items) > OUTLINE_MAX_KEYS:
        outline[CUT] = MORE_KEYS.format(count=len(items) - OUTLINE_MAX_KEYS)
    return outline


__all__ = ["OUTLINE_MAX_DEPTH", "OUTLINE_MAX_KEYS", "OUTLINE_MAX_NODES", "is_name_key", "outline_of"]
