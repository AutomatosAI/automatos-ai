"""PRD-300 §5.9 and D7: the outline of an answer, its structure and never a value of it.

Auto composes a dashboard from outlines only, so no value from a connected app reaches a model. The outline of:

* an object is an object with the same keys (keys are structure and are kept, cut at ``KEY_MAX_CHARS``), each
  holding the outline of its value; past ``OUTLINE_MAX_KEYS`` keys the rest are cut and the key ``"…"`` says how
  many ("12 more keys");
* a list is ``{"list": <its length>, "first": <the outline of its first item>}``, or ``{"list": 0}`` when it is
  empty;
* anything else is the name of its type: ``"text"``, ``"number"``, ``"boolean"`` or ``"nothing"`` (``"other"`` for
  a value JSON does not have).

An object or a list deeper than ``OUTLINE_MAX_DEPTH`` levels is ``"…"``. Every text, number and boolean of the
answer becomes a type's name, so none of them can appear in the outline.
"""
from __future__ import annotations

from typing import Any, Dict

from services.dashboards.shapes.values import type_name

OUTLINE_MAX_DEPTH = 6
OUTLINE_MAX_KEYS = 60
KEY_MAX_CHARS = 64
CUT = "…"
MORE_KEYS = "{count} more keys"
LIST_KEY, FIRST_KEY = "list", "first"


def outline_of(value: Any) -> Any:
    """The structure of ``value`` and never a value of it: an object's keys with the outline of each, a list's
    length and the outline of its first item, and for anything else the name of its type ("text", "number",
    "boolean", "nothing")."""
    return _outline(value, 1)


def _outline(value: Any, depth: int) -> Any:
    """The outline of ``value`` at ``depth`` (the top is 1)."""
    if not isinstance(value, (dict, list, tuple)):
        return type_name(value)
    if depth > OUTLINE_MAX_DEPTH:
        return CUT
    if isinstance(value, dict):
        return _object_outline(value, depth)
    if not value:
        return {LIST_KEY: 0}
    return {LIST_KEY: len(value), FIRST_KEY: _outline(value[0], depth + 1)}


def _object_outline(value: Dict[Any, Any], depth: int) -> Dict[str, Any]:
    """An object's keys, each with the outline of its value; the keys past ``OUTLINE_MAX_KEYS`` counted, not kept."""
    items = list(value.items())
    outline = {str(key)[:KEY_MAX_CHARS]: _outline(item, depth + 1) for key, item in items[:OUTLINE_MAX_KEYS]}
    if len(items) > OUTLINE_MAX_KEYS:
        outline[CUT] = MORE_KEYS.format(count=len(items) - OUTLINE_MAX_KEYS)
    return outline


__all__ = ["OUTLINE_MAX_DEPTH", "OUTLINE_MAX_KEYS", "outline_of"]
