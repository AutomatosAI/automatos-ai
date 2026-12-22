"""PRD-300 §5.9 and D7: the outline of an answer, its structure and never a value of it.

Auto composes a dashboard from outlines only, so no value from a connected app reaches a model. A key of an answer
can itself be a customer's data (a name, a domain, a handle or a user id used as a key), and no test of a key's
form tells such a key from a field's name. So **a key is shown only when core knows it from outside the answer**:

* ``outline_of(value, known)`` is the outline of an answer from outside core (a connected app's answer, a module's
  records, a route's answer). ``known`` is required: the names core knows for this answer (``schema_names`` of the
  action's cached output schema, a record type's declared fields, a shape's own keys). In an object, a key that is
  in ``known`` and has a field name's form (``is_name_key``) is shown with the outline of its value; the others are
  only counted (``"…": "N more keys"``). An object with no such key is a map: ``{"map": <how many entries>,
  "each": <the outline of its first entry's value>}``. With ``known`` empty, no key is shown at all.
* ``outline_of_core_structure(value)`` is for a structure core wrote itself (a named read's declared outline, a
  schema from the action cache), never for an answer: every key of a field name's form is shown, and an object
  with any other key is a map.

In both:

* a list is ``{"list": <its length>, "first": <the outline of its first item>}``, or ``{"list": 0}`` when empty;
* anything else is the name of its type: ``"text"``, ``"number"``, ``"boolean"`` or ``"nothing"`` (``"other"`` for
  a value JSON does not have);
* an object or a list deeper than ``OUTLINE_MAX_DEPTH`` levels, or past the first ``OUTLINE_MAX_NODES`` objects and
  lists, is ``"…"``; past ``OUTLINE_MAX_KEYS`` shown keys the rest are counted.

Every text, number and boolean becomes a type's name, so no value can appear in an outline.
"""
from __future__ import annotations

import re
from typing import AbstractSet, Any, Callable, Dict, FrozenSet, List, Set, Tuple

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

# The keywords of a JSON Schema under which ``schema_names`` looks for more properties.
SCHEMA_PROPERTIES = "properties"
SCHEMA_MAPS = ("properties", "$defs", "definitions")
SCHEMA_LISTS = ("anyOf", "oneOf", "allOf")
SCHEMA_ONES = ("items", "additionalProperties")
SCHEMA_MAX_DEPTH = 32
SCHEMA_MAX_NODES = 5000

_Shows = Callable[[Any], bool]


class _Budget:
    """How many more objects and lists one outline may describe. Made new for each call, never shared."""

    def __init__(self) -> None:
        self.left = OUTLINE_MAX_NODES

    def spend(self) -> bool:
        """Take one from the budget; False once it is spent."""
        self.left -= 1
        return self.left >= 0


def is_name_key(key: Any) -> bool:
    """True for a key that has a field name's form (``KEY_FORM``, no long run of digits)."""
    return isinstance(key, str) and KEY_FORM.fullmatch(key) is not None and DIGITS.search(key) is None


def outline_of(value: Any, known: AbstractSet[str]) -> Any:
    """The structure of an answer from outside core and never a value or an unknown key of it (module
    docstring): only keys in ``known`` are shown. ``known`` is required; give an empty set when core knows no
    name of this answer, and no key is shown."""
    names = frozenset(known)
    return _outline(value, 1, _Budget(), lambda key: key in names and is_name_key(key), False)


def outline_of_core_structure(value: Any) -> Any:
    """The structure of something core wrote itself, such as a named read's declared outline or a schema from
    the action cache, showing every key of a field name's form. Never give it an answer from a connected app, a
    module's records or a route: use ``outline_of`` with the names core knows."""
    return _outline(value, 1, _Budget(), is_name_key, True)


def _outline(value: Any, depth: int, budget: _Budget, shows: _Shows, all_or_map: bool) -> Any:
    """The outline of ``value`` at ``depth`` (the top is 1)."""
    if not isinstance(value, (dict, list, tuple)):
        return type_name(value)
    if depth > OUTLINE_MAX_DEPTH or not budget.spend():
        return CUT
    if isinstance(value, dict):
        return _object_outline(value, depth, budget, shows, all_or_map)
    if not value:
        return {LIST_KEY: 0}
    return {LIST_KEY: len(value), FIRST_KEY: _outline(value[0], depth + 1, budget, shows, all_or_map)}


def _object_outline(value: Dict[Any, Any], depth: int, budget: _Budget, shows: _Shows,
                    all_or_map: bool) -> Dict[str, Any]:
    """An object's shown keys, each with the outline of its value, and how many more it has; a map when it has
    no key to show (or, with ``all_or_map``, any key not to show)."""
    items: List[Tuple[Any, Any]] = list(value.items())
    if not items:
        return {}
    shown = [(key, item) for key, item in items if shows(key)]
    if not shown or (all_or_map and len(shown) < len(items)):
        return {MAP_KEY: len(items), EACH_KEY: _outline(items[0][1], depth + 1, budget, shows, all_or_map)}
    kept = shown[:OUTLINE_MAX_KEYS]
    outline = {key: _outline(item, depth + 1, budget, shows, all_or_map) for key, item in kept}
    if len(items) > len(kept):
        outline[CUT] = MORE_KEYS.format(count=len(items) - len(kept))
    return outline


def _sub_schemas(node: Dict[str, Any]) -> List[Any]:
    """The schemas one level inside a schema object: its properties, definitions, alternatives and items, and a
    schema under ``additionalProperties``."""
    found: List[Any] = []
    for keyword in SCHEMA_MAPS:
        if isinstance(node.get(keyword), dict):
            found.extend(node[keyword].values())
    for keyword in SCHEMA_LISTS:
        if isinstance(node.get(keyword), list):
            found.extend(node[keyword])
    for keyword in SCHEMA_ONES:
        child = node.get(keyword)
        found.extend(child if isinstance(child, list) else [child])
    return found


def schema_names(schema: Any) -> FrozenSet[str]:
    """Every property name a JSON Schema declares, wherever it sits: ``properties`` at any depth, under
    ``items``, ``anyOf``, ``oneOf``, ``allOf``, ``$defs`` or ``definitions``, and in a schema under
    ``additionalProperties``. Empty for ``{}`` or anything that is not an object. Bounded in depth and size."""
    names: Set[str] = set()
    pending: List[Tuple[Any, int]] = [(schema, 0)]
    visited = 0
    while pending and visited < SCHEMA_MAX_NODES:
        node, depth = pending.pop()
        visited += 1
        if not isinstance(node, dict) or depth > SCHEMA_MAX_DEPTH:
            continue
        properties = node.get(SCHEMA_PROPERTIES)
        if isinstance(properties, dict):
            names.update(key for key in properties if isinstance(key, str))
        pending.extend((child, depth + 1) for child in _sub_schemas(node))
    return frozenset(names)


def outline_names(outline: Any) -> FrozenSet[str]:
    """Every key of an outline core wrote itself (a named read's declared outline), at any depth."""
    names: Set[str] = set()
    pending: List[Any] = [outline]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            names.update(key for key in node if isinstance(key, str))
            pending.extend(node.values())
    return frozenset(names)


def sample_of(outline: Any) -> Any:
    """An empty answer of an outline core wrote itself: its objects and lists, one item in each list, and nothing in
    place of every value. A shape can be held against it when the read itself is not run."""
    if not isinstance(outline, dict):
        return None
    if LIST_KEY in outline and set(outline) <= {LIST_KEY, FIRST_KEY}:
        return [sample_of(outline[FIRST_KEY])] if FIRST_KEY in outline else []
    return {key: sample_of(item) for key, item in outline.items() if key != CUT}


def to_depth(outline: Any, levels: int) -> Any:
    """An outline cut to ``levels`` levels of objects and lists, ``CUT`` in place of what lies deeper; a new value."""
    if not isinstance(outline, dict):
        return outline
    if levels <= 0:
        return CUT
    return {key: to_depth(item, levels - 1) for key, item in outline.items()}


__all__ = [
    "OUTLINE_MAX_DEPTH", "OUTLINE_MAX_KEYS", "OUTLINE_MAX_NODES", "is_name_key", "outline_names", "outline_of",
    "outline_of_core_structure", "sample_of", "schema_names", "to_depth",
]
