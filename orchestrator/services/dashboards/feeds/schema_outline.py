"""PRD-300 D7 (since 23 Dec 2026): the outline of an action's answer as its stored output schema declares it. Pure.

A server key or an agent builds a dashboard from outlines and never sees a figure. An outline read off the answer
(``shapes.outline.outline_of``) differs with what the answer holds even with its counts taken out: an empty list has
no ``first``, an empty map no ``each``, a field the answer left out is not there and a field that is null reads
``nothing``. Each of those says whether anything matched. So a key or an agent is given this outline instead, the
same whatever came back:

* the part a feed reads (``schema_walk.answer_node``: inside Composio's envelope);
* an object is its declared fields of a field name's form (``is_name_key``), past ``OUTLINE_MAX_KEYS`` counted by the
  schema, never by the answer; one with no declared field is a map, ``{"map": "…", "each": <its entries' outline>}``
  when the schema describes its entries, else ``{"map": "…"}``;
* a list is ``{"list": "…", "first": <its items' outline>}``, the items' outline there even when the schema does
  not describe them (``"…"``);
* a value is its type's name (``text``, ``number``, ``boolean``); anything the schema does not say is ``"…"``.

References, alternatives and ``allOf`` are read as ``schema_walk`` reads them; depth and size are bounded as an
answer's outline is.
"""
from __future__ import annotations

from typing import Any, List, Mapping, Optional

from services.dashboards.feeds.schema_walk import (
    ADDITIONAL, OBJECT, answer_node, fields_of, items_of, type_of, variants,
)
from services.dashboards.shapes.outline import (
    CUT, EACH_KEY, FIRST_KEY, LIST_KEY, MAP_KEY, MORE_KEYS, OUTLINE_MAX_DEPTH, OUTLINE_MAX_KEYS, OUTLINE_MAX_NODES,
    is_name_key,
)
from services.dashboards.shapes.values import BOOLEAN, NUMBER, TEXT

TYPE_NAMES = {"string": TEXT, "integer": NUMBER, "number": NUMBER, "boolean": BOOLEAN}


def declared_outline(schema: Any) -> Optional[Any]:
    """The outline an answer to the action has by its output ``schema`` (module docstring); None with no schema."""
    if not isinstance(schema, Mapping) or not schema:
        return None
    root, node = answer_node(schema)
    return _outline(root, node, 1, [OUTLINE_MAX_NODES])


def _outline(root: Mapping[str, Any], node: Any, depth: int, left: List[int]) -> Any:
    """The outline of the part ``node`` of ``root`` at ``depth``; ``left`` is what is left of one outline's nodes."""
    schemas = variants(root, node)
    fields, items = fields_of(schemas), items_of(schemas)
    kind = type_of(schemas)
    if not fields and items is None and kind != OBJECT:
        return TYPE_NAMES.get(kind or "", CUT)
    left[0] -= 1
    if depth > OUTLINE_MAX_DEPTH or left[0] < 0:
        return CUT
    if fields:
        return _object(root, fields, depth, left)
    if items is not None:
        return {LIST_KEY: CUT, FIRST_KEY: _outline(root, items, depth + 1, left)}
    return _map(root, schemas, depth, left)


def _object(root: Mapping[str, Any], fields: Mapping[str, Any], depth: int, left: List[int]) -> Any:
    """An object's declared fields, each with its outline, and how many more the schema names."""
    names = [name for name in fields if is_name_key(name)]
    if not names:
        return {MAP_KEY: CUT}
    kept = names[:OUTLINE_MAX_KEYS]
    outline = {name: _outline(root, fields[name], depth + 1, left) for name in kept}
    if len(names) > len(kept):
        outline[CUT] = MORE_KEYS.format(count=len(names) - len(kept))
    return outline


def _map(root: Mapping[str, Any], schemas: Any, depth: int, left: List[int]) -> Any:
    """An object the schema names no field of: a map, with its entries' outline when the schema describes them."""
    entries = next((schema[ADDITIONAL] for schema in schemas if isinstance(schema.get(ADDITIONAL), Mapping)), None)
    if entries is None:
        return {MAP_KEY: CUT}
    return {MAP_KEY: CUT, EACH_KEY: _outline(root, entries, depth + 1, left)}


__all__ = ["declared_outline"]
