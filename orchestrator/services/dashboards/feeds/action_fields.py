"""PRD-300 §5.9 (16 Dec 2026): an app action's parameters and fields as whoever makes a dashboard can use them. Pure.

The action cache keeps the provider's JSON Schemas, which can be tens of thousands of characters of references. Whoever
makes a dashboard (a person's Auto, an agent, a server key) needs two things from them, and gets them here ready to
write into a feed:

* ``input_listing(schema)``: each parameter by name, the required ones first::

      {"property": {"type": "text", "required": true, "what": "...", "example": "properties/123"}}

  with ``allowed``, ``default``, ``from``, ``to`` and ``fields`` (an object's or a list item's own names) when the
  schema gives them.
* ``output_listing(schema)``: what the answer holds, as JSON Pointers a shape takes as they are::

      {"rows": {"/rows": {"/dimensionValues/0/value": "text"}}, "fields": {"/rowCount": "number"}}

  A key of ``rows`` is a shape's ``rows``, and the paths under it are read from one row (a ``field``, a ``by``, a
  column). ``fields`` are outside every list: a ``value`` shape's ``field``. A list inside a row is read by place, so
  ``/0/`` is its first item. ``fields_left_out`` counts the paths a long answer has and the listing does not show.

``tightened(entry, limits)`` makes a listed action shorter, for an answer that must fit a chat turn. Only names, types
and the provider's own catalogue text are ever here, never an answer.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from itertools import islice
from typing import Any, Deque, Dict, List, Mapping, Optional, Tuple

from services.dashboards.feeds.schema_walk import (
    Schema, answer_node, fields_of, items_of, node_at, type_of, variants,
)
from services.dashboards.shapes.outline import is_name_key

INPUT, OUTPUT = "input", "output"
ROWS, FIELDS, LEFT_OUT = "rows", "fields", "fields_left_out"
WHAT, EXAMPLE = "what", "example"
TYPE_WORDS = {"string": "text", "integer": "number", "number": "number", "boolean": "true or false",
              "object": "object", "array": "list"}
ANY = "any"
DEPTH_MAX = 6           # how many steps below a row (or the answer) a path is followed
SCANNED_MAX = 600       # the most paths one list (or the answer) is read for
NODES_MAX = 1000        # the most parts of a schema opened for one list (or the answer)
LISTS_MAX = 20          # the most lists of an answer whose rows are read, and as many inside their first items
INNER_MAX = 60          # the most names listed inside one parameter
ALLOWED_MAX = 30
VALUE_MAX = 400         # the longest example, default or allowed value listed, in characters of JSON
ELLIPSIS = "…"

Paths = Dict[str, str]


@dataclass(frozen=True)
class Limits:
    """How much of one action is listed: characters of a parameter's description, lists, and paths in each."""

    what: int
    lists: int
    paths: int
    examples: bool = True


# The first is what the service gives; the rest, in order, are tried when one action does not fit an answer.
LIMITS: Tuple[Limits, ...] = (Limits(400, 8, 60), Limits(200, 6, 40), Limits(110, 4, 30), Limits(60, 3, 20),
                              Limits(0, 2, 12, examples=False))


def word_of(root: Schema, node: Any) -> str:
    """A part's type in one or two words: text, number, true or false, object, or a list of one of them."""
    schemas = variants(root, node)
    items = items_of(schemas)
    if items is None:
        return TYPE_WORDS.get(type_of(schemas) or "", ANY)
    inner = TYPE_WORDS.get(type_of(variants(root, items)) or "", ANY)
    return "list" if inner == ANY else f"list of {inner}"


# ── what an action answers ───────────────────────────────────────────────────


def _escaped(name: str) -> str:
    return name.replace("~", "~0").replace("/", "~1")


def _paths(root: Schema, start: Any, through_lists: bool) -> Tuple[Paths, List[Tuple[str, Any]]]:
    """``(paths, lists)`` below ``start``, the nearest first: each path's type, and each list met with its items'
    schema. With ``through_lists`` a list is also read through its first item (a row's own lists). At most
    ``NODES_MAX`` parts are opened, so a schema that fans out or refers to itself ends."""
    queue: Deque[Tuple[str, Any, int]] = deque([("", start, 0)])
    paths: Paths = {}
    lists: List[Tuple[str, Any]] = []
    room = NODES_MAX
    while queue and len(paths) < SCANNED_MAX:
        pointer, node, depth = queue.popleft()
        schemas = variants(root, node)
        items, fields = items_of(schemas), fields_of(schemas)
        if items is not None:
            lists.append((pointer, items))
            if through_lists and depth < DEPTH_MAX:
                queue.append((f"{pointer}/0", items, depth + 1))
        elif fields and depth < DEPTH_MAX:
            below = [(f"{pointer}/{_escaped(name)}", child, depth + 1)
                     for name, child in islice(fields.items(), room) if is_name_key(name)]
            room -= len(below)
            queue.extend(below)
        else:
            paths[pointer] = word_of(root, node)
    return paths, lists


def _holds_a_list(root: Schema, items: Any) -> bool:
    """Whether each item is an object with a list in it, as a report among reports is."""
    return any(items_of(variants(root, child)) is not None for child in fields_of(variants(root, items)).values())


def _row_lists(root: Schema, lists: List[Tuple[str, Any]]) -> Dict[str, Paths]:
    """The paths of a row for each list a shape can read: the answer's own lists, then a list inside the first item
    of one when its own items hold lists (``/reports/0/rows``)."""
    found: Dict[str, Paths] = {}
    inner: Dict[str, Paths] = {}
    for pointer, items in lists[:LISTS_MAX]:
        found[pointer], nested = _paths(root, items, through_lists=True)
        for below, its_items in nested:
            if len(inner) < LISTS_MAX and "/0" not in below and _holds_a_list(root, its_items):
                inner[f"{pointer}/0{below}"] = _paths(root, its_items, through_lists=True)[0]
    return {**found, **inner}


def output_listing(schema: Any, limits: Limits = LIMITS[0]) -> Dict[str, Any]:
    """What the action answers, as the paths a shape takes (module docstring); ``{}`` when the schema names
    nothing."""
    root, node = answer_node(schema)
    fields, lists = _paths(root, node, through_lists=False)
    named = {pointer: word for pointer, word in fields.items() if pointer}
    rows = {pointer: {path: word for path, word in paths.items() if path or word not in (ANY, "object")}
            for pointer, paths in _row_lists(root, lists).items()}
    return _cut_output({ROWS: rows, FIELDS: named}, limits)


def _cut_output(output: Mapping[str, Any], limits: Limits) -> Dict[str, Any]:
    """``output`` within ``limits``, with how many paths are left out in all; an empty part is not listed."""
    rows, fields = output.get(ROWS) or {}, output.get(FIELDS) or {}
    kept_rows = {pointer: dict(list(paths.items())[:limits.paths])
                 for pointer, paths in list(rows.items())[:limits.lists]}
    kept_fields = dict(list(fields.items())[:limits.paths])
    cut = (int(output.get(LEFT_OUT) or 0) + len(fields) - len(kept_fields)
           + sum(len(paths) for paths in rows.values()) - sum(len(paths) for paths in kept_rows.values()))
    return {**({ROWS: kept_rows} if kept_rows else {}), **({FIELDS: kept_fields} if kept_fields else {}),
            **({LEFT_OUT: cut} if cut else {})}


def row_paths(schema: Any, rows: Optional[str]) -> Tuple[str, ...]:
    """Every path the schema names in one row of the list at ``rows`` (or, with None, in the answer itself)."""
    root, node = answer_node(schema)
    known, at = node_at(root, node, rows or "")
    if not known:
        return ()
    items = items_of(variants(root, at)) if rows is not None else at
    return tuple(path for path in _paths(root, items, through_lists=True)[0] if path)


def list_paths(schema: Any) -> Tuple[str, ...]:
    """Every list of the answer a shape's ``rows`` may point at."""
    root, node = answer_node(schema)
    return tuple(_row_lists(root, _paths(root, node, through_lists=False)[1]))


# ── what an action takes ─────────────────────────────────────────────────────


def _cut_text(text: Any, most: int) -> str:
    """``text`` as one line of at most ``most`` characters."""
    line = " ".join(str(text or "").split())
    return line if len(line) <= most else line[:max(most - len(ELLIPSIS), 0)].rstrip() + (ELLIPSIS if most else "")


def _is_short(value: Any) -> bool:
    """Whether a value of the provider's is short enough to list whole: a cut one would be a wrong one."""
    return len(json.dumps(value, default=str)) <= VALUE_MAX


def _example(node: Schema, is_list: bool) -> Dict[str, Any]:
    """The provider's first example of a parameter. A list's examples are its items, so one is given in a list."""
    examples = node.get("examples")
    if not isinstance(examples, list) or not examples or not _is_short(examples[0]):
        return {}
    first = examples[0]
    return {EXAMPLE: [first] if is_list and not isinstance(first, list) else first}


def _allowed(schemas: Tuple[Schema, ...]) -> Dict[str, Any]:
    """The values a parameter takes when the schema lists them, and the numbers it goes from and to."""
    listed = next((schema["enum"] for schema in schemas if isinstance(schema.get("enum"), list)), None)
    bounds = {word: schema[keyword] for schema in schemas
              for word, keyword in (("from", "minimum"), ("to", "maximum")) if keyword in schema}
    allowed = [value for value in (listed or ())[:ALLOWED_MAX] if _is_short(value)]
    return {**({"allowed": allowed} if allowed else {}), **bounds}


def _parameter(root: Schema, node: Any, required: bool, limits: Limits) -> Dict[str, Any]:
    """One parameter as ``input_listing`` gives it."""
    schemas = variants(root, node)
    own = node if isinstance(node, Mapping) else {}
    items = items_of(schemas)
    inner = variants(root, items) if items is not None else schemas
    fields = {name: word_of(root, child) for name, child in islice(fields_of(inner).items(), INNER_MAX)}
    described = own.get("description") or next((schema.get("description") for schema in schemas), None)
    default = own.get("default")
    return {"type": word_of(root, node), **({"required": True} if required else {}),
            **({WHAT: _cut_text(described, limits.what)} if described else {}), **_allowed(inner),
            **({"default": default} if default is not None and _is_short(default) else {}), **_example(own, items is not None),
            **({FIELDS: fields} if fields else {})}


def input_listing(schema: Any, limits: Limits = LIMITS[0]) -> Dict[str, Dict[str, Any]]:
    """The action's parameters by name, the required ones first (module docstring); ``{}`` when it names none."""
    if not isinstance(schema, Mapping):
        return {}
    schemas = variants(schema, schema)
    required = {name for one in schemas if isinstance(one.get("required"), list) for name in one["required"]
                if isinstance(name, str)}
    return {name: _parameter(schema, node, name in required, limits) for name, node in fields_of(schemas).items()}


# ── fitting an answer ────────────────────────────────────────────────────────


def _tight_parameter(parameter: Mapping[str, Any], limits: Limits) -> Dict[str, Any]:
    kept = {key: value for key, value in parameter.items() if key not in (WHAT, EXAMPLE)}
    what = {WHAT: _cut_text(parameter[WHAT], limits.what)} if limits.what and WHAT in parameter else {}
    example = {EXAMPLE: parameter[EXAMPLE]} if limits.examples and EXAMPLE in parameter else {}
    return {**kept, **what, **example}


def tightened(entry: Mapping[str, Any], limits: Limits) -> Dict[str, Any]:
    """A listed action with its ``input`` and ``output`` cut to ``limits``; a new dict."""
    return {**entry, INPUT: {name: _tight_parameter(parameter, limits)
                             for name, parameter in (entry.get(INPUT) or {}).items()},
            OUTPUT: _cut_output(entry.get(OUTPUT) or {}, limits)}


__all__ = ["INPUT", "LIMITS", "Limits", "OUTPUT", "input_listing", "list_paths", "output_listing", "row_paths",
           "tightened", "word_of"]
