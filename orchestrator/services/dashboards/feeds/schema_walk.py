"""PRD-300 §5.9 (16 Dec 2026): walking the JSON Schema the action cache keeps for an action. Pure.

A catalogue schema names its parts through ``$ref`` (``#/$defs/Row``) and ``anyOf``/``oneOf`` with a null beside the
real one, so its fields are not where a reader first looks. This module reads one node at a time:

* ``variants(root, node)`` is every plain schema a node may be: references followed, alternatives listed, nothing
  (``null``) left out, an ``allOf`` joined into one, and what a node says of itself beside them kept;
* ``fields_of`` and ``items_of`` are the fields of an object and the schema of a list's items, over those variants;
* ``names_nothing`` is true where the provider does not say what a part holds: a field read there is neither right
  nor wrong by the schema;
* ``answer_node`` is the part a feed reads. A stored output schema describes Composio's envelope (``data``,
  ``successful``, ``error``), and a feed's answer is what is inside ``data`` (``recipes.toolkit.output_of``);
* ``declares(root, node, pointer)`` says whether a JSON Pointer is a field by the schema: True, False, or None when
  the schema does not say.

Every walk is bounded, so a schema that refers to itself ends. Nothing here reads an answer.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from services.dashboards.shapes.pointers import LIST_INDEX, MISSING, read_pointer, segments_of

REF, PROPERTIES, ITEMS, ADDITIONAL, TYPE = "$ref", "properties", "items", "additionalProperties", "type"
ALTERNATIVES, ALL_OF = ("anyOf", "oneOf"), "allOf"
REQUIRED = "required"
NULL, OBJECT, ARRAY = "null", "object", "array"
ENVELOPE_DATA, ENVELOPE_MARKS = "data", ("successful", "error")
VARIANTS_MAX = 12       # the most plain schemas one node is read as
STEPS_MAX = 120         # the most references, alternatives and joined parts followed for one node

Schema = Mapping[str, Any]
Steps = Iterator[int]
# A part of a schema that was not read within the bounds: it says nothing, so what holds it is open.
UNREAD: Schema = MappingProxyType({})


def _types(schema: Schema) -> Tuple[str, ...]:
    """The types a schema gives, null left out."""
    named = schema.get(TYPE)
    listed = named if isinstance(named, list) else [named]
    return tuple(name for name in listed if isinstance(name, str) and name != NULL)


def _required(schema: Schema) -> Tuple[str, ...]:
    """The names of the fields a schema says are always there."""
    named = schema.get(REQUIRED)
    return tuple(name for name in named if isinstance(name, str)) if isinstance(named, list) else ()


def _joined(root: Schema, parts: List[Any], steps: Steps) -> Schema:
    """An ``allOf`` as one schema: the fields and items of every part, open when a part is (or could not be read)."""
    read = [variants(root, part, steps) for part in parts]
    every = tuple(schema for one in read for schema in one)
    fields, items = fields_of(every), items_of(every)
    always = [name for one in read if len(one) == 1 for name in _required(one[0])]
    return {TYPE: OBJECT if fields else type_of(every) or OBJECT, **({REQUIRED: always} if always else {}),
            **({PROPERTIES: fields} if fields else {}), **({ITEMS: items} if items is not None else {}),
            **({ADDITIONAL: True} if any(map(names_nothing, read)) else {})}


def _target(root: Schema, schema: Schema) -> Any:
    """What a ``$ref`` inside the same document points at, or nothing."""
    ref = schema[REF]
    found = read_pointer(root, ref[1:]) if isinstance(ref, str) and ref.startswith("#") else MISSING
    return None if found is MISSING else found


def _beside(schema: Schema, keyword: str) -> List[Any]:
    """What ``schema`` says of itself beside ``keyword`` (its own fields or items), as a schema, or nothing."""
    own = {key: value for key, value in schema.items() if key != keyword}
    return [own] if PROPERTIES in own or ITEMS in own else []


def _opened(root: Schema, schema: Schema, steps: Steps) -> Tuple[List[Any], Optional[Schema]]:
    """One step into ``schema``: the schemas it stands for, still to be read, and itself when it is a plain one."""
    if REF in schema:
        return [_target(root, schema), *_beside(schema, REF)], None
    if isinstance(schema.get(ALL_OF), list):
        parts = [*schema[ALL_OF], *_beside(schema, ALL_OF)]
        return (parts, None) if len(parts) == 1 else ([], _joined(root, parts, steps))
    keyword = next((word for word in ALTERNATIVES if isinstance(schema.get(word), list)), None)
    if keyword is not None:
        return [*schema[keyword], *_beside(schema, keyword)], None
    return [], None if schema.get(TYPE) == NULL else schema


def variants(root: Schema, node: Any, steps: Optional[Steps] = None) -> Tuple[Schema, ...]:
    """Every plain schema ``node`` may be (module docstring), in the schema's order. ``steps`` is what is left of one
    reading's steps, shared by everything read inside it, so the work is bounded whatever the schema says. When some
    is left unread, the last one is ``UNREAD``, so a field only named there is never said not to exist."""
    left = iter(range(STEPS_MAX)) if steps is None else steps
    pending: List[Any] = [node]
    found: List[Schema] = []
    while pending and len(found) < VARIANTS_MAX and next(left, None) is not None:
        schema, *pending = pending
        if not isinstance(schema, Mapping):
            continue
        more, plain = _opened(root, schema, left)
        pending = [*more, *pending]
        if plain is not None:
            found.append(plain)
    return tuple(found) if not pending else (*found, UNREAD)


def fields_of(schemas: Tuple[Schema, ...]) -> Dict[str, Any]:
    """The named fields of an object over its variants, the ones the schema says are always there first. A field that
    variants describe differently is any of those."""
    declared: Dict[str, List[Any]] = {}
    for schema in schemas:
        named = schema.get(PROPERTIES)
        for name, child in (named.items() if isinstance(named, Mapping) else ()):
            forms = declared.setdefault(name, [])
            if child not in forms:
                forms.append(child)
    fields = {name: forms[0] if len(forms) == 1 else {ALTERNATIVES[0]: forms} for name, forms in declared.items()}
    always = {name for schema in schemas for name in _required(schema)}
    return {**{name: fields[name] for name in fields if name in always}, **fields}


def items_of(schemas: Tuple[Schema, ...]) -> Optional[Any]:
    """The schema of a list's items, ``{}`` for a list that does not describe them, or None when it is no list. Items
    that variants describe differently are any of those."""
    lists = [schema.get(ITEMS) for schema in schemas if ARRAY in _types(schema) or ITEMS in schema]
    forms = [items if isinstance(items, Mapping) else {} for items in lists]
    if not forms:
        return None
    return forms[0] if all(items == forms[0] for items in forms) else {ALTERNATIVES[0]: forms}


def names_nothing(schemas: Tuple[Schema, ...]) -> bool:
    """Whether the provider leaves open what this part holds: no type, an object without named fields, or one that
    says it may hold more."""
    def is_open(schema: Schema) -> bool:
        if not _types(schema) and PROPERTIES not in schema and ITEMS not in schema:
            return True
        more = schema.get(ADDITIONAL)
        is_object = OBJECT in _types(schema) or PROPERTIES in schema
        return more is True or isinstance(more, Mapping) or (is_object and not schema.get(PROPERTIES))

    return not schemas or any(is_open(schema) for schema in schemas)


def type_of(schemas: Tuple[Schema, ...]) -> Optional[str]:
    """The first type the variants give (``string``, ``integer``, …), or None."""
    return next((name for schema in schemas for name in _types(schema)), None)


def answer_node(schema: Any) -> Tuple[Schema, Any]:
    """``(root, node)``: an output schema and the part of it a feed's answer is (module docstring)."""
    if not isinstance(schema, Mapping):
        return {}, {}
    fields = fields_of(variants(schema, schema))
    if ENVELOPE_DATA in fields and any(mark in fields for mark in ENVELOPE_MARKS):
        return schema, fields[ENVELOPE_DATA]
    return schema, schema


def _with_the_unread(schemas: Tuple[Schema, ...], child: Any) -> Any:
    """``child``, open when its parent was not read whole: what was left unread may describe it further."""
    return {ALTERNATIVES[0]: [child, UNREAD]} if any(schema is UNREAD for schema in schemas) else child


def step_into(root: Schema, node: Any, segment: str) -> Tuple[Optional[bool], Any]:
    """``(known, child)`` one segment down: True with the child's schema, False when the schema has no such part, or
    None when it does not say."""
    schemas = variants(root, node)
    fields = fields_of(schemas)
    if segment in fields:
        return True, _with_the_unread(schemas, fields[segment])
    items = items_of(schemas)
    if items is not None and LIST_INDEX.fullmatch(segment) is not None:
        return True, _with_the_unread(schemas, items)
    return (None if names_nothing(schemas) else False), None


def node_at(root: Schema, node: Any, pointer: str) -> Tuple[Optional[bool], Any]:
    """``(known, schema)`` at ``pointer`` below ``node``, as ``step_into`` says it."""
    for segment in segments_of(pointer):
        known, node = step_into(root, node, segment)
        if not known:
            return known, None
    return True, node


def declares(root: Schema, node: Any, pointer: str) -> Optional[bool]:
    """Whether ``pointer`` is a field by the schema: True, False, or None when the schema does not say."""
    return node_at(root, node, pointer)[0]


__all__ = ["answer_node", "declares", "fields_of", "items_of", "names_nothing", "node_at", "step_into", "type_of",
           "variants"]
