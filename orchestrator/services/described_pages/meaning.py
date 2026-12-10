"""PRD-288 §11.4 — a page document checked against its module: every name it uses is one the module has.

Run on a document whose shape and tree passed. ``check_meaning`` refuses the first problem with
``PageRefused('name', sentence)`` naming where the document is, the component's id, the property and the name:

* every ``type`` (a component's, a tile's) is a record type the module declares (§11.1);
* every field a property names is a field of that type, of a kind the property takes: ``columns`` and ``fields``
  any field; ``filters`` a choice or boolean field; ``sort.by`` a text, number, date or datetime field, or
  ``created_at``; ``at`` a date or datetime field; ``title`` a text field; ``body`` a text or long_text field;
  ``of`` a record field;
* a ``where`` names choice, boolean, record or text fields, the ones the record routes filter on (§11.3), and each
  value fits its field: a choice is one of its choices, a boolean is true or false, a text is text of up to 500
  characters, a record is a record's id;
* no property that chooses or orders the records names a ``sensitive`` field: a ``filters`` entry, a key of a
  ``where`` (a list's or a tile's), ``sort.by``, an ``of`` (a list's or a timeline's: it filters on the field) and
  a timeline's ``at`` (it orders by the field). The records routes refuse to filter or sort on a sensitive field
  for a caller who is not served its value, so such a page would fail for that caller. A page may still SHOW a
  sensitive field (a column, a field of a Record or a RecordForm, a timeline's title or body): the server leaves
  its value out for whoever may not see it;
* ``open``, ``create`` and ``then`` are ids of the module's pages; a Button's ``action`` is an action the module
  declares;
* a Button's ``open`` that is a target (PRD-290 §5.6), ``{"room": {"field": f}}`` or ``{"ticket": {"field": f}}``,
  names a field of the record the page shows: the page has a Record or a RecordForm, and ``f`` is a field of each
  type they show, a text or room field for a room (a room's id) and a text or number field for a ticket (a ticket's
  id).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, FrozenSet, Mapping, Optional, Sequence, Tuple

from services.described_pages.catalogue import (
    COMPONENT_KEY, FIELD_KEY, ID_KEY, OPEN_KEY, OPEN_ROOM, OPEN_TICKET, RECORD_VIEWS,
)
from services.described_pages.errors import PageRefused
from services.module_host.errors import shown
from services.module_host.records.declared import Declared, Field, RecordType

NAME = "name"
TYPE_KEY = "type"
ANY_KIND: Optional[Tuple[str, ...]] = None
FILTER_KINDS = ("choice", "boolean")
SORT_KINDS = ("text", "number", "date", "datetime")
SORT_BY_CREATED = "created_at"
AT_KINDS = ("date", "datetime")
TITLE_KINDS = ("text",)
BODY_KINDS = ("text", "long_text")
OF_KINDS = ("record",)
WHERE_KINDS = ("choice", "boolean", "record", "text")
# The kinds of field a Button's target may name: a room's id is held as text or a room field; a ticket's an integer.
TARGET_KINDS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    OPEN_ROOM: ("text", "room"),
    OPEN_TICKET: ("text", "number"),
})
# A text field's longest value (§11.1).
TEXT_FIELD_MAX = 500

NO_TYPE = ("{where}: {prop} of the component {label} names the record type {value}, which the module does not "
           "declare.")
NO_FIELD = "{where}: {prop} of the component {label} names the field {value}, which the type {type} does not have."
WRONG_KIND = ("{where}: {prop} of the component {label} names the field {value}, a {kind} field: {prop} takes a "
              "{kinds} field.")
SORT_WRONG_KIND = ("{where}: sort.by of the component {label} names the field {value}, a {kind} field: a list is "
                   "sorted by a text, number, date or datetime field, or by created_at.")
BAD_VALUE = ("{where}: {prop} of the component {label} gives the field {value} a value that does not fit it: the "
             "value must be {fits}.")
SENSITIVE = ("{where}: {prop} of the component {label} names the field {value}, which is sensitive: a page may show "
             "a sensitive field but not filter or sort on it, because a viewer who may not see its value could not "
             "use the page.")
NO_PAGE = "{where}: {prop} of the component {label} names the page {value}, which the module does not have."
NO_ACTION = "{where}: action of the component {label} names the action {value}, which the module does not declare."
NO_RECORD_SHOWN = ("{where}: {prop} of the component {label} names a field of the record the page shows, and the page "
                   "shows none: add a Record or a RecordForm of the type that holds the field.")

FITS: Mapping[str, str] = MappingProxyType({
    "choice": "one of the field's choices",
    "boolean": "true or false",
    "text": f"text of up to {TEXT_FIELD_MAX} characters",
    "record": "the id of a record",
})


@dataclass(frozen=True)
class _Scope:
    """What a component is checked against: the module's declarations, its page ids, and where the document is."""

    declared: Declared
    page_ids: FrozenSet[str]
    where: str
    record_types: Tuple[str, ...] = ()  # the types the page's Record and RecordForm show, in order


@dataclass(frozen=True)
class _At:
    """One component being checked: the scope, its label in a refusal and its record type (None until known)."""

    scope: _Scope
    label: str
    record_type: Optional[RecordType] = None


def check_meaning(components: Sequence[Mapping[str, Any]], declared: Declared, page_ids: FrozenSet[str],
                  where: str) -> None:
    """Every name ``components`` use is the module's (module docstring); ``PageRefused('name')`` otherwise."""
    record_types = tuple(dict.fromkeys(item[TYPE_KEY] for item in components if item[COMPONENT_KEY] in RECORD_VIEWS))
    scope = _Scope(declared=declared, page_ids=page_ids, where=where, record_types=record_types)
    for item in components:
        check = _CHECKS.get(item[COMPONENT_KEY])
        if check is not None:
            check(item, _At(scope=scope, label=shown(item[ID_KEY])))


def _refuse(at: _At, message: str, **names: str) -> PageRefused:
    return PageRefused(NAME, message.format(where=at.scope.where, label=at.label, **names))


def _typed(item: Mapping[str, Any], at: _At, prop: str = TYPE_KEY) -> _At:
    """``at`` with the record type ``item["type"]`` names, once the module declares it. ``prop`` names the property
    in a refusal (a tile's is ``tiles[<n>].type``)."""
    record_type = at.scope.declared.type(item[TYPE_KEY])
    if record_type is None:
        raise _refuse(at, NO_TYPE, prop=prop, value=shown(item[TYPE_KEY]))
    return _At(scope=at.scope, label=at.label, record_type=record_type)


def _field(at: _At, prop: str, name: str, kinds: Optional[Tuple[str, ...]], *, selects: bool = False) -> Field:
    """The field ``name`` of ``at``'s type, of one of ``kinds`` (any kind when None). When the property ``selects``
    (it filters or orders the records), the field must not be sensitive."""
    field = at.record_type.field(name)
    if field is None:
        raise _refuse(at, NO_FIELD, prop=prop, value=shown(name), type=shown(at.record_type.name))
    if kinds is not None and field.type not in kinds:
        raise _refuse(at, WRONG_KIND, prop=prop, value=shown(name), kind=field.type, kinds=_words(kinds))
    if selects and field.sensitive:
        raise _refuse(at, SENSITIVE, prop=prop, value=shown(name))
    return field


def _words(kinds: Tuple[str, ...]) -> str:
    """``("a", "b", "c")`` as "a, b or c"."""
    return kinds[0] if len(kinds) == 1 else f"{', '.join(kinds[:-1])} or {kinds[-1]}"


def _fields(item: Mapping[str, Any], at: _At, prop: str, kinds: Optional[Tuple[str, ...]] = ANY_KIND, *,
            selects: bool = False) -> None:
    """Each name of the list ``item[prop]``, when given, is a field of ``kinds`` (not sensitive when it ``selects``)."""
    for name in item.get(prop, ()):
        _field(at, prop, name, kinds, selects=selects)


def _one_field(item: Mapping[str, Any], at: _At, prop: str, kinds: Tuple[str, ...], *, selects: bool = False) -> None:
    """``item[prop]``, when given, is a field of ``kinds`` (not sensitive when it ``selects``)."""
    if prop in item:
        _field(at, prop, item[prop], kinds, selects=selects)


def _fits(field: Field, value: Any) -> bool:
    """Whether ``value`` is one a ``where`` may give ``field`` (a field of ``WHERE_KINDS``)."""
    if field.type == "choice":
        return isinstance(value, str) and value in field.choices
    if field.type == "boolean":
        return isinstance(value, bool)
    if field.type == "text":
        return isinstance(value, str) and len(value) <= TEXT_FIELD_MAX
    return isinstance(value, str) and _is_record_id(value)


def _is_record_id(value: str) -> bool:
    """A record's id is a UUID (``module_records.id``)."""
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


def _where(where_map: Optional[Mapping[str, Any]], at: _At, prop: str) -> None:
    """Each key of ``where_map`` is a field ``where`` takes, not sensitive, and its value fits the field."""
    for name, value in (where_map or {}).items():
        field = _field(at, prop, name, WHERE_KINDS, selects=True)
        if not _fits(field, value):
            raise _refuse(at, BAD_VALUE, prop=prop, value=shown(name), fits=FITS[field.type])


def _page(item: Mapping[str, Any], at: _At, prop: str) -> None:
    """``item[prop]``, when given, is one of the module's page ids."""
    if prop in item and item[prop] not in at.scope.page_ids:
        raise _refuse(at, NO_PAGE, prop=prop, value=shown(item[prop]))


# --------------------------------------------------------------------------- each component


def _tiles(item: Mapping[str, Any], at: _At) -> None:
    for index, tile in enumerate(item["tiles"]):
        typed = _typed(tile, at, f"tiles[{index}].type")
        _where(tile.get("where"), typed, f"tiles[{index}].where")


def _record_list(item: Mapping[str, Any], at: _At) -> None:
    typed = _typed(item, at)
    _fields(item, typed, "columns")
    _fields(item, typed, "filters", FILTER_KINDS, selects=True)
    _where(item.get("where"), typed, "where")
    _one_field(item, typed, "of", OF_KINDS, selects=True)
    _sort(item, typed)
    _page(item, typed, "open")
    _page(item, typed, "create")


def _sort(item: Mapping[str, Any], at: _At) -> None:
    """``sort.by`` is ``created_at`` or a field a list can be ordered by."""
    if "sort" not in item or item["sort"]["by"] == SORT_BY_CREATED:
        return
    name = item["sort"]["by"]
    field = _field(at, "sort.by", name, ANY_KIND, selects=True)
    if field.type not in SORT_KINDS:
        raise _refuse(at, SORT_WRONG_KIND, value=shown(name), kind=field.type)


def _record(item: Mapping[str, Any], at: _At) -> None:
    _fields(item, _typed(item, at), "fields")


def _record_form(item: Mapping[str, Any], at: _At) -> None:
    typed = _typed(item, at)
    _fields(item, typed, "fields")
    _page(item, typed, "then")


def _timeline(item: Mapping[str, Any], at: _At) -> None:
    typed = _typed(item, at)
    _one_field(item, typed, "at", AT_KINDS, selects=True)
    _one_field(item, typed, "title", TITLE_KINDS)
    _one_field(item, typed, "body", BODY_KINDS)
    _one_field(item, typed, "of", OF_KINDS, selects=True)


def _button(item: Mapping[str, Any], at: _At) -> None:
    if "action" in item and at.scope.declared.action(item["action"]) is None:
        raise _refuse(at, NO_ACTION, value=shown(item["action"]))
    if isinstance(item.get(OPEN_KEY), Mapping):
        _target(item[OPEN_KEY], at)
        return
    _page(item, at, OPEN_KEY)


def _target(target: Mapping[str, Any], at: _At) -> None:
    """The one target names a field, of the kind it takes, of every type the page's Record and RecordForm show."""
    kind, named = next(iter(target.items()))
    prop = f"{OPEN_KEY}.{kind}.{FIELD_KEY}"
    if not at.scope.record_types:
        raise _refuse(at, NO_RECORD_SHOWN, prop=prop)
    for type_name in at.scope.record_types:
        record_type = at.scope.declared.type(type_name)
        if record_type is not None:  # an undeclared type is refused by its own component's check
            _field(_At(scope=at.scope, label=at.label, record_type=record_type), prop, named[FIELD_KEY],
                   TARGET_KINDS[kind])


# The components that name something of the module; Stack, Columns, Heading and Text name nothing.
_CHECKS: Mapping[str, Callable[[Mapping[str, Any], _At], None]] = MappingProxyType({
    "Tiles": _tiles,
    "RecordList": _record_list,
    "Record": _record,
    "RecordForm": _record_form,
    "Timeline": _timeline,
    "Button": _button,
})


__all__ = ["FILTER_KINDS", "SORT_BY_CREATED", "SORT_KINDS", "WHERE_KINDS", "check_meaning"]
