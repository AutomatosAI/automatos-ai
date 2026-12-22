"""PRD-288 §11.1 (D34, D35, D37, D38) — a module's record types and actions, read from its ``records`` files.

Each file of a ``records`` data part is one ``automatos-records/v1`` document. ``declared_of`` reads every one,
in the manifest's order, in two steps, as ``manifest.py`` reads a manifest:

* its **shape**, with the bundle format's spec helpers (``marketplace_bundles.schema``) and ``check_value``,
  which refuses a key the format does not have at any depth, a wrong type and every cap; the refusal keeps the
  format's own message, after the file's path;
* its **meaning**: each name on its grammar; a type's and an action's name once in the module, across all its
  records files, and a field's once in its type and never one a record keeps for itself (``id``, ``type``,
  ``created_at``, ``updated_at``); ``title`` names a ``text`` field; ``choices`` only on a
  ``choice`` field and ``of`` only on a ``record`` one, naming a type of this module; each key a name the
  manifest's ``permissions`` lists as ``<module id>:<name>``; ``remove_after_days`` not less than
  ``keep_days``; 30 types and 30 actions in the module; an action names a type of the module and sets at least
  one of its fields, each value fitting its field (a null only on a field that is not required), never a
  ``maker`` field;
* a field's ``written_by`` and ``default`` (PRD-290 US-204): a ``default`` fits its field (``stored_value``); a
  field that is required and ``written_by`` the module has a default, or nobody but the module could make a
  record of its type; a ``maker`` field is never required, never ``written_by`` and has no default.

The first problem is ``ManifestRefused("records", sentence)`` naming the file and the name that broke the rule.

``declared_for(package)`` reads a stored package's declarations. A package's ``files`` column is deferred and
touching it loads every file's text, so each module's last result is kept in a small bounded map, served while
the stored manifest is unchanged (the manifest lists each file's sha256, and the files were checked against
them when stored, so an equal manifest means equal files). ``clear_cache`` forgets them (tests).
"""
from __future__ import annotations

import copy
import json
import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

from core.models.module_host import ModulePackage
from services.marketplace_bundles.errors import BundleError
from services.marketplace_bundles.schema import choice, flag, listing, named, number, obj, scalars, text
from services.marketplace_bundles.validate import check_value
from services.module_host.errors import ManifestRefused, shown
from services.module_host.ids import KEY_SEPARATOR
from services.module_host.manifest import Manifest
from services.module_host.manifest_cache import parsed_manifest
from services.module_host.records.fields import (
    FIELD_CHOICE, FIELD_MAKER, FIELD_RECORD, FIELD_ROOM, FIELD_TEXT, FIELD_TYPES, WRITTEN_BY_MODULE, Field, Unfit,
    stored_value,
)

logger = logging.getLogger(__name__)

RECORDS_FORMAT = "automatos-records/v1"
RECORDS_SOCKET = "records"
REFUSAL_CODE = "records"
NAME_PATTERN = r"[a-z][a-z0-9_]{0,31}"
NAME_MAX = 32
LABEL_MAX = 60
KEY_NAME_MAX = 32
FIELD_TYPE_MAX = 16
CHOICES_MAX = 50
CHOICE_MAX = 60
CONFIRM_MAX = 200
DAYS_MIN, DAYS_MAX = 1, 36_500
TYPES_MAX = 30
ACTIONS_MAX = 30
FIELDS_MAX = 40
# A record's own keys in its answer (``{id, type, data, ..., created_at, updated_at}``) and its own sort: never a
# field's name, so ``sort=created_at`` always means the record's own time.
RESERVED_FIELD_NAMES = frozenset({"id", "type", "created_at", "updated_at"})
DEFAULT_READ_KEY = "read"
DEFAULT_CHANGE_KEY = "manage"
DECLARED_CACHE_SIZE = 512
WHERE = "document"
_NAME = re.compile(NAME_PATTERN)

NOT_JSON = "The records file {path} is not a JSON document."
NOT_GIVEN = "The records file {path} is not among the package's files."
OFF_FORMAT = "The records file {path} is off the format automatos-records/v1: {problem}"
NOT_A_NAME = ("The records file {path} names a {what} {name}: a name is a lower-case letter, then up to 31 "
              "lower-case letters, digits or underscores.")
NAMED_TWICE = "The records file {path} declares the {what} {name} a second time: each appears once in {scope}."
TOO_MANY = "The module declares {count} {what} across its records files, and a module has at most {limit}."
NOT_A_FIELD_TYPE = "The records file {path} gives the field {name} of {owner} the type {value}: use one of {allowed}."
CHOICES_ONLY = ("The records file {path} gives the field {name} of {owner} choices it cannot use: a choice field "
                "lists 1 to 50 different choices, and no other field lists any.")
OF_ONLY = ("The records file {path} gives the field {name} of {owner} an 'of' it cannot use: a record field names "
           "the type it points at, and no other field names one.")
NOT_A_TYPE = "The records file {path} names the record type {value}, which this module does not declare."
NOT_A_TITLE = "The records file {path} gives the record type {owner} the title {value}, which is not one of its text fields."
KEY_NOT_LISTED = ("The records file {path} guards {owner} with the key {value}, which the manifest's permissions "
                  "do not list as {key}.")
REMOVED_BEFORE_KEPT = ("The records file {path} removes {owner} records after {remove} days but keeps them for {keep}: "
                       "remove_after_days is not less than keep_days.")
RESERVED_NAME = ("The records file {path} names a field of {owner} {name}, a name a record keeps for itself: a field "
                 "is never called id, type, created_at or updated_at.")
SETS_NOTHING = "The records file {path} has the action {name}, which sets no field: an action sets at least one."
NOT_A_FIELD = "The records file {path} has the action {name} set {value}, which is not a field of {owner}."
SET_REQUIRED_EMPTY = "The records file {path} has the action {name} empty the field {value}, which {owner} requires."
SET_UNFIT = "The records file {path} has the action {name} set the field {value} to a value that does not fit: it {reason}."
SET_MAKER = ("The records file {path} has the action {name} set the field {value}, a maker field: core fills it when "
             "a record is made, and nothing sets it.")
SET_ROOM = ("The records file {path} has the action {name} set the field {value}, a room field: core fills it when a "
            "record is made in a room, and nothing sets it.")
MAKER_RULES = ("The records file {path} declares the maker field {name} of {owner} with {what}: core fills a maker "
               "field from whoever makes the record, so it is never required, never written_by and has no default.")
ROOM_RULES = ("The records file {path} declares the room field {name} of {owner} with {what}: core fills a room "
              "field when a record is made in a room, so it is never required, never written_by and has no default.")
DEFAULT_NULL = "is null, and a default is a value"

DEFAULT_UNFIT = "The records file {path} gives the field {name} of {owner} a default that does not fit: it {reason}."
NEEDS_DEFAULT = ("The records file {path} makes the field {name} of {owner} required and written_by module with no "
                 "default: give it a default, or nobody but the module could make a {owner} record.")

NAME = text(NAME_MAX, min_len=1)
LABEL = text(LABEL_MAX, min_len=1)
DAYS = number(DAYS_MAX, min_value=DAYS_MIN, integer=True)
FIELD_SPEC = obj({
    "name": NAME, "label": LABEL, "type": text(FIELD_TYPE_MAX, min_len=1), "required": flag(), "sensitive": flag(),
    "choices": listing(text(CHOICE_MAX, min_len=1), CHOICES_MAX, min_items=1), "of": NAME,
    "written_by": choice((WRITTEN_BY_MODULE,)), "default": scalars(lists=False),
}, optional=("label", "required", "sensitive", "choices", "of", "written_by", "default"))
TYPE_SPEC = obj({
    "name": NAME, "label": LABEL, "title": NAME,
    "keys": obj({"read": text(KEY_NAME_MAX, min_len=1), "change": text(KEY_NAME_MAX, min_len=1)},
                optional=("read", "change")),
    "evidence": flag(), "keep_days": DAYS, "remove_after_days": DAYS,
    "fields": listing(FIELD_SPEC, FIELDS_MAX, min_items=1),
}, optional=("keys", "evidence", "keep_days", "remove_after_days"))
ACTION_SPEC = obj({
    "name": NAME, "label": LABEL, "type": NAME, "set": named(r"(?s).{1,32}", scalars(lists=False), FIELDS_MAX),
    "key": text(KEY_NAME_MAX, min_len=1), "confirm": text(CONFIRM_MAX, min_len=1),
}, optional=("key", "confirm"))
DOCUMENT_SPEC = obj({
    "format": choice((RECORDS_FORMAT,)), "types": listing(TYPE_SPEC, TYPES_MAX),
    "actions": listing(ACTION_SPEC, ACTIONS_MAX),
}, optional=("actions",))


@dataclass(frozen=True)
class RecordType:
    """A record type a module declares: its name, label, title field, whether it is evidence, the key NAMES that
    guard reading and changing it, how long a record is kept and when it is removed, and its fields."""

    name: str
    label: str
    title: str
    evidence: bool
    read_key: str
    change_key: str
    keep_days: Optional[int]
    remove_after_days: Optional[int]
    fields: Tuple[Field, ...]

    def field(self, name: str) -> Optional[Field]:
        """The field called ``name``, or None."""
        return next((item for item in self.fields if item.name == name), None)


@dataclass(frozen=True)
class Action:
    """A declared change to one record (D38): the type it acts on, the fields it sets (stored values), the key
    NAME it needs and the sentence to confirm (or None)."""

    name: str
    label: str
    type: str
    set: Mapping[str, Any]
    key: str
    confirm: Optional[str]


@dataclass(frozen=True)
class Declared:
    """Every record type and action a module declares, in the manifest's order."""

    types: Tuple[RecordType, ...]
    actions: Tuple[Action, ...]

    def type(self, name: str) -> Optional[RecordType]:
        """The record type called ``name``, or None."""
        return next((item for item in self.types if item.name == name), None)

    def action(self, name: str) -> Optional[Action]:
        """The action called ``name``, or None."""
        return next((item for item in self.actions if item.name == name), None)


EMPTY = Declared((), ())


def _refused(message: str, plain: Optional[Mapping[str, Any]] = None, **quoted: Any) -> ManifestRefused:
    """A ``records`` refusal. Each ``quoted`` value came from the package and is shown through ``shown`` (cut,
    unsafe characters out); ``plain`` values are core's own words and numbers."""
    values = {key: shown(value) for key, value in quoted.items()}
    return ManifestRefused(REFUSAL_CODE, message.format(**values, **dict(plain or {})))


# --------------------------------------------------------------------------- reading the files


def records_paths(manifest: Manifest) -> Tuple[str, ...]:
    """Every file of every ``records`` part, in the manifest's order."""
    return tuple(item.path for part in manifest.parts if part.socket == RECORDS_SOCKET for item in part.files)


def declared_of(manifest: Manifest, files: Mapping[str, str]) -> Declared:
    """Every file of every ``records`` data part, read as §11.1 says (module docstring). Raises
    ``ManifestRefused("records", sentence)`` naming the file and the name that broke the rule. ``EMPTY`` for a
    module with no records part."""
    paths = records_paths(manifest)
    if not paths:
        return EMPTY
    documents = tuple((path, _document(path, files)) for path in paths)
    types = _checked_types(manifest, documents)
    return Declared(types=types, actions=_checked_actions(manifest, documents, types))


def _document(path: str, files: Mapping[str, str]) -> Mapping[str, Any]:
    """The file at ``path`` as JSON, once its shape is the format's."""
    if path not in files:
        raise _refused(NOT_GIVEN, path=path)
    try:
        document = json.loads(files[path])
    except (TypeError, ValueError, RecursionError):  # RecursionError: text nested too deeply to read
        raise _refused(NOT_JSON, path=path) from None
    try:
        check_value(document, DOCUMENT_SPEC, WHERE)
    except BundleError as error:
        raise _refused(OFF_FORMAT, {"problem": error.message}, path=path) from error
    return document


def _check_names(entries: Iterable[Tuple[str, Any]], what: str, scope: str) -> None:
    """Each name on its grammar and none twice: ``entries`` are (file path, name)."""
    seen = set()
    for path, name in entries:
        if _NAME.fullmatch(name) is None:
            raise _refused(NOT_A_NAME, {"what": what}, path=path, name=name)
        if name in seen:
            raise _refused(NAMED_TWICE, {"what": what, "scope": scope}, path=path, name=name)
        seen.add(name)


def _check_count(count: int, what: str, limit: int) -> None:
    if count > limit:
        raise _refused(TOO_MANY, {"count": count, "what": what, "limit": limit})


# --------------------------------------------------------------------------- types and fields


def _checked_types(manifest: Manifest, documents: Sequence[Tuple[str, Mapping[str, Any]]]) -> Tuple[RecordType, ...]:
    """Every type across the files: names first (a ``record`` field may point at a type of a later file)."""
    raw = [(path, item) for path, document in documents for item in document["types"]]
    _check_count(len(raw), "record types", TYPES_MAX)
    _check_names(((path, item["name"]) for path, item in raw), "record type", "a module")
    names = frozenset(item["name"] for _, item in raw)
    return tuple(_record_type(manifest, path, item, names) for path, item in raw)


def _record_type(manifest: Manifest, path: str, item: Mapping[str, Any], type_names: frozenset) -> RecordType:
    """One type: its fields, its title, its keys and its days."""
    owner = item["name"]
    _check_names(((path, raw["name"]) for raw in item["fields"]), f"field of {shown(owner)}", "its type")
    fields = tuple(_field(path, owner, raw, type_names) for raw in item["fields"])
    title = next((field for field in fields if field.name == item["title"]), None)
    if title is None or title.type != FIELD_TEXT:
        raise _refused(NOT_A_TITLE, path=path, owner=owner, value=item["title"])
    read_key, change_key = _checked_keys(manifest, path, item)
    keep, remove = _checked_days(path, item)
    return RecordType(name=owner, label=item["label"], title=title.name, evidence=bool(item.get("evidence", False)),
                      read_key=read_key, change_key=change_key, keep_days=keep, remove_after_days=remove,
                      fields=fields)


def _checked_keys(manifest: Manifest, path: str, item: Mapping[str, Any]) -> Tuple[str, str]:
    """The key names that guard reading and changing the type (``read`` and ``manage`` when it names none)."""
    keys = item.get("keys") or {}
    read_key, change_key = keys.get("read", DEFAULT_READ_KEY), keys.get("change", DEFAULT_CHANGE_KEY)
    for key in (read_key, change_key):
        _check_key(manifest, path, item["name"], key)
    return read_key, change_key


def _checked_days(path: str, item: Mapping[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """``keep_days`` and ``remove_after_days`` (D37): when both are set, the second is not less than the first."""
    keep, remove = item.get("keep_days"), item.get("remove_after_days")
    if keep is not None and remove is not None and remove < keep:
        raise _refused(REMOVED_BEFORE_KEPT, {"remove": remove, "keep": keep}, path=path, owner=item["name"])
    return keep, remove


def _field(path: str, owner: str, raw: Mapping[str, Any], type_names: frozenset) -> Field:
    """One field: its type known, ``choices`` only on a choice field, ``of`` only on a record field."""
    name, kind = raw["name"], raw["type"]
    if name in RESERVED_FIELD_NAMES:
        raise _refused(RESERVED_NAME, path=path, owner=owner, name=name)
    if kind not in FIELD_TYPES:
        raise _refused(NOT_A_FIELD_TYPE, {"allowed": ", ".join(FIELD_TYPES)}, path=path, name=name, owner=owner,
                       value=kind)
    choices = tuple(raw.get("choices", ()))
    if (kind == FIELD_CHOICE) != bool(choices) or len(set(choices)) != len(choices):
        raise _refused(CHOICES_ONLY, path=path, name=name, owner=owner)
    of = raw.get("of")
    if (kind == FIELD_RECORD) != (of is not None):
        raise _refused(OF_ONLY, path=path, name=name, owner=owner)
    if of is not None and of not in type_names:
        raise _refused(NOT_A_TYPE, path=path, value=of)
    field = Field(name=name, label=raw.get("label") or name, type=kind, required=bool(raw.get("required", False)),
                  sensitive=bool(raw.get("sensitive", False)), choices=choices, of=of,
                  written_by=raw.get("written_by"))
    return _with_default(path, owner, field, raw)


def _with_default(path: str, owner: str, field: Field, raw: Mapping[str, Any]) -> Field:
    """``field`` with its default in stored form, once the ``maker``, ``written_by`` and ``default`` rules hold
    (module docstring)."""
    if field.type == FIELD_MAKER:
        _check_maker(path, owner, field, raw)
        return field
    if field.type == FIELD_ROOM:
        _check_room(path, owner, field, raw)
        return field
    if "default" not in raw:
        if field.required and field.written_by == WRITTEN_BY_MODULE:
            raise _refused(NEEDS_DEFAULT, path=path, name=field.name, owner=owner)
        return field
    try:
        if raw["default"] is None:
            raise Unfit(DEFAULT_NULL)
        default = stored_value(field, raw["default"])
    except Unfit as unfit:
        raise _refused(DEFAULT_UNFIT, {"reason": unfit.reason}, path=path, name=field.name, owner=owner) from None
    return replace(field, default=default)


def _check_maker(path: str, owner: str, field: Field, raw: Mapping[str, Any]) -> None:
    """A ``maker`` field is never required, never ``written_by`` and has no default."""
    broken = [what for what, present in (("required", field.required), ("written_by", "written_by" in raw),
                                         ("default", "default" in raw)) if present]
    if broken:
        raise _refused(MAKER_RULES, {"what": " and ".join(broken)}, path=path, name=field.name, owner=owner)


def _check_room(path: str, owner: str, field: Field, raw: Mapping[str, Any]) -> None:
    """A ``room`` field is never required, never ``written_by`` and has no default (PRD-297 §5.3)."""
    broken = [what for what, present in (("required", field.required), ("written_by", "written_by" in raw),
                                         ("default", "default" in raw)) if present]
    if broken:
        raise _refused(ROOM_RULES, {"what": " and ".join(broken)}, path=path, name=field.name, owner=owner)


def _check_key(manifest: Manifest, path: str, owner: str, key: str) -> None:
    """``key`` is a name the manifest's ``permissions`` lists as ``<module id>:<name>``."""
    listed = f"{manifest.id}{KEY_SEPARATOR}{key}"
    if listed not in manifest.permissions:
        raise _refused(KEY_NOT_LISTED, path=path, owner=owner, value=key, key=listed)


# --------------------------------------------------------------------------- actions


def _checked_actions(manifest: Manifest, documents: Sequence[Tuple[str, Mapping[str, Any]]],
                     types: Tuple[RecordType, ...]) -> Tuple[Action, ...]:
    """Every action across the files: its name once in the module, its type, what it sets and its key."""
    raw = [(path, item) for path, document in documents for item in document.get("actions", ())]
    _check_count(len(raw), "actions", ACTIONS_MAX)
    _check_names(((path, item["name"]) for path, item in raw), "action", "a module")
    by_name = {record_type.name: record_type for record_type in types}
    return tuple(_action(manifest, path, item, by_name) for path, item in raw)


def _action(manifest: Manifest, path: str, item: Mapping[str, Any], by_name: Mapping[str, RecordType]) -> Action:
    record_type = by_name.get(item["type"])
    if record_type is None:
        raise _refused(NOT_A_TYPE, path=path, value=item["type"])
    if not item["set"]:
        raise _refused(SETS_NOTHING, path=path, name=item["name"])
    sets = {field_name: _set_value(path, item["name"], record_type, field_name, value)
            for field_name, value in item["set"].items()}
    key = item.get("key", record_type.change_key)
    _check_key(manifest, path, record_type.name, key)
    return Action(name=item["name"], label=item["label"], type=record_type.name, set=MappingProxyType(sets), key=key,
                  confirm=item.get("confirm"))


def _set_value(path: str, action: str, record_type: RecordType, field_name: str, value: Any) -> Any:
    """What an action sets in one field, in its stored form: a field of the type, a value that fits it (a null
    only on a field the type does not require)."""
    field = record_type.field(field_name)
    if field is None:
        raise _refused(NOT_A_FIELD, path=path, name=action, value=field_name, owner=record_type.name)
    if field.type == FIELD_MAKER:
        raise _refused(SET_MAKER, path=path, name=action, value=field_name)
    if field.type == FIELD_ROOM:
        raise _refused(SET_ROOM, path=path, name=action, value=field_name)
    if value is None:
        if field.required:
            raise _refused(SET_REQUIRED_EMPTY, path=path, name=action, value=field_name, owner=record_type.name)
        return None
    try:
        return stored_value(field, value)
    except Unfit as unfit:
        raise _refused(SET_UNFIT, {"reason": unfit.reason}, path=path, name=action, value=field_name) from None


# --------------------------------------------------------------------------- a stored package


@dataclass(frozen=True)
class _Read:
    """A stored manifest, copied when its files were read, and what they declared."""

    document: Any
    declared: Declared


class _DeclaredCache:
    """A bounded map of module id to its last read, safe across threadpool workers (as ``manifest_cache``)."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._items: "OrderedDict[str, _Read]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, module_id: str, document: Mapping[str, Any]) -> Optional[Declared]:
        with self._lock:
            entry = self._items.get(module_id)
            if entry is None or entry.document != document:
                return None
            self._items.move_to_end(module_id)
            return entry.declared

    def put(self, module_id: str, entry: _Read) -> None:
        with self._lock:
            self._items[module_id] = entry
            self._items.move_to_end(module_id)
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


_cache = _DeclaredCache(DECLARED_CACHE_SIZE)


def declared_for(package: ModulePackage) -> Declared:
    """What the stored package declares; ``EMPTY`` when not every file is stored. Read once per stored manifest
    (module docstring), never per request. A stored package whose manifest or records files no longer read (one
    stored before Wave 3 checked them) declares nothing: that is logged, and ``EMPTY`` is kept for it."""
    if not package.all_files_stored:
        return EMPTY
    document = package.manifest or {}
    cached = _cache.get(package.module_id, document)
    if cached is not None:
        return cached
    declared = _read_stored(package, document)
    _cache.put(package.module_id, _Read(document=copy.deepcopy(dict(document)), declared=declared))
    return declared


def _read_stored(package: ModulePackage, document: Mapping[str, Any]) -> Declared:
    try:
        return declared_of(parsed_manifest(package.module_id, document), dict(package.files or {}))
    except ManifestRefused as refused:
        logger.warning("[module-host] the stored package %s declares no records: %s", package.module_id,
                       refused.message)
        return EMPTY


def clear_cache() -> None:
    """Forget every stored package's declarations (tests; a process restart does the same)."""
    _cache.clear()


__all__ = [
    "ACTIONS_MAX", "Action", "DEFAULT_CHANGE_KEY", "DEFAULT_READ_KEY", "Declared", "EMPTY", "FIELDS_MAX",
    "FIELD_TYPES", "Field", "RECORDS_FORMAT", "RECORDS_SOCKET", "RecordType", "TYPES_MAX", "clear_cache",
    "declared_for", "declared_of", "records_paths",
]
