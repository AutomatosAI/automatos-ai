"""PRD-300 §5.2: the kinds of value a component's property takes, each able to check a value and to write itself as
JSON Schema.

The catalogue's table (``catalogue.py``) gives each property one kind. Core's own check walks a value with
``kind.check(value, path)``; the catalog document writes ``kind.schema()``. So what core refuses and what the A2UI
catalog document says come from the same object and cannot drift apart.

``check`` raises ``ValueOff(path, problem)`` for the first problem: ``path`` is where inside the property the
problem is (``""`` for the property itself, ``"[2].label"`` inside it) and ``problem`` the rest of the sentence
(``"is longer than 120 characters"``). ``shape.py`` turns it into a sentence that names the component.

Every object kind names each key it allows and refuses any other. Nothing here runs or evaluates anything: a
binding is ``{"@path": <JSON Pointer>}`` and nothing else, and a function call (``@call``) is refused wherever it
is written.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from services.described_pages.labels import HOLDS_CONTROL, label_problem
from services.marketplace_bundles.schema import is_plain_text
from services.module_host.errors import shown

# How the catalog document points at A2UI's common types (a 1.0 catalog may reference only itself and these).
COMMON_TYPES = "common_types.json#/$defs/"
COMPONENT_ID_REF = f"{COMMON_TYPES}ComponentId"
DATA_BINDING_REF = f"{COMMON_TYPES}DataBinding"

PATH_KEY, CALL_KEY = "@path", "@call"
POINTER_MAX = 256
# A JSON Pointer (RFC 6901): empty, or "/" tokens in which "~" is always "~0" or "~1".
POINTER_PATTERN = re.compile(r"^(?:/(?:[^~/]|~[01])*)*$")

# Every number a page carries is within these, either side of zero (under JavaScript's largest safe integer).
NUMBER_LIMIT = 10 ** 15

WRONG_TYPE = "has the wrong type: it is {what}"
FUNCTION_CALL = "is a function call, which a page never makes: a page runs nothing, so it gives a value or a binding"
NOT_A_BINDING = ("is an object that is not a binding: a binding is exactly {\"@path\": \"<JSON Pointer>\"} and holds "
                 "no other key")
NOT_A_POINTER = "binds to a path that is not a JSON Pointer of up to 256 characters, such as \"/feeds/orders/data/value\""
KEY_NOT_TAKEN = "has the key {key}, which it does not take: it takes {keys}"
KEY_MISSING = "is missing"


class ValueOff(Exception):
    """A value off its kind: ``path`` inside the property ("" for the property itself) and the ``problem``."""

    def __init__(self, path: str, problem: str) -> None:
        super().__init__(f"{path} {problem}")
        self.path = path
        self.problem = problem


def _is_number(value: Any, integer: bool) -> bool:
    """A JSON number (never true or false); a float only when ``integer`` is off, and finite."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return not integer and isinstance(value, float) and math.isfinite(value)


def _function_call(value: Any, path: str) -> None:
    """A function call, written where a value goes, is refused with its own sentence."""
    if isinstance(value, dict) and CALL_KEY in value:
        raise ValueOff(path, FUNCTION_CALL)


@dataclass(frozen=True)
class Text:
    """Text of ``min_len`` to ``max_len`` characters; on ``pattern`` (described as ``form``) when one is given. A
    ``label`` also shows something and holds no control character (``described_pages.labels``)."""

    max_len: int
    min_len: int = 1
    pattern: Optional[str] = None
    form: str = ""
    label: bool = False

    def check(self, value: Any, path: str) -> None:
        _function_call(value, path)
        if not isinstance(value, str):
            raise ValueOff(path, WRONG_TYPE.format(what="text"))
        if len(value) > self.max_len:
            raise ValueOff(path, f"is longer than {self.max_len} characters")
        if len(value) < self.min_len:
            raise ValueOff(path, "is empty")
        if not is_plain_text(value):
            raise ValueOff(path, "holds a character text cannot carry")
        if self.pattern is not None and re.fullmatch(self.pattern, value) is None:
            raise ValueOff(path, f"is {shown(value)}, which is not {self.form}")
        if self.label:
            _check_label(value, path)

    def schema(self) -> Dict[str, Any]:
        written: Dict[str, Any] = {"type": "string", "minLength": self.min_len, "maxLength": self.max_len}
        if self.pattern is not None:
            written["pattern"] = self.pattern
        return written


def _check_label(value: str, path: str) -> None:
    """A label a person reads shows something and holds no control character."""
    problem = label_problem(value)
    if problem == HOLDS_CONTROL:
        raise ValueOff(path, "holds a control character: a label is plain text a person can read")
    if problem is not None:
        raise ValueOff(path, "is empty or shows nothing: a label has at least one letter, digit, punctuation mark or "
                             "symbol")


@dataclass(frozen=True)
class Number:
    """A number from ``minimum`` to ``maximum``; a whole number when ``integer``."""

    minimum: int = -NUMBER_LIMIT
    maximum: int = NUMBER_LIMIT
    integer: bool = False

    def check(self, value: Any, path: str) -> None:
        _function_call(value, path)
        if not _is_number(value, self.integer):
            raise ValueOff(path, WRONG_TYPE.format(what="a whole number" if self.integer else "a number"))
        if value > self.maximum:
            raise ValueOff(path, f"is over {self.maximum}")
        if value < self.minimum:
            raise ValueOff(path, f"is under {self.minimum}")

    def schema(self) -> Dict[str, Any]:
        return {"type": "integer" if self.integer else "number", "minimum": self.minimum, "maximum": self.maximum}


@dataclass(frozen=True)
class Flag:
    """True or false."""

    def check(self, value: Any, path: str) -> None:
        _function_call(value, path)
        if not isinstance(value, bool):
            raise ValueOff(path, WRONG_TYPE.format(what="true or false"))

    def schema(self) -> Dict[str, Any]:
        return {"type": "boolean"}


@dataclass(frozen=True)
class Choice:
    """One of ``values``."""

    values: Tuple[str, ...]

    def check(self, value: Any, path: str) -> None:
        _function_call(value, path)
        if not isinstance(value, str) or value not in self.values:
            raise ValueOff(path, f"is not one of {', '.join(self.values)}")

    def schema(self) -> Dict[str, Any]:
        return {"type": "string", "enum": list(self.values)}


@dataclass(frozen=True)
class Scalar:
    """A plain value: text of up to ``text_max`` characters, a number, or (with ``booleans``) true or false."""

    text_max: int
    booleans: bool = True

    def check(self, value: Any, path: str) -> None:
        if isinstance(value, bool) and self.booleans:
            return
        if _is_number(value, False):
            Number().check(value, path)
            return
        if isinstance(value, str):
            Text(self.text_max, min_len=0).check(value, path)
            return
        _function_call(value, path)
        what = "text, a number, true or false" if self.booleans else "text or a number"
        raise ValueOff(path, WRONG_TYPE.format(what=what))

    def schema(self) -> Dict[str, Any]:
        types = ["string", "number", "boolean"] if self.booleans else ["string", "number"]
        return {"type": types, "maxLength": self.text_max, "minimum": -NUMBER_LIMIT, "maximum": NUMBER_LIMIT}


@dataclass(frozen=True)
class ListOf:
    """A list of ``min_items`` to ``max_items`` values, each of ``item``'s kind."""

    item: Any
    min_items: int
    max_items: int

    def check(self, value: Any, path: str) -> None:
        _function_call(value, path)
        if not isinstance(value, list):
            raise ValueOff(path, WRONG_TYPE.format(what="a list"))
        if len(value) > self.max_items:
            raise ValueOff(path, f"has more than {self.max_items} entries")
        if len(value) < self.min_items:
            raise ValueOff(path, f"needs at least {self.min_items} entries")
        for index, item in enumerate(value):
            self.item.check(item, f"{path}[{index}]")

    def schema(self) -> Dict[str, Any]:
        return {"type": "array", "items": self.item.schema(), "minItems": self.min_items, "maxItems": self.max_items}


@dataclass(frozen=True)
class Field:
    """One key of an object kind: its name, its kind and whether the object must have it."""

    name: str
    kind: Any
    required: bool = True


def _inner(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


@dataclass(frozen=True)
class Fields:
    """An object with only ``fields``' keys, each of its own kind; a required one must be there."""

    fields: Tuple[Field, ...]

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    def check(self, value: Any, path: str) -> None:
        _function_call(value, path)
        if not isinstance(value, dict):
            raise ValueOff(path, WRONG_TYPE.format(what="an object"))
        extra = next((key for key in value if key not in self.names), None)
        if extra is not None:
            raise ValueOff(path, KEY_NOT_TAKEN.format(key=shown(extra), keys=", ".join(self.names)))
        for field in self.fields:
            if field.name in value:
                field.kind.check(value[field.name], _inner(path, field.name))
            elif field.required:
                raise ValueOff(_inner(path, field.name), KEY_MISSING)

    def schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {field.name: field.kind.schema() for field in self.fields},
            "required": [field.name for field in self.fields if field.required],
            "additionalProperties": False,
        }


@dataclass(frozen=True)
class MapOf:
    """An object used as a map: up to ``max_entries`` names on ``key_pattern`` (described as ``form``), each value
    of ``values``' kind."""

    key_pattern: str
    form: str
    values: Any
    max_entries: int

    def check(self, value: Any, path: str) -> None:
        _function_call(value, path)
        if not isinstance(value, dict):
            raise ValueOff(path, WRONG_TYPE.format(what="an object"))
        if len(value) > self.max_entries:
            raise ValueOff(path, f"has more than {self.max_entries} entries")
        for key, item in value.items():
            if re.fullmatch(self.key_pattern, key) is None:
                raise ValueOff(path, f"has the name {shown(key)}, which is not {self.form}")
            self.values.check(item, _inner(path, key))

    def schema(self) -> Dict[str, Any]:
        return {"type": "object", "propertyNames": {"pattern": self.key_pattern},
                "additionalProperties": self.values.schema(), "maxProperties": self.max_entries}


#: The one character the browser's ``trim`` takes from the ends of a word and ``str.strip`` leaves: U+FEFF.
BYTE_ORDER_MARK = "\ufeff"


def folded_word(text: str) -> str:
    """``text`` as two words are compared: spaces trimmed from both ends, then lower-cased with ``str.lower``. The
    browser folds a status word the same way (``trim`` then ``toLowerCase``), so the two agree on plain ASCII.
    ``trim`` also takes a byte order mark from the ends, so this does too: a word the browser reads as listed twice
    is refused here, never saved."""
    trimmed = text.strip()
    while trimmed.startswith(BYTE_ORDER_MARK) or trimmed.endswith(BYTE_ORDER_MARK):
        trimmed = trimmed.strip(BYTE_ORDER_MARK).strip()
    return trimmed.lower()


@dataclass(frozen=True)
class Distinct:
    """A list of ``items``' kind (a ``ListOf`` of ``Fields``) in which no two entries share the text of ``key``,
    compared as ``folded_word`` folds it. ``what`` names the key in the refusal ("status word"). JSON Schema cannot
    say "no two alike after folding", so the catalog document writes the list's own schema and core checks the rest."""

    items: ListOf
    key: str
    what: str

    def check(self, value: Any, path: str) -> None:
        self.items.check(value, path)
        seen: FrozenSet[str] = frozenset()
        for entry in value:
            folded = folded_word(entry[self.key])
            if folded in seen:
                raise ValueOff(path, f"lists the {self.what} {shown(entry[self.key])} twice: each {self.what} is "
                                     "listed once, whatever its capitals or the spaces around it")
            seen = seen | {folded}

    def schema(self) -> Dict[str, Any]:
        return self.items.schema()


def is_binding(value: Any) -> bool:
    """Whether ``value`` is written as a binding: an object with the key ``@path``."""
    return isinstance(value, dict) and PATH_KEY in value


def is_pointer(value: Any) -> bool:
    """Whether ``value`` is a JSON Pointer of at most ``POINTER_MAX`` characters."""
    return isinstance(value, str) and len(value) <= POINTER_MAX and POINTER_PATTERN.fullmatch(value) is not None


@dataclass(frozen=True)
class Bindable:
    """A literal of ``literal``'s kind, or a binding: exactly ``{"@path": <JSON Pointer>}``. Where a binding may
    point is the kind rule's (``by_kind.py``): this checks only its form."""

    literal: Any

    def check(self, value: Any, path: str) -> None:
        _function_call(value, path)
        if not isinstance(value, dict):
            self.literal.check(value, path)
            return
        if set(value) != {PATH_KEY}:
            raise ValueOff(path, NOT_A_BINDING)
        if not is_pointer(value[PATH_KEY]):
            raise ValueOff(path, NOT_A_POINTER)

    def schema(self) -> Dict[str, Any]:
        return {"oneOf": [self.literal.schema(), {"$ref": DATA_BINDING_REF}]}


@dataclass(frozen=True)
class Children:
    """A container's children: a list of ``min_items`` to ``max_items`` component ids, never a template."""

    min_items: int
    max_items: int
    item: Text

    def check(self, value: Any, path: str) -> None:
        if isinstance(value, dict) and CALL_KEY not in value:
            raise ValueOff(path, "is a template, which a page does not use: children is a list of the ids of other "
                                 "components")
        ListOf(self.item, self.min_items, self.max_items).check(value, path)

    def schema(self) -> Dict[str, Any]:
        return {"type": "array", "items": {"$ref": COMPONENT_ID_REF}, "minItems": self.min_items,
                "maxItems": self.max_items}


def may_bind(kind: Any) -> bool:
    """Whether a value of ``kind``, or a value inside it, may be a binding (a Chart's series hold their points)."""
    if isinstance(kind, Bindable):
        return True
    if isinstance(kind, ListOf):
        return may_bind(kind.item)
    if isinstance(kind, MapOf):
        return may_bind(kind.values)
    if isinstance(kind, Fields):
        return any(may_bind(field.kind) for field in kind.fields)
    if isinstance(kind, Distinct):
        return may_bind(kind.items)
    return False


def binding_paths(value: Any, path: str = "") -> List[Tuple[str, Any]]:
    """Every binding inside ``value`` (a component's property), as ``(path inside the property, its @path)``, in
    order. Run on a value whose shape passed, where only a ``Bindable`` holds an object with ``@path``."""
    if is_binding(value):
        return [(path, value[PATH_KEY])]
    if isinstance(value, list):
        return [found for index, item in enumerate(value) for found in binding_paths(item, f"{path}[{index}]")]
    if isinstance(value, Mapping):
        return [found for key, item in value.items() for found in binding_paths(item, _inner(path, key))]
    return []


__all__ = [
    "Bindable", "COMMON_TYPES", "COMPONENT_ID_REF", "Children", "Choice", "DATA_BINDING_REF", "Distinct", "Field",
    "Fields", "Flag", "ListOf", "MapOf", "NUMBER_LIMIT", "Number", "PATH_KEY", "POINTER_MAX", "Scalar", "Text",
    "ValueOff", "binding_paths", "folded_word", "is_binding", "is_pointer", "may_bind",
]
