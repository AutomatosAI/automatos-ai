"""The kinds of value a fact or an answer can be: text, number, yes/no, time, one_of, list_of, or named parts of these."""
from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any, Callable, Dict, Mapping, Sequence

from services.workflow_engine.format.errors import Path, WrongType

TEXT, NUMBER, YES_NO, TIME, JSON = "text", "number", "yes/no", "time", "json"
PLAIN = (TEXT, NUMBER, YES_NO, TIME, JSON)
ORDERED = (NUMBER, TIME)
ONE_OF, LIST_OF = "one_of", "list_of"
_SPECIAL = {ONE_OF, LIST_OF}
MAX_JSON_DEPTH = 24
MAX_JSON_BYTES = 1_000_000


def check_kind(kind: Any, where: str, path: Path = ()) -> None:
    """Refuse anything that is not a kind of value."""
    if isinstance(kind, str) and kind in PLAIN:
        return
    if isinstance(kind, dict) and kind:
        if set(kind) == {ONE_OF}:
            return _check_choices(kind[ONE_OF], where, path)
        if set(kind) == {LIST_OF}:
            return check_kind(kind[LIST_OF], where, (*path, LIST_OF))
        if not _SPECIAL & set(kind):
            for part, inner in kind.items():
                check_kind(inner, f"{where} {part}", (*path, part))
            return
    raise WrongType(f"{where}: {kind!r} is not a kind of value. Use {', '.join(PLAIN)}, one_of or list_of", path)


def _check_choices(choices: Any, where: str, path: Path) -> None:
    good = isinstance(choices, list) and choices and all(isinstance(one, (str, int, float, bool)) for one in choices)
    if not good or len({(type(one), one) for one in choices}) != len(choices):
        raise WrongType(f"{where}: one_of needs a list of different words or numbers", path)


def said(kind: Any) -> str:
    """The kind in words."""
    if isinstance(kind, Mapping):
        if ONE_OF in kind:
            return "one of " + ", ".join(map(str, kind[ONE_OF]))
        if LIST_OF in kind:
            return f"a list of {said(kind[LIST_OF])}"
        return "{" + ", ".join(kind) + "}"
    return str(kind)


def as_time(value: Any) -> datetime:
    """A moment. One with no time zone is refused: nobody can say when it is."""
    when = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if when.tzinfo is None:
        raise ValueError("no time zone")
    return when


def _is_time(value: Any) -> bool:
    try:
        return isinstance(value, str) and bool(as_time(value))
    except ValueError:
        return False


def _is_finite_num(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_json(value: Any, depth: int = 0) -> bool:
    if depth > MAX_JSON_DEPTH:
        return False
    if value is None or isinstance(value, (bool, str)):
        return True
    if isinstance(value, (int, float)):
        return _is_finite_num(value)
    if isinstance(value, list):
        return all(_is_json(item, depth + 1) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _is_json(v, depth + 1) for k, v in value.items())
    return False


def _is_bounded_json(value: Any) -> bool:
    if not _is_json(value):
        return False
    try:
        return len(json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")) <= MAX_JSON_BYTES
    except (TypeError, ValueError, OverflowError):
        return False


_IS: Dict[str, Callable[[Any], bool]] = {
    TEXT: lambda v: isinstance(v, str),
    YES_NO: lambda v: isinstance(v, bool),
    NUMBER: _is_finite_num,
    TIME: _is_time,
    JSON: _is_bounded_json,
}


def fit(value: Any, kind: Any, where: str, path: Path = ()) -> Any:
    """``value``, when it is of this kind. Nothing is converted: "3" is not a number, and a missing part is missing."""
    if not isinstance(kind, Mapping):
        good = _IS[kind](value)
    elif ONE_OF in kind:
        good = any(type(one) is type(value) and one == value for one in kind[ONE_OF])
    elif LIST_OF in kind:
        good = isinstance(value, list)
        for number, one in enumerate(value if good else []):
            fit(one, kind[LIST_OF], f"{where} item {number + 1}", (*path, number))
    else:
        good = isinstance(value, Mapping)
        _fit_parts(value if good else {}, kind if good else {}, where, path)
    if not good:
        raise WrongType(f"{where} should be {said(kind)}, and is {_short(value)}", path)
    return value


def _fit_parts(value: Mapping[str, Any], kind: Mapping[str, Any], where: str, path: Path) -> None:
    for part, inner in kind.items():
        if part not in value:
            raise WrongType(f"{where} has no {part}", path)
        fit(value[part], inner, f"{where} {part}", (*path, part))


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def part_of(kind: Any, parts: Sequence[str], where: str, path: Path = ()) -> Any:
    """The kind of ``parts`` inside a value of ``kind``."""
    for one in parts:
        if not isinstance(kind, Mapping) or _SPECIAL & set(kind) or one not in kind:
            raise WrongType(f"{where}: there is no {one} in {said(kind)}", path)
        kind = kind[one]
    return kind


def accepts(wanted: Any, given: Any) -> bool:
    """Whether every value of kind ``given`` is also of kind ``wanted``."""
    if wanted == given:
        return True
    if isinstance(given, Mapping) and ONE_OF in given:
        return all(_fits(one, wanted) for one in given[ONE_OF])
    if not isinstance(wanted, Mapping) or not isinstance(given, Mapping):
        return False
    if LIST_OF in wanted or LIST_OF in given:
        return LIST_OF in wanted and LIST_OF in given and accepts(wanted[LIST_OF], given[LIST_OF])
    return ONE_OF not in wanted and all(part in given and accepts(kind, given[part]) for part, kind in wanted.items())


def _fits(value: Any, kind: Any) -> bool:
    try:
        fit(value, kind, "")
    except WrongType:
        return False
    return True


def in_words(gives: Mapping[str, Any]) -> str:
    return "; ".join(f"{name}: {said(kind)}" for name, kind in gives.items())
