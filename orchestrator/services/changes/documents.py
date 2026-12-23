"""PRD-316 §5, §11.2: the exact change, as the Executor wrote it (``automatos.fix-proposal.v1``).

``read_document`` checks the text the Executor sent and answers its canonical form and its hash. The Executor
checks the same document again, against the customer's own limits, before it applies anything: what is checked
here is that a person can be shown every field, and that it is the change that was asked for
(``differs_from``). An unknown field is refused, because the card could not show it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional

from services.changes.canonical import CanonicalError, canonical_text, domain_hash, read_strict

SCHEMA = "automatos.fix-proposal.v1"
LOW, MEDIUM, HIGH = "low", "medium", "high"
RISKS = (LOW, MEDIUM, HIGH)
MAX_TEXT = 512
MAX_QUERY = 2_000
MAX_PATCH = 200_000
MAX_PATHS = 32
MAX_PARAMS = 32
MAX_WINDOW_SECONDS = 86_400

_TOP = frozenset({"schema", "ticket", "option", "proposed_by", "template", "params", "target", "change", "rollback",
                  "verify", "risk", "blast_radius"})
_TARGET = frozenset({"adapter", "resource", "paths", "expects"})
_CHANGE = frozenset({"patch", "rendered"})
_VERIFY = frozenset({"query", "pass_if", "window_seconds"})
# What the asker chose. The Executor fills in the rest.
_ASKED = ("ticket", "option", "proposed_by", "template", "params", "blast_radius")


class DocumentError(ValueError):
    """The document is not a change a person could be asked to approve. Its message says why."""


@dataclass(frozen=True)
class Document:
    """A checked change: its parsed form, its canonical text, its hash and its risk."""

    value: Mapping[str, Any]
    text: str
    hash: str
    risk: str


def _object(value: Any, name: str, keys: FrozenSet[str]) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise DocumentError(f"{name} must be an object")
    if frozenset(value) != keys:
        missing, extra = sorted(keys - frozenset(value)), sorted(frozenset(value) - keys)
        raise DocumentError(f"{name}: missing {missing}, unexpected {extra}")
    return value


def require_text(value: Any, name: str, limit: int = MAX_TEXT) -> str:
    """``value`` as non-empty text of at most ``limit`` characters."""
    if not isinstance(value, str) or not value:
        raise DocumentError(f"{name} must be text, and not empty")
    if len(value) > limit:
        raise DocumentError(f"{name} is longer than {limit} characters")
    return value


def require_params(value: Any) -> Dict[str, Any]:
    """The template's values: text or whole numbers, by name."""
    if not isinstance(value, dict) or len(value) > MAX_PARAMS:
        raise DocumentError(f"params must be an object of at most {MAX_PARAMS} values")
    for name, item in value.items():
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            raise DocumentError(f"the value {name} must be text or a whole number")
        if isinstance(item, str) and len(item) > MAX_TEXT:
            raise DocumentError(f"the value {name} is longer than {MAX_TEXT} characters")
    return dict(value)


def require_paths(value: Any) -> list:
    """The paths a change may touch: 1 to MAX_PATHS pieces of text."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_PATHS:
        raise DocumentError(f"paths must list 1 to {MAX_PATHS} paths")
    return [require_text(path, "a path") for path in value]


def require_window(value: Any) -> int:
    """How long the check runs, in seconds."""
    if type(value) is not int or not 1 <= value <= MAX_WINDOW_SECONDS:
        raise DocumentError(f"window_seconds must be a whole number from 1 to {MAX_WINDOW_SECONDS}")
    return value


def _check_parts(top: Mapping[str, Any]) -> None:
    target, verify = _object(top["target"], "target", _TARGET), _object(top["verify"], "verify", _VERIFY)
    for name in ("adapter", "resource", "expects"):
        require_text(target[name], f"target.{name}")
    require_paths(target["paths"])
    for part in ("change", "rollback"):
        change = _object(top[part], part, _CHANGE)
        for name in ("patch", "rendered"):
            require_text(change[name], f"{part}.{name}", MAX_PATCH)
    require_text(verify["query"], "verify.query", MAX_QUERY)
    require_text(verify["pass_if"], "verify.pass_if")
    require_window(verify["window_seconds"])


def read_document(text: str) -> Document:
    """The change ``text`` holds, checked, with its canonical text and its hash."""
    try:
        top = _object(read_strict(text), "the change", _TOP)
        if top["schema"] != SCHEMA:
            raise DocumentError(f"schema must be {SCHEMA}")
        for name in ("ticket", "option", "proposed_by", "template", "blast_radius"):
            require_text(top[name], name)
        if top["risk"] not in RISKS:
            raise DocumentError(f"risk must be one of {', '.join(RISKS)}")
        require_params(top["params"])
        _check_parts(top)
        return Document(value=top, text=canonical_text(top), hash=domain_hash(SCHEMA, top), risk=top["risk"])
    except CanonicalError as exc:
        raise DocumentError(str(exc)) from exc


def differs_from(document: Document, asked: Mapping[str, Any]) -> Optional[str]:
    """The first thing in ``document`` that is not what was asked for, or None. An Executor that mixed up two
    requests must not have a person approve the wrong one."""
    value = document.value
    drafted = {**{name: value[name] for name in _ASKED}, "resource": value["target"]["resource"],
               "paths": value["target"]["paths"], "pass_if": value["verify"]["pass_if"],
               "window_seconds": value["verify"]["window_seconds"]}
    return next((name for name, item in drafted.items() if item != asked.get(name)), None)
