"""PRD-316 §4.3: the one byte string a document turns into, wherever it is worked out.

The Executor (Python), this module and the browser (``frontend/lib/changes/canonical.ts``) must turn the same
document into the same bytes, because the approval is bound to their SHA-256. So the form is narrow: objects,
arrays, text, whole numbers, true, false and null; keys sorted; no spaces; UTF-8, not escaped.

Two rules are this module's own, and only ever refuse more than the Executor does:

* a whole number past 2^53 - 1, which a browser would round;
* a field name that is not plain ASCII, which Python and a browser would sort differently.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Tuple

MAX_BYTES = 1_000_000
MAX_DEPTH = 16
MAX_SAFE_INTEGER = 2**53 - 1


class CanonicalError(ValueError):
    """The value has no canonical form."""


def _check_scalar(value: Any) -> None:
    """Text, true, false, null, and a whole number a browser holds exactly."""
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, float):
        raise CanonicalError("decimals are not allowed; write one as text")
    if not isinstance(value, int):
        raise CanonicalError(f"unsupported type: {type(value).__name__}")
    if abs(value) > MAX_SAFE_INTEGER:
        raise CanonicalError("a whole number is past 2^53 - 1; write it as text")


def _check(value: Any, depth: int) -> None:
    """Raise CanonicalError for anything the three sides could write differently."""
    if depth > MAX_DEPTH:
        raise CanonicalError(f"nested deeper than {MAX_DEPTH} levels")
    if isinstance(value, dict):
        if not all(isinstance(key, str) and key.isascii() for key in value):
            raise CanonicalError("a field name must be plain ASCII text")
        items = list(value.values())
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        _check_scalar(value)
        return
    for item in items:
        _check(item, depth + 1)


def canonical_text(value: Any) -> str:
    """The value as canonical JSON text."""
    _check(value, 0)
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        size = len(text.encode("utf-8"))
    except (UnicodeEncodeError, ValueError) as exc:
        raise CanonicalError("the value holds text that is not valid Unicode") from exc
    if size > MAX_BYTES:
        raise CanonicalError(f"larger than {MAX_BYTES} bytes")
    return text


def domain_bytes(domain: str, value: Any) -> bytes:
    """What ``domain_hash`` hashes: the kind of document, a line end, then its canonical bytes."""
    return domain.encode("ascii") + b"\n" + canonical_text(value).encode("utf-8")


def domain_hash(domain: str, value: Any) -> str:
    """SHA-256 over the kind of document and its canonical bytes, so a hash of one kind never stands for another."""
    return f"sha256:{hashlib.sha256(domain_bytes(domain, value)).hexdigest()}"


def _no_repeats(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    names = [name for name, _ in pairs]
    if len(set(names)) != len(names):
        raise CanonicalError("a field is given twice")
    return dict(pairs)


def _no_decimal(text: str) -> Any:
    raise CanonicalError("decimals are not allowed; write one as text")


def _no_constant(text: str) -> Any:
    raise CanonicalError(f"{text} is not a JSON value")


def read_strict(text: str) -> Any:
    """Parse JSON text, refusing whatever has no canonical form: a repeated field, a decimal, NaN, too large, too deep."""
    try:
        if len(text.encode("utf-8")) > MAX_BYTES:
            raise CanonicalError(f"larger than {MAX_BYTES} bytes")
        value = json.loads(text, object_pairs_hook=_no_repeats, parse_float=_no_decimal, parse_constant=_no_constant)
    except CanonicalError:
        raise
    except (ValueError, RecursionError) as exc:
        raise CanonicalError("not valid JSON") from exc
    canonical_text(value)
    return value
