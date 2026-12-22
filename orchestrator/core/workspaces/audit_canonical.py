"""PRD-313 §4.6: an audit row as text, the same text every time it is read, and the digests made from it.

A row has three parts. The **fixed** part names nobody and is never erased. The **actor** part says who, and the
**content** part says about what: each of those has a digest with a random salt of its own, so that once an
erasure deletes the part and its salt, the digest that stays points to nobody.

Only Python's standard library is used here, because the evidence export carries this file (US-302).
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

ROW_VERSION = "automatos-audit-row-1"
FIXED = ("event_id", "workspace_id", "actor_type", "action", "resource_type", "created_at")
ACTOR = ("user_id", "ip_address", "user_agent")
CONTENT = ("resource_id", "resource_name", "details")
SEAL_VERSION = "automatos-audit-seal-1"
SEALED = ("workspace_id", "number", "created_at", "rows", "last_row_id", "before_signing", "rows_hash", "previous_hash")


def canonical(value: Any) -> str:
    """``value`` as JSON with its keys in order and each number written one way. PostgreSQL keeps ``1e2`` as
    ``100`` and may give a whole number back where a float went in, so both are written ``100``."""
    if isinstance(value, Mapping):
        return "{" + ",".join(f"{canonical(str(key))}:{canonical(value[key])}" for key in sorted(value, key=str)) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical(item) for item in value) + "]"
    if value is None or isinstance(value, (bool, str)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float)):
        return _number(value)
    return json.dumps(moment(value) if isinstance(value, date) else str(value), ensure_ascii=False)


def _number(value: Any) -> str:
    if isinstance(value, int):
        return str(value)
    exact = Decimal(repr(value))
    return format(exact.normalize(), "f") if exact else "0"


def moment(value: Any) -> str:
    """A time to the microsecond. One with a time zone is written in UTC and without it."""
    if not isinstance(value, datetime):
        return str(value)
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.isoformat(timespec="microseconds")


def sha256(said: str) -> str:
    return hashlib.sha256(said.encode("utf-8")).hexdigest()


def part_digest(row: Mapping[str, Any], part: tuple, salt: str) -> str:
    """The digest of the actor or the content part, with its salt."""
    return sha256(salt + canonical({name: row[name] for name in part}))


def row_hash(row: Mapping[str, Any]) -> str:
    """The one hash that stands for the row: its fixed part, and the digests of the other two as they are kept.
    An erasure does not change it."""
    fixed: Dict[str, Optional[str]] = {name: _plain(row[name]) for name in FIXED}
    return sha256(canonical([ROW_VERSION, fixed, row["actor_digest"], row["content_digest"]]))


def rows_hash(listed: Iterable[Tuple[int, str, bool]]) -> str:
    """The hash of a seal's list: each row's number, its hash and whether it was signed, in order of number."""
    return sha256(canonical([[row_id, said, signed] for row_id, said, signed in listed]))


def seal_hash(seal: Mapping[str, Any]) -> str:
    """The hash that the next seal holds, and that the signature is made over."""
    return sha256(canonical([SEAL_VERSION, {name: seal[name] for name in SEALED}]))


def _plain(value: Any) -> Optional[str]:
    return None if value is None else moment(value)


__all__ = ["ACTOR", "CONTENT", "FIXED", "ROW_VERSION", "canonical", "moment", "part_digest", "row_hash",
           "rows_hash", "seal_hash", "sha256"]
