"""PRD-313 US-101: make an audit row storable, so that bad input never stops the change it records.

A change to stored data fails when its audit row cannot be written (PRD-313 D2). The row must
therefore not fail over a long name, a NUL character or a value JSON has no form for. ``clean_details``
runs on every ``audit_logs`` insert, whoever built the row.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from typing import Any, Mapping, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

# ``details`` larger than this keeps its size, its field names and who acted (``KEPT_WHEN_CUT``), and drops the rest.
MAX_DETAILS_BYTES = 64 * 1024
MAX_DEPTH = 12
# Python refuses to print an integer past a few thousand digits; one this long is no id and no count.
MAX_INT_BITS = 256
TRUNCATED = "truncated"
# Who acted, kept whole by a row cut to its field names (when each is this small), so what counts a key's or an
# agent's rows by them (the dashboards' trials of the hour) never loses one.
KEPT_WHEN_CUT = ("maker", "actor_type")
KEPT_ENTRY_BYTES = 4 * 1024
_AS_TEXT = (UUID, Decimal, datetime, date, time)


def clean_text(value: str) -> str:
    """``value`` as PostgreSQL can store it: no NUL, no half of a surrogate pair."""
    return value.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")


def fit(value: Any, length: Optional[int]) -> Any:
    """A column's value: text cleaned and cut to the column's length, anything else as it is."""
    if not isinstance(value, str):
        return value
    text = clean_text(value)
    return text if length is None else text[:length]


def _scalar(value: Any) -> Any:
    """One value as JSON holds it; a kind JSON has no form for is named by its type, never printed."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if value.bit_length() <= MAX_INT_BITS else "<int>"
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, _AS_TEXT):
        return str(value)
    return f"<{type(value).__name__}>"


def json_safe(value: Any, depth: int = 0) -> Any:
    """``value`` with every part a JSON type. A new object: ``value`` is not changed."""
    if isinstance(value, Enum):
        return json_safe(value.value, depth)
    if depth >= MAX_DEPTH and isinstance(value, (Mapping, list, tuple, set, frozenset)):
        return f"<{type(value).__name__}>"
    if isinstance(value, Mapping):
        return {clean_text(str(key)): json_safe(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((json_safe(item, depth + 1) for item in value), key=str)
    if isinstance(value, (list, tuple)):
        return [json_safe(item, depth + 1) for item in value]
    return _scalar(value)


def clean_details(details: Any) -> dict:
    """An audit row's ``details``: JSON-safe, and within ``MAX_DETAILS_BYTES``."""
    if not details:
        return {}
    safe = json_safe(details)
    if not isinstance(safe, dict):
        safe = {"value": safe}
    size = len(json.dumps(safe, ensure_ascii=False).encode("utf-8"))
    if size <= MAX_DETAILS_BYTES:
        return safe
    logger.warning("[audit] details of %d bytes cut to its field names", size)
    return {**_who_acted(safe), TRUNCATED: True, "bytes": size, "fields": sorted(safe)[:100]}


def _who_acted(details: Mapping[str, Any]) -> dict:
    """The entries of ``details`` that say who acted (``KEPT_WHEN_CUT``), each one only when it is small."""
    return {name: details[name] for name in KEPT_WHEN_CUT if name in details
            and len(json.dumps(details[name], ensure_ascii=False).encode("utf-8")) <= KEPT_ENTRY_BYTES}


__all__ = ["KEPT_ENTRY_BYTES", "KEPT_WHEN_CUT", "MAX_DETAILS_BYTES", "MAX_DEPTH", "TRUNCATED", "clean_details",
           "clean_text", "fit", "json_safe"]
