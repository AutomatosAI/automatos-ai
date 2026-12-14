"""Optimistic concurrency helpers (PRD-304 Wave 2).

Shared by ``board_tasks``, ``workflow_recipes``, and workspace ``skills`` mutations:
- Clients may send ``expected_version`` in the JSON body or an HTTP ``If-Match``
  header (e.g. ``If-Match: "3"`` or ``If-Match: 3``).
- Omitting both remains backward-compatible for CLI/API callers (PRD-304 D5).
- A mismatch raises HTTP 409 Conflict carrying ``current_version``, ``updated_by``,
  and ``updated_at`` so Studio can show a clear reload/merge conflict notice.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from fastapi import HTTPException


_MAX_INT4 = 2_147_483_647


def _coerce_positive_int(raw: Any, label: str) -> int:
    if isinstance(raw, (bool, float)):
        raise HTTPException(status_code=422, detail=f"{label} must be a positive integer")
    try:
        parsed = int(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"{label} must be a positive integer") from exc
    if parsed < 1 or parsed > _MAX_INT4:
        raise HTTPException(status_code=422, detail=f"{label} must be a positive integer")
    return parsed


def _parse_if_match(if_match: Optional[str]) -> Optional[int]:
    if not isinstance(if_match, str):
        return None
    cleaned = if_match.strip()
    if cleaned.startswith("W/"):
        cleaned = cleaned[2:].strip()
    cleaned = cleaned.strip('"').strip("'").strip()
    if cleaned == "*":
        return None
    if not cleaned:
        raise HTTPException(status_code=422, detail="If-Match must be a positive integer")
    return _coerce_positive_int(cleaned, "If-Match")


def parse_expected_version(
    body_version: Any = None,
    if_match: Optional[str] = None,
) -> Optional[int]:
    """Parse ``expected_version`` from body or ``If-Match`` header; None if neither given."""
    body_parsed = _coerce_positive_int(body_version, "expected_version") if body_version is not None else None
    header_parsed = _parse_if_match(if_match)
    if body_parsed is not None and header_parsed is not None and body_parsed != header_parsed:
        raise HTTPException(
            status_code=422,
            detail="expected_version disagrees with If-Match header",
        )
    return body_parsed if body_parsed is not None else header_parsed


def _iso(value: Any) -> Optional[str]:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value) if value is not None else None


def first_for_update(query: Any) -> Any:
    """Lock the first matching row with ``FOR UPDATE`` and refresh any cached identity-map state."""
    populate = getattr(query, "populate_existing", None)
    if callable(populate):
        query = populate()
    lock = getattr(query, "with_for_update", None)
    return (lock() if callable(lock) else query).first()


def assert_lock_version(
    current_version: Optional[int],
    expected_version: Optional[int],
    *,
    resource: str,
    updated_by: Optional[str] = None,
    updated_at: Any = None,
) -> None:
    """Raise HTTP 409 Conflict when ``expected_version`` disagrees with ``current_version``."""
    if expected_version is None:
        return
    current = int(current_version or 1)
    if current != expected_version:
        raise HTTPException(
            status_code=409,
            detail={
                "message": (
                    f"{resource} was modified by another request "
                    f"(expected version {expected_version}, current version {current}). "
                    "Reload and retry."
                ),
                "current_version": current,
                "updated_by": updated_by,
                "updated_at": _iso(updated_at),
            },
        )
