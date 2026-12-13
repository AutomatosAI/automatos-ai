"""EXP-014 (IDEA-028 / IDEA-030) spike: viewer-permissioned read-only BI SQL tile executor.

Runs read-only Postgres BI tile queries inside a ``READ ONLY`` transaction under ``SET LOCAL ROLE``
for an allow-listed viewer role so two viewers opening the same described dashboard see only the
rows their Postgres RLS policies permit (never a shared god-mode service account).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

_SAFE_ROLE = re.compile(r"^[a-z][a-z0-9_]{2,47}$")
_LEADING_SELECT = re.compile(r"^\s*(?:SELECT|WITH)\b", re.IGNORECASE)
_FORBIDDEN_SQL = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|COPY|CALL|DO|EXECUTE|PREPARE|SET|RESET|LOCK)\b",
    re.IGNORECASE,
)


class BiQueryRejected(ValueError):
    """Raised fail-closed when a viewer role or BI SQL statement violates safety rules."""


@dataclass(frozen=True)
class BiTileResult:
    viewer_role: str
    columns: List[str]
    rows: List[Dict[str, Any]]
    truncated: bool


def validate_viewer_role(viewer_role: str, allowed_roles: Iterable[str]) -> str:
    """Validate that ``viewer_role`` is a safe Postgres identifier present in ``allowed_roles``."""
    role = (viewer_role or "").strip()
    if not _SAFE_ROLE.fullmatch(role):
        raise BiQueryRejected(f"Invalid BI viewer role identifier: {viewer_role!r}")
    allowed = {r.strip() for r in allowed_roles}
    if role not in allowed:
        raise BiQueryRejected(f"Viewer role {role!r} is not authorised for this BI tile.")
    return role


def validate_readonly_sql(sql: str) -> str:
    """Allow strictly a single read-only SELECT/WITH query with no semicolons or role/DDL verbs."""
    cleaned = (sql or "").strip()
    if not cleaned:
        raise BiQueryRejected("BI SQL query cannot be empty.")
    if ";" in cleaned or "--" in cleaned or "/*" in cleaned:
        raise BiQueryRejected("BI SQL must be a single statement without semicolons or SQL comments.")
    if not _LEADING_SELECT.match(cleaned):
        raise BiQueryRejected("BI SQL must begin with SELECT or WITH.")
    if _FORBIDDEN_SQL.search(cleaned):
        raise BiQueryRejected("BI SQL contains a forbidden write, DDL, or session-control keyword.")
    return cleaned


def run_viewer_bi_query(
    connection: Any,
    *,
    sql: str,
    viewer_role: str,
    allowed_roles: Sequence[str],
    params: Optional[Mapping[str, Any]] = None,
    max_rows: int = 200,
    timeout_ms: int = 3000,
) -> BiTileResult:
    """Execute ``sql`` in a read-only transaction scoped to ``viewer_role`` via ``SET LOCAL ROLE``."""
    role = validate_viewer_role(viewer_role, allowed_roles)
    stmt = validate_readonly_sql(sql)
    bounded_limit = max(1, min(int(max_rows), 1000))
    bounded_timeout = max(250, min(int(timeout_ms), 15000))

    with connection.cursor() as cur:
        try:
            cur.execute("BEGIN TRANSACTION READ ONLY")
            cur.execute(f"SET LOCAL statement_timeout = '{bounded_timeout}ms'")
            cur.execute(f'SET LOCAL ROLE "{role}"')
            cur.execute(stmt, dict(params or {}))
            fetched = cur.fetchmany(bounded_limit + 1)
            columns = [desc[0] for desc in (cur.description or ())]
        finally:
            cur.execute("ROLLBACK")

    truncated = len(fetched) > bounded_limit
    rows = [dict(zip(columns, row)) for row in fetched[:bounded_limit]]
    return BiTileResult(viewer_role=role, columns=columns, rows=rows, truncated=truncated)
