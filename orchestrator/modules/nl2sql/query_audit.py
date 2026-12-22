"""PRD-313 US-107: every query sent to a connected database leaves a row in the workspace's audit log.

The row names the database, who asked and how it ended. The question, the SQL and the answer stay in
``database_query_audit``: they can hold personal data, so the row holds none of them. A query that was
refused before it reached the database leaves no row here.
"""
from __future__ import annotations

import functools
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from core.workspaces.audit import AuditService

QUERIED, RESOURCE = "database:queried", "database_source"
QUESTION, TEMPLATE, SQL = "question", "template", "sql"  # what the query came from

Answer = Tuple[List[str], List[Dict[str, Any]]]


@dataclass
class Query:
    """One query while it runs. ``rows`` is how many it returned, once it has."""

    rows: Optional[int] = None


@contextmanager
def recorded_query(source: Any, came_from: str) -> Iterator[Query]:
    """Around one query to ``source``. The row is written after it, whether it worked or not. A row that cannot
    be written is counted (``AuditService.log``) and does not lose the person their answer."""
    query, began = Query(), time.monotonic()
    try:
        yield query
    finally:
        _record(source, came_from, query, int((time.monotonic() - began) * 1000))


def _record(source: Any, came_from: str, query: Query, duration_ms: int) -> None:
    from core.database.database import SessionLocal

    workspace_id = getattr(source, "workspace_id", None)
    if workspace_id is None:
        return
    outcome = {"outcome": "failed"} if query.rows is None else {"outcome": "succeeded", "row_count": query.rows}
    with SessionLocal() as db:
        AuditService(db).log(
            workspace_id, None, QUERIED, resource_type=RESOURCE, resource_id=getattr(source, "id", None),
            resource_name=getattr(source, "name", None),
            details={"came_from": came_from, "duration_ms": duration_ms, **outcome})


def leaves_an_audit_row(run: Callable[..., Answer]) -> Callable[..., Answer]:
    """For the one method that sends a question's or a template's SQL to a source."""
    @functools.wraps(run)
    def recorded(
        self: Any, source: Any, credentials: Dict[str, Any], sql: str, params: Optional[Dict[str, Any]] = None,
    ) -> Answer:
        with recorded_query(source, QUESTION if params is None else TEMPLATE) as query:
            columns, rows = run(self, source, credentials, sql, params=params)
            query.rows = len(rows)
            return columns, rows
    return recorded


__all__ = ["QUERIED", "QUESTION", "RESOURCE", "SQL", "TEMPLATE", "leaves_an_audit_row", "recorded_query"]
