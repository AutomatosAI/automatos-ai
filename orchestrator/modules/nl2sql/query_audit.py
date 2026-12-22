"""PRD-313 US-107: every query sent to a connected database leaves a row in the workspace's audit log.

The row names the database, who asked and how it ended. The question, the SQL and the answer stay in
``database_query_audit``: they can hold personal data, so the row holds none of them. A query that was
refused before it reached the database leaves no row here. A question that is asked again after a mistake
leaves one row for each query it sent.

Before it writes SQL, a question looks at which values a column holds. Those are the customer's own data,
so that look leaves a row too (``values``).
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional

from core.workspaces.audit import AuditService

logger = logging.getLogger(__name__)

QUERIED, RESOURCE = "database:queried", "database_source"
QUESTION, TEMPLATE, SQL, VALUES = "question", "template", "sql", "values"  # what the query came from


@dataclass
class Query:
    """One query while it runs. ``rows`` is how many it returned, once it has. A look at a column's values
    says only that it was ``done``."""

    rows: Optional[int] = None
    done: bool = False


@contextmanager
def recorded_query(source: Any, came_from: str) -> Iterator[Query]:
    """Around one query to ``source``. The row is written after it, whether it worked or not. A row that cannot
    be written is logged and counted, and does not lose the person their answer."""
    named = _named(source)  # read now: after the query the source may have left its session
    query, began = Query(), time.monotonic()
    try:
        yield query
    finally:
        try:
            _record(named, came_from, query, int((time.monotonic() - began) * 1000))
        except Exception:
            logger.exception("[query_audit] a query to database source %s was not recorded", named["resource_id"])


def _named(source: Any) -> Dict[str, Any]:
    return {"workspace_id": getattr(source, "workspace_id", None), "resource_id": getattr(source, "id", None),
            "resource_name": getattr(source, "name", None)}


def _outcome(query: Query) -> Dict[str, Any]:
    if query.rows is not None:
        return {"outcome": "succeeded", "row_count": query.rows}
    return {"outcome": "succeeded" if query.done else "failed"}


def _record(named: Dict[str, Any], came_from: str, query: Query, duration_ms: int) -> None:
    from core.database.database import SessionLocal

    if named["workspace_id"] is None:
        logger.warning("[query_audit] database source %s has no workspace, so no log to be in", named["resource_id"])
        return
    with SessionLocal() as db:
        AuditService(db).log(
            named["workspace_id"], None, QUERIED, resource_type=RESOURCE, resource_id=named["resource_id"],
            resource_name=named["resource_name"],
            details={"came_from": came_from, "duration_ms": duration_ms, **_outcome(query)})


__all__ = ["QUERIED", "QUESTION", "RESOURCE", "SQL", "TEMPLATE", "VALUES", "recorded_query"]
