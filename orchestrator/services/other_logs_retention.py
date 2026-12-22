"""PRD-313 US-304: how long the logs beside the audit log are kept (§4.8, G10).

``tool_execution_logs``, ``database_query_audit`` and ``credential_audit_logs`` say what ran and how it ended. Their rows
go when the install's audit rows do. What people wrote in them, the SQL and the error messages can hold personal data,
so those are cleared sooner (``LOG_TEXT_RETENTION_DAYS``). Nothing goes from a workspace with a legal hold: the text of
a row can be about anybody.
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional

from sqlalchemy import text

from services.audit_retention import compute_cutoff, effective_retention_days
from services.legal_holds import no_new_holds

logger = logging.getLogger(__name__)

_BATCH = 5000
SHORTEST_TEXT_DAYS = 35  # a week's tool errors are compared with the four before it (services/harness_metrics.py)


@dataclass(frozen=True)
class OtherLog:
    table: str
    written_at: str  # a time without a zone, in UTC
    workspace: str
    free_text: Mapping[str, str]  # each column that can say something about a person, and what it holds once cleared


OTHER_LOGS = (
    OtherLog("tool_execution_logs", "executed_at", "l.workspace_id",
             {"user_query": "NULL", "error_message": "NULL", "input_parameters": "NULL", "output_result": "NULL"}),
    OtherLog("database_query_audit", "created_at",
             "(SELECT s.workspace_id FROM database_knowledge_sources s WHERE s.id = l.source_id)",
             {"natural_language_query": "''", "generated_sql": "NULL", "validated_sql": "NULL", "error_message": "NULL",
              "validation_errors": "NULL"}),
    OtherLog("credential_audit_logs", "created_at",
             "coalesce(l.workspace_id, (SELECT c.workspace_id FROM credentials c WHERE c.id = l.credential_id))",
             {"error_message": "NULL"}),
)

# Each names only what is written above, never anything from a request.
_THESE = """
    WITH these AS (
        SELECT l.id FROM {table} l WHERE l.id > :after AND l.{written_at} < :cutoff AND {which}
          AND NOT EXISTS (SELECT 1 FROM legal_holds h WHERE h.lifted_at IS NULL AND h.workspace_id = {workspace})
        ORDER BY l.id LIMIT :size)
"""
_DELETE = _THESE + "DELETE FROM {table} l USING these WHERE l.id = these.id RETURNING l.id"  # noqa: S608 — names from OTHER_LOGS only
_CLEAR = _THESE + "UPDATE {table} l SET {cleared} FROM these WHERE l.id = these.id RETURNING l.id"  # noqa: S608 — names from OTHER_LOGS only


def text_days(kept: int) -> int:
    """How long the free text stays: never for longer than its row."""
    from config import config

    return min(max(config.LOG_TEXT_RETENTION_DAYS, SHORTEST_TEXT_DAYS), kept)


def _statement(sql: str, log: OtherLog, which: str) -> Any:
    cleared = ", ".join(f"{column} = {empty}" for column, empty in log.free_text.items())
    return text(sql.format(table=log.table, written_at=log.written_at, workspace=log.workspace, which=which, cleared=cleared))


def _still_says_something(log: OtherLog) -> str:
    return "(" + " OR ".join(f"l.{column} IS NOT NULL" if empty == "NULL" else f"l.{column} <> {empty}"
                             for column, empty in log.free_text.items()) + ")"


def _in_batches(db: Any, statement: Any, cutoff: datetime, size: int) -> int:
    """Run it over the table once, a batch and a commit at a time."""
    after = changed = 0
    while True:
        no_new_holds(db)
        ids = db.execute(statement, {"after": after, "cutoff": cutoff.replace(tzinfo=None), "size": size}).scalars().all()
        db.commit()
        if not ids:
            return changed
        after, changed = max(ids), changed + len(ids)


def sweep_other_logs(db: Any, *, now: Optional[datetime] = None, batch_size: int = _BATCH) -> Dict[str, Dict[str, int]]:
    """Delete the rows that expired, and clear the text of those that are past the shorter window. One log that fails
    does not keep the others from being swept; it is raised at the end."""
    now, kept, failed = now or datetime.now(timezone.utc), effective_retention_days(), None
    row_cutoff, text_cutoff = compute_cutoff(now, kept), now - timedelta(days=text_days(kept))
    done: Dict[str, Dict[str, int]] = {}
    for log in OTHER_LOGS:
        try:
            done[log.table] = {
                "deleted": _in_batches(db, _statement(_DELETE, log, "true"), row_cutoff, batch_size),
                "cleared": _in_batches(db, _statement(_CLEAR, log, _still_says_something(log)), text_cutoff, batch_size)}
        except Exception as exc:
            logger.exception("[other_logs] %s could not be swept", log.table)
            db.rollback()
            failed = exc
    _record(db, done, kept)
    if failed is not None:
        raise failed
    return done


def _record(db: Any, done: Dict[str, Dict[str, int]], kept: int) -> None:
    """One row in the install's own log, when anything went."""
    from core.workspaces.audit import AuditService

    if any(Counter(counts).total() for counts in done.values()):
        AuditService(db).log(None, None, "audit:retention_sweep", actor_type="system", resource_type="other_logs",
                             details={"retention_days": kept, "text_days": text_days(kept), "logs": done})
