"""Document figures for the context pages: documents processed per hour,
completed documents by file type and the recent RAG queries.

Each figure counts one workspace's documents (and queries). A workspace of None is the
platform admin's view across every workspace, as the stats figure beside them.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy import text

logger = logging.getLogger(__name__)

_DEFAULT_HOURS = 24
_HOURS_BY_RANGE = {"7d": 168, "30d": 720}

_PER_HOUR_SQL = text("""
    SELECT
        DATE_TRUNC('hour', processed_date) as time_bucket,
        COUNT(*) as queries,
        AVG(chunk_count) as avg_chunks
    FROM documents
    WHERE processed_date >= :cutoff
        AND (CAST(:workspace_id AS uuid) IS NULL OR workspace_id = CAST(:workspace_id AS uuid))
    GROUP BY DATE_TRUNC('hour', processed_date)
    ORDER BY time_bucket
""")

_BY_TYPE_SQL = text("""
    SELECT
        file_type,
        COUNT(*) as count,
        SUM(chunk_count) as total_chunks
    FROM documents
    WHERE status = 'completed'
        AND (CAST(:workspace_id AS uuid) IS NULL OR workspace_id = CAST(:workspace_id AS uuid))
    GROUP BY file_type
    ORDER BY count DESC
""")


_RECENT_QUERIES_SQL = text("""
    SELECT
        id,
        query,
        results_count,
        execution_time_ms,
        metadata,
        timestamp
    FROM document_usage
    WHERE event_type = 'rag_query' AND query IS NOT NULL
        AND (CAST(:workspace_id AS text) IS NULL OR metadata->>'workspace_id' = CAST(:workspace_id AS text))
    ORDER BY timestamp DESC
    LIMIT :limit
""")


def _workspace_param(workspace_id: Optional[Any]) -> Optional[str]:
    """The workspace as a bound parameter; None keeps every workspace."""
    return str(workspace_id) if workspace_id is not None else None


def documents_per_hour(db: Any, time_range: str = "24h", workspace_id: Optional[Any] = None) -> List[Dict[str, Any]]:
    """Documents processed per hour over the time range, for the performance chart.

    An unreadable table gives an empty list; the detail goes to the log.
    """
    hours = _HOURS_BY_RANGE.get(time_range, _DEFAULT_HOURS)
    params = {"cutoff": datetime.utcnow() - timedelta(hours=hours), "workspace_id": _workspace_param(workspace_id)}
    try:
        rows = db.execute(_PER_HOUR_SQL, params).fetchall()
    except Exception:  # noqa: BLE001 — the chart shows nothing rather than failing the page
        logger.exception("Error getting performance data")
        return []
    return [
        {
            "time": row.time_bucket.isoformat() if row.time_bucket else None,
            "queries": row.queries or 0,
            "avgChunks": float(row.avg_chunks or 0),
        }
        for row in rows
    ]


def documents_by_file_type(db: Any, workspace_id: Optional[Any] = None) -> List[Dict[str, Any]]:
    """Completed documents and their chunks, grouped by file type.

    An unreadable table gives an empty list; the detail goes to the log.
    """
    try:
        rows = db.execute(_BY_TYPE_SQL, {"workspace_id": _workspace_param(workspace_id)}).fetchall()
    except Exception:  # noqa: BLE001 — the chart shows nothing rather than failing the page
        logger.exception("Error getting context sources")
        return []
    return [
        {
            "source": row.file_type or "unknown",
            "count": row.count or 0,
            "chunks": row.total_chunks or 0,
        }
        for row in rows
    ]


def recent_queries(db: Any, limit: int, workspace_id: Optional[Any] = None) -> List[Dict[str, Any]]:
    """The newest RAG queries recorded in ``document_usage``, newest first.

    An unreadable table gives an empty list; the detail goes to the log.
    """
    params = {"limit": limit, "workspace_id": _workspace_param(workspace_id)}
    try:
        rows = db.execute(_RECENT_QUERIES_SQL, params).fetchall()
    except Exception:  # noqa: BLE001 — the list shows nothing rather than failing the page
        logger.exception("Error getting recent queries")
        return []
    return [
        {
            "id": row.id,
            "query": row.query,
            "type": "rag_query",
            "resultsCount": row.results_count or 0,
            "responseTime": row.execution_time_ms or 0,
            "metadata": row.metadata or {},
            "timestamp": row.timestamp.isoformat() if row.timestamp else None,
        }
        for row in rows
    ]
