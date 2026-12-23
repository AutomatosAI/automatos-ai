"""How many documents a workspace holds, counted in SQL (PRD-158 S3, PRD-315 3.3).

``GET /api/documents/team-counts`` answers with these. The pages that show documents load one page
of them, so a figure counted from what a page has loaded is a part, not a total: every total a
person reads comes from here.
"""
from __future__ import annotations

from typing import Any, Dict

from sqlalchemy import func, or_, text

from core.models import Document

# The two statuses a document can end on when its text is in the knowledge base.
FINISHED_STATUSES = ("completed", "processed")
FAILED_STATUS = "failed"
# A row whose status was never written. It is counted, and listed, under this name.
UNKNOWN_STATUS = "unknown"
# A document a cloud drive's sync brought is written as created by this, then the drive's name
# (modules/rag/services/cloud_sync_service).
SYNCED_BY_PREFIX = "cloud_sync_"

_PER_TEAM = text(
    "SELECT LOWER(TRIM(ta)) AS team, COUNT(DISTINCT d.id) AS cnt "
    "FROM documents d, unnest(d.team_access) ta "
    "WHERE d.workspace_id = CAST(:ws AS uuid) AND TRIM(ta) <> '' "
    "GROUP BY LOWER(TRIM(ta)) ORDER BY team"
)
_UNTAGGED = text("SELECT COUNT(*) FROM documents WHERE workspace_id = CAST(:ws AS uuid) AND team_access = '{}'")
_TOTAL = text("SELECT COUNT(*) FROM documents WHERE workspace_id = CAST(:ws AS uuid)")
_AGENT_OUTPUTS = text(
    "SELECT COUNT(*) FROM documents "
    "WHERE workspace_id = CAST(:ws AS uuid) AND source_type = 'agent_output'"
)


def team_counts(db: Any, workspace_id: Any) -> Dict[str, Any]:
    """Every document of the workspace, per team, with no team, in all, and written by agents.

    Teams are lowercased, so mixed-case ``team_access`` gives one count. ``total`` includes the
    documents agents wrote (PRD-164 S3), which ``agent_outputs`` counts on their own.
    """
    scope = {"ws": str(workspace_id)}
    return {
        "counts": {row.team: int(row.cnt) for row in db.execute(_PER_TEAM, scope).fetchall()},
        "untagged": int(db.execute(_UNTAGGED, scope).scalar() or 0),
        "total": int(db.execute(_TOTAL, scope).scalar() or 0),
        "agent_outputs": int(db.execute(_AGENT_OUTPUTS, scope).scalar() or 0),
    }


def scope_counts(query: Any) -> Dict[str, Any]:
    """The documents a list query holds in all, not only its page: how many, their chunks, and how
    many are in each status."""
    rows = query.with_entities(
        Document.status, func.count(Document.id), func.coalesce(func.sum(Document.chunk_count), 0),
    ).group_by(Document.status).all()
    return {
        "total": sum(int(count) for _, count, _ in rows),
        "chunks": sum(int(chunks) for _, _, chunks in rows),
        "statuses": {(status or UNKNOWN_STATUS): int(count) for status, count, _ in rows},
    }


def with_statuses(query: Any, status: str) -> Any:
    """``query`` narrowed to one status, or to several given with commas between them.

    ``unknown`` also takes the rows whose status was never written.
    """
    wanted = [name.strip() for name in status.split(",") if name.strip()]
    listed = Document.status.in_(wanted)
    return query.filter(or_(listed, Document.status.is_(None)) if UNKNOWN_STATUS in wanted else listed)


def with_origin(query: Any, synced: bool) -> Any:
    """``query`` narrowed to the documents a cloud drive's sync brought, or to all the others: those
    people uploaded and agents wrote, and those whose maker was never written (PRD-315 4.11)."""
    from_a_drive = Document.created_by.startswith(SYNCED_BY_PREFIX, autoescape=True)
    return query.filter(from_a_drive if synced else or_(Document.created_by.is_(None), ~from_a_drive))
