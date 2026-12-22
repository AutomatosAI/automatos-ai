"""A workspace's archived Missions (moved out of api/missions.py, PRD-82B US-009).

A finished Mission older than the retention period is moved into ``orchestration_archive`` (its run row is
deleted, ``CoordinatorService``'s archive step). ``GET /api/missions/archive`` and
``GET /api/missions/archive/{archive_id}`` read it here, and so do ``platform_list_archived_missions`` and
``platform_get_archived_mission`` (PRD-299 wave 4). Every read is scoped to one workspace.

Each function answers ``{"success": True, ...}`` or ``{"success": False, "error": ..., "status": ...}``, where
``status`` is the HTTP status the route answers the refusal with.
"""
from __future__ import annotations

from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy import and_
from sqlalchemy.orm import Session

from core.models.orchestration import OrchestrationArchive
from core.models.orchestration_enums import RunState
from modules.socials.text_search import LIKE_ESCAPE, escape_like

DEFAULT_LIMIT = 20
MAX_LIMIT = 100
MAX_OFFSET = 10_000
MAX_SEARCH_CHARS = 200
BAD_REQUEST, NOT_FOUND_STATUS = 400, 404
INVALID_STATE = "Invalid state: '{state}'. Valid terminal states: completed, failed, cancelled"
NOT_FOUND = "Archived mission not found"
SUMMARY_ONLY = ("task_count", "tokens_used")


def _iso(when: Any) -> Optional[str]:
    return when.isoformat() if when else None


def archive_row(archive: OrchestrationArchive) -> Dict[str, Any]:
    """One archived Mission's summary row, as the archive list gives it."""
    data = archive.archive_data or {}
    return {
        "id": str(archive.id),
        "original_run_id": str(archive.original_run_id),
        "goal": archive.goal,
        "state": archive.state,
        "created_by": archive.created_by,
        "created_at": _iso(archive.created_at),
        "completed_at": _iso(archive.completed_at),
        "archived_at": _iso(archive.archived_at),
        "task_count": len(data.get("tasks", [])) if data else 0,
        "tokens_used": data.get("run", {}).get("tokens_used", 0) if data else 0,
    }


def list_archived(db: Session, workspace_id: Any, search: Optional[str], state: Optional[str], limit: int,
                  offset: int) -> Dict[str, Any]:
    """The workspace's archived Missions, newest archived first: ``search`` found in the goal as written (a
    ``%`` or ``_`` in it matches itself), ``state`` one final state; ``archives``, ``total``, ``limit``,
    ``offset``."""
    query = db.query(OrchestrationArchive).filter(OrchestrationArchive.workspace_id == workspace_id)
    if state:
        try:
            RunState(state)
        except ValueError:
            return {"success": False, "error": INVALID_STATE.format(state=state), "status": BAD_REQUEST}
        query = query.filter(OrchestrationArchive.state == state)
    if search:
        query = query.filter(OrchestrationArchive.goal.ilike(f"%{escape_like(search)}%", escape=LIKE_ESCAPE))
    total = query.count()
    archives = query.order_by(OrchestrationArchive.archived_at.desc()).offset(offset).limit(limit).all()
    return {"success": True, "archives": [archive_row(a) for a in archives], "total": total, "limit": limit,
            "offset": offset}


def get_archived(db: Session, workspace_id: Any, archive_id: Any) -> Dict[str, Any]:
    """One archived Mission of the workspace with its whole snapshot (``archive_data``); not found for an id
    that is no UUID or another workspace's."""
    try:
        wanted = archive_id if isinstance(archive_id, UUID) else UUID(str(archive_id))
    except (TypeError, ValueError, AttributeError):
        return {"success": False, "error": NOT_FOUND, "status": NOT_FOUND_STATUS}
    archive = (db.query(OrchestrationArchive)
               .filter(and_(OrchestrationArchive.id == wanted, OrchestrationArchive.workspace_id == workspace_id))
               .first())
    if archive is None:
        return {"success": False, "error": NOT_FOUND, "status": NOT_FOUND_STATUS}
    row = {k: v for k, v in archive_row(archive).items() if k not in SUMMARY_ONLY}
    return {"success": True, **row, "archive_data": archive.archive_data}


__all__ = ["DEFAULT_LIMIT", "INVALID_STATE", "MAX_LIMIT", "MAX_OFFSET", "MAX_SEARCH_CHARS", "NOT_FOUND",
           "archive_row", "get_archived", "list_archived"]
