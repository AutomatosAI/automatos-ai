"""How many things failed, counted as the Activity page lists them (PRD-315 3.1).

The Command Center's Errors card opens Activity's failed items for the period on the page, so it counts those
items: a routine whose run did not end in success, a Playbook run that failed, and a ticket that is blocked or
failed (``services.activity_status_filter`` shows both as failed). Each count reads the same rows, by the same
date, as the feed's own reads, over one workspace.

A count that cannot be read raises. The caller answers with an error: a failed read is never zero failures.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from sqlalchemy import func, or_, text
from sqlalchemy.orm import Session

from core.models.core import BoardTask, RecipeExecution
from services.activity_status_filter import FAILED_ONLY, ticket_statuses

# The feed's own names for the three kinds (``type`` on a feed item).
ROUTINE, PLAYBOOK_RUN, TICKET = "routine", "recipe", "task"
FAILED_RUN_STATUS = "failed"
# The ticket statuses the feed shows as failed.
FAILED_TICKET_STATUSES = ticket_statuses(FAILED_ONLY)

_FAILED_ROUTINES = text("""
    SELECT COUNT(*)
      FROM heartbeat_results
     WHERE workspace_id = :ws_id
       AND source_type IN ('agent', 'orchestrator')
       AND created_at >= :since
       AND status IS DISTINCT FROM 'success'
""")


def _failed_routines(db: Session, workspace_id: Any, since: datetime) -> int:
    return int(db.execute(_FAILED_ROUTINES, {"ws_id": str(workspace_id), "since": since}).scalar() or 0)


def _failed_playbook_runs(db: Session, workspace_id: Any, since: datetime) -> int:
    counted = db.query(func.count(RecipeExecution.id)).filter(
        RecipeExecution.workspace_id == workspace_id,
        RecipeExecution.started_at >= since,
        RecipeExecution.status == FAILED_RUN_STATUS,
    )
    return int(counted.scalar() or 0)


def _failed_tickets(db: Session, workspace_id: Any, since: datetime) -> int:
    touched = or_(BoardTask.started_at >= since, BoardTask.completed_at >= since, BoardTask.updated_at >= since)
    counted = db.query(func.count(BoardTask.id)).filter(
        BoardTask.workspace_id == workspace_id, touched, BoardTask.status.in_(FAILED_TICKET_STATUSES))
    return int(counted.scalar() or 0)


def count_failures(db: Session, workspace_id: Any, since: datetime) -> Dict[str, Any]:
    """``{"total", "by_type": {"routine", "recipe", "task"}}``: what failed in the workspace since ``since``."""
    by_type = {
        ROUTINE: _failed_routines(db, workspace_id, since),
        PLAYBOOK_RUN: _failed_playbook_runs(db, workspace_id, since),
        TICKET: _failed_tickets(db, workspace_id, since),
    }
    return {"total": sum(by_type.values()), "by_type": by_type}


__all__ = ["FAILED_TICKET_STATUSES", "count_failures"]
