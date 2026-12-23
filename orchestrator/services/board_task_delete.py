"""A board ticket removed for good: ``DELETE /api/v1/tasks/{task_id}`` and ``platform_delete_task`` call
``delete_board_task``.

It removes the ticket ``task_id`` of the workspace, and only of the workspace, from the session (the caller
commits). The answer is ``{"success": True, "deleted_id": <id>}``, or ``{"success": False, "error": NOT_FOUND}``
when the workspace has no such ticket.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

NOT_FOUND = "Task not found"


def delete_board_task(db: Session, workspace_id: Any, task_id: int) -> Dict[str, Any]:
    """Remove the workspace's ticket ``task_id`` from the session (see the module)."""
    from core.models.core import BoardTask

    task = db.query(BoardTask).filter(BoardTask.id == task_id, BoardTask.workspace_id == workspace_id).first()
    if task is None:
        return {"success": False, "error": NOT_FOUND}
    db.delete(task)
    db.flush()
    logger.info("[BoardTasks] Deleted task %d", task_id)
    return {"success": True, "deleted_id": task_id}


__all__ = ["NOT_FOUND", "delete_board_task"]
