"""PRD-299 wave 4: ``platform_delete_task``, the board's Delete (``DELETE /api/v1/tasks/{task_id}``).

The registry asks for confirmation, so a person confirms every call. The ticket is named by its number as the
board shows it (``by_ticket_number``), and the route's own function removes it
(``services.board_task_delete.delete_board_task``). On a server key's turn the key's rule
(``key_ticket_deletes.a_keys_delete``) runs first. The answer names the ticket removed by its id and its number;
a failure reads as one fixed sentence (the detail is in the log).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.key_ticket_deletes import a_keys_delete
from services.ticket_refs import by_ticket_number

logger = logging.getLogger(__name__)

NO_TASK_ID = "task_id is required: the ticket's number as the board shows it, e.g. #0042."
NOT_FOUND = "Task {ref} not found"
NOT_DELETED = "The ticket could not be deleted just now. Nothing was deleted. Try again later."


def _ticket_id(raw: Any) -> Optional[int]:
    """The id ``by_ticket_number`` read; None for a reference it left as it was given."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    return int(text) if text.isdigit() else None


def _number(db: Session, workspace_id: Any, task_id: int) -> Optional[str]:
    """The ticket's number as the board shows it, read before it is removed."""
    from core.models.core import BoardTask
    from services.ticket_numbers import ticket_number

    card = db.query(BoardTask).filter(BoardTask.id == task_id, BoardTask.workspace_id == workspace_id).first()
    return ticket_number(db, card) if card is not None else None


@a_keys_delete  # PRD-299 wave 4: a key's delete is held to its rule (a ticket of its workspace, never a Mission's)
@by_ticket_number  # PRD-252 R4: takes the ticket as #0042
async def delete_task(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Remove a ticket of the workspace for good (see the module)."""
    from services.board_task_delete import delete_board_task

    raw = params.get("task_id")
    if raw is None or raw == "":
        return {"success": False, "error": NO_TASK_ID}
    task_id = _ticket_id(raw)
    if task_id is None:
        return {"success": False, "error": NOT_FOUND.format(ref=raw)}
    try:
        number = _number(db, workspace_id, task_id)
        deleted = delete_board_task(db, workspace_id, task_id)
        if not deleted["success"]:
            return {"success": False, "error": NOT_FOUND.format(ref=raw)}
        db.commit()
    except Exception:  # noqa: BLE001 — logged; the caller reads one fixed sentence
        logger.exception("[platform_delete_task] could not delete ticket %s in %s", task_id, workspace_id)
        db.rollback()
        return {"success": False, "error": NOT_DELETED}
    return {**deleted, "number": number}


__all__ = ["NOT_DELETED", "NOT_FOUND", "NO_TASK_ID", "delete_task"]
