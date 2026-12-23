"""How platform_update_task and platform_update_task_status read the ticket id they were sent.

Each reads ``task_id`` the one way every ticket tool reads it (``services.ticket_numbers.card_id``):
a whole number or the digits 0-9 as text. A call that sends none is refused as before; one whose id
the reader cannot take ("+12", "1_2", 7.0, True) is refused naming it (``NOT_A_CARD_ID``), never
read as some other ticket. Kept here so the two handlers stay the size they were.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from services.ticket_numbers import NOT_A_CARD_ID, card_id

Refusal = Dict[str, Any]

TASK_ID_REQUIRED = "task_id is required"
MOVE_NEEDS = "task_id (or task_ids) and status are required"


def ticket_id_or_refusal(params: Dict[str, Any], required: str = TASK_ID_REQUIRED) -> Tuple[Optional[int], Optional[Refusal]]:
    """The ticket id ``params`` gives under task_id, or the answer refusing the call: ``required``
    when it sends none, ``NOT_A_CARD_ID`` when ``card_id`` cannot read it."""
    task_id = params.get("task_id")
    if not task_id:
        return None, {"success": False, "error": required}
    read = card_id(task_id)
    if read is None:
        return None, {"success": False, "error": NOT_A_CARD_ID.format(ref=task_id)}
    return read, None


def moved_ticket_or_refusal(params: Dict[str, Any]) -> Tuple[Optional[int], Optional[Refusal]]:
    """The ticket id a one-card status call moves, or the answer refusing it: no status, no
    task_id, or a task_id ``card_id`` cannot read."""
    if not params.get("status"):
        return None, {"success": False, "error": MOVE_NEEDS}
    return ticket_id_or_refusal(params, MOVE_NEEDS)


__all__ = ["MOVE_NEEDS", "TASK_ID_REQUIRED", "moved_ticket_or_refusal", "ticket_id_or_refusal"]
