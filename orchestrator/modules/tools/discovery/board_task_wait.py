"""platform_wait_for_task: wait, inside a chat turn, for a ticket to end (PRD-238 S4)."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from core.database.read_release import release_if_read_only
from modules.tools.discovery.handlers_board_tasks import _agent_name_for, _widget_turn, task_visitor_view
from services.ticket_cards import WAIT_TERMINAL_STATUSES, _progress_line, _wait_budget, _wait_result, task_card
from services.ticket_numbers import NOT_A_CARD_ID, card_id
from services.ticket_refs import by_ticket_number


@by_ticket_number  # PRD-252 R4: takes #0042, answers with numbers
async def wait_for_board_task(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """PRD-238 S4: wait, inside this turn, for a ticket to end — bounded, narrated.

    Re-reads the ticket every ``CHATBOT_WAIT_POLL_S`` seconds for at most
    ``max_wait_seconds`` (capped by ``CHATBOT_WAIT_BUDGET_S``), sending a
    progress line to the turn's stream each time (``services.turn_progress``;
    headless callers get no lines and nothing else changes). Returns the final
    card when the ticket reaches a terminal status, or ``terminal: False`` with
    ``status: still running`` when the budget is spent. Between two looks the
    session holds no transaction and no connection (``release_if_read_only``).
    """
    from core.models.core import BoardTask
    from services import turn_progress

    task_id = params.get("task_id")
    if not task_id:
        return {"success": False, "error": "task_id is required"}
    if card_id(task_id) is None:
        return {"success": False, "error": NOT_A_CARD_ID.format(ref=task_id)}
    task_id = card_id(task_id)

    limit, poll = _wait_budget(params)
    turn_id = params.get("_turn_id")

    def _load():
        db.expire_all()  # see other workers' writes, not this session's cache
        return db.query(BoardTask).filter(
            BoardTask.id == task_id, BoardTask.workspace_id == workspace_id,
        ).first()

    task = _load()
    if not task:
        return {"success": False, "error": f"Task {task_id} not found"}
    agent_name = _agent_name_for(db, task.assigned_agent_id)

    started = time.monotonic()
    waited = 0
    visitor = _widget_turn()
    while task.status not in WAIT_TERMINAL_STATUSES and waited < limit:
        await turn_progress.emit(turn_id, (f"The ticket is still running · {waited} s" if visitor
                                           else _progress_line(task_card(task, agent_name), waited)))
        release_if_read_only(db)
        await asyncio.sleep(min(poll, limit - waited))
        waited = int(time.monotonic() - started)
        task = _load()
        if not task:
            return {"success": False, "error": f"Task {task_id} disappeared while waiting"}

    card = task_visitor_view(task) if visitor else task_card(task, agent_name)
    return _wait_result(task, card, waited, limit, visitor=visitor)
