"""platform_update_task with status 'blocked' moves the card there, with the reason it was given.

The edit tool's move (``ticket_edit_moves._the_move``) passed on the card, its status, the note
and who drives the call, and left out ``blocked_reason``; the tool did not take one either. The
status tool refuses Blocked without a reason, so the move always failed, after the call's other
fields had already been edited. The reason now goes with the move, and a move to Blocked with no
reason is refused before any field is edited.
"""
from __future__ import annotations

import asyncio

from tests import test_1094_a_ticket_with_no_agent_is_never_in_progress as f1094

board = f1094.board     # a workspace, its Content Creator, and the board's notices recorded
REASON = "Waiting for the supplier's spring price list."


def _edit(board, **params):
    from modules.tools.discovery.handlers_board_tasks import update_board_task

    return asyncio.run(update_board_task(board.db, board.ws, params))


def test_a_move_to_blocked_through_the_edit_tool_lands_with_its_reason(board):
    task = f1094._ticket(board)

    out = _edit(board, task_id=task.id, status="blocked", blocked_reason=REASON)

    board.db.refresh(task)
    assert out["success"] is True
    assert (task.status, task.blocked_reason) == ("blocked", REASON)


def test_a_move_to_blocked_with_no_reason_edits_nothing(board):
    from modules.tools.discovery.ticket_edit_moves import NEEDS_A_REASON

    task = f1094._ticket(board)

    out = _edit(board, task_id=task.id, status="blocked", title="Renamed")

    board.db.refresh(task)
    assert out == {"success": False, "error": NEEDS_A_REASON}
    assert (task.status, task.title) == ("inbox", "Write the shop descriptions")


def test_the_edit_tool_takes_a_blocked_reason():
    from modules.tools.discovery import get_action_registry
    from modules.tools.execution.unified_executor import undeclared_params

    action = get_action_registry().get("platform_update_task")
    params = {"task_id": "#0042", "status": "blocked", "blocked_reason": REASON}
    assert undeclared_params(action, params) == []
    assert action.parameters["properties"]["blocked_reason"]["type"] == "string"
