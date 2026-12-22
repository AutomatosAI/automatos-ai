"""A ticket id the ticket tools cannot read is refused, and every check reads it the same way.

The board's rules (``ticket_moves``), the closed-ticket guard (``ticket_changes``) and the
cancel's stop (``ticket_cancel``) read a ticket id as a whole number or the digits 0-9. The
handlers read it with ``int()``, which also takes "+12", "1_2" and True: such an id skipped
every check and still moved the card. "abc" raised instead of being refused, and "²" (which
``str.isdigit`` takes) raised inside the number reader. One reader (``ticket_numbers.card_id``)
now serves them all, and an id it cannot read is refused in plain words, naming task_id.

The room's check before an edit and a question's ticket read the id the same way. A ticket's id
is a whole number, so an id sent as a float (12.0) is refused on purpose by every reader: none
takes it as ticket 12.
"""
from __future__ import annotations

import asyncio

from services.ticket_numbers import NOT_A_CARD_ID, card_id, is_bare_ref
from tests import test_1094_a_ticket_with_no_agent_is_never_in_progress as f1094

board = f1094.board     # a workspace, its Content Creator, and the board's notices recorded


def _status(board, **params):
    from modules.tools.discovery.handlers_board_tasks import update_board_task_status

    return asyncio.run(update_board_task_status(board.db, board.ws, params))


def _edit(board, **params):
    from modules.tools.discovery.handlers_board_tasks import update_board_task

    return asyncio.run(update_board_task(board.db, board.ws, params))


def _row(board, task):
    board.db.refresh(task)
    return task


def test_the_reader_takes_a_whole_number_or_plain_digits_only():
    assert [card_id(ref) for ref in (12, "12", " 12 ")] == [12, 12, 12]
    assert [card_id(ref) for ref in ("+12", "1_2", "²", "abc", True, 7.0, None)] == [None] * 7
    assert is_bare_ref("²") is False and is_bare_ref("175") is True


def test_a_move_by_an_id_with_a_plus_is_refused_and_the_card_stays(board):
    task = f1094._ticket(board)     # no one has worked on it: the board would never file it as Done

    out = _status(board, task_id=f"+{task.id}", status="done")

    assert out == {"success": False, "error": NOT_A_CARD_ID.format(ref=f"+{task.id}")}
    assert (_row(board, task).status, task.completed_at) == ("inbox", None)


def test_a_bulk_move_lists_an_id_it_cannot_read_as_failed(board):
    task = f1094._ticket(board)

    out = _status(board, task_ids=[f"+{task.id}"], status="cancelled")

    assert out["success"] is False and out["updated"] == []
    assert out["failed"][0]["error"] == NOT_A_CARD_ID.format(ref=f"+{task.id}")
    assert _row(board, task).status == "inbox"


def test_an_assign_with_an_id_that_is_no_number_is_refused_not_raised(board):
    from modules.tools.discovery.handlers_board_tasks import assign_board_task

    out = asyncio.run(assign_board_task(board.db, board.ws, {"task_id": "abc", "agent_name": "Content Creator"}))

    assert out == {"success": False, "error": NOT_A_CARD_ID.format(ref="abc")}


def test_a_status_call_with_a_superscript_digit_is_refused_not_raised(board):
    out = _status(board, task_id="²", status="cancelled")

    assert out == {"success": False, "error": NOT_A_CARD_ID.format(ref="²")}


def test_a_closed_ticket_is_never_edited_through_an_id_the_guard_cannot_read(board):
    task = f1094._ticket(board, status="closed")

    out = _edit(board, task_id=f"+{task.id}", title="Renamed")

    assert out["success"] is False and _row(board, task).title == "Write the shop descriptions"


def test_a_priority_sent_as_a_list_is_refused_by_name(board):
    task = f1094._ticket(board)

    out = _edit(board, task_id=task.id, priority=["high"])

    assert out["success"] is False and out["error"].startswith("Invalid priority")
    assert _row(board, task).priority == "medium"


def test_an_id_sent_as_a_float_is_refused_by_every_reader_on_purpose(board):
    from modules.tools.discovery.ask_ticket_numbers import NOT_A_TICKET, ticket_asked_about
    from modules.tools.discovery.handlers_board_tasks import get_board_task
    from modules.tools.discovery.room_ticket_rule import _as_an_id

    task = f1094._ticket(board)
    unwrapped = getattr(get_board_task, "__wrapped__", get_board_task)   # the handler's own read, as sent

    out = asyncio.run(unwrapped(board.db, board.ws, {"task_id": float(task.id)}))

    assert out == {"success": False, "error": NOT_A_CARD_ID.format(ref=float(task.id))}
    assert _as_an_id(float(task.id)) is None
    assert ticket_asked_about(board.db, board.ws, float(task.id)) == (float(task.id),
                                                                       NOT_A_TICKET.format(ref=float(task.id)))


def test_the_rooms_check_reads_an_id_as_the_ticket_tools_do():
    from modules.tools.discovery.room_ticket_rule import _as_an_id

    assert [_as_an_id(ref) for ref in (12, "12", " 12 ")] == [12, 12, 12]
    assert [_as_an_id(ref) for ref in ("+12", "1_2", "²", "abc", True, 12.0, None)] == [None] * 7


def test_a_question_about_an_id_no_reader_takes_is_refused_and_never_asked():
    from modules.tools.discovery.ask_ticket_numbers import NOT_A_TICKET, NOT_ON_THE_BOARD, asks_by_ticket_number

    asked = []

    async def ask(db, workspace_id, params):
        asked.append(params)
        return {"success": True}

    for ref in ("+12", True, 12.0):
        out = asyncio.run(asks_by_ticket_number(ask)(None, None, {"subject_type": "board_task", "subject_id": ref}))
        assert out == {"success": False, "error": NOT_A_TICKET.format(ref=ref),
                       "owner_reason": NOT_ON_THE_BOARD, "parked": False}  # PRD-312 US-312-03
    assert asked == []
