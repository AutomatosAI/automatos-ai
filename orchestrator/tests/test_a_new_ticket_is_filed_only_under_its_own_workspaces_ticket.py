"""A new ticket is filed under a parent ticket of its own workspace, or not at all.

The board's create (``POST /api/v1/tasks``) and Auto's filing (``platform_create_task``)
stored ``parent_task_id`` as sent. It is now checked beside the assignee: a whole number
naming a ticket of the same workspace. Anything else is refused before anything is
filed (a 422 on the board, a plain refusal to Auto), and a ticket of another workspace
answers exactly as one that does not exist. A filing refused for its parent is not counted
against a room turn's filing limit.

The board, its workspace and its helpers are the F276 tests' (a new card answers with
its number).
"""
from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException

from api.board_task_create import NO_SUCH_PARENT, PARENT_ID_REFUSAL
from config import config
from core.security.room_turn import RoomTurn, room_turn
from tests.test_f276_a_new_card_answers_with_its_number import _create, _listed, board  # noqa: F401 (fixtures)

NOT_A_TICKET = 2**31 - 2


def _ticket(board, workspace_id: UUID, title: str) -> int:  # noqa: F811
    from core.models.core import BoardTask

    task = BoardTask(workspace_id=workspace_id, title=title, status="inbox")
    board.db.add(task)
    board.db.flush()
    return task.id


def _elsewhere(board, seed_workspace) -> int:  # noqa: F811
    """A ticket of another workspace."""
    return _ticket(board, UUID(seed_workspace()), "Another workspace's ticket")


def _refused(board, **body) -> HTTPException:  # noqa: F811
    with pytest.raises(HTTPException) as refused:
        _create(board, **body)
    return refused.value


def test_the_board_files_a_ticket_under_one_of_its_own(board):  # noqa: F811
    parent = _ticket(board, board.ws, "Onboard The Lantern Room")

    child = _create(board, title="Send the welcome pack", parent_task_id=parent)

    assert child["parent_task_id"] == parent


def test_the_board_answers_another_workspaces_ticket_as_one_that_does_not_exist(board, seed_workspace):  # noqa: F811
    foreign = _refused(board, parent_task_id=_elsewhere(board, seed_workspace))
    missing = _refused(board, parent_task_id=NOT_A_TICKET)

    assert (foreign.status_code, foreign.detail) == (missing.status_code, missing.detail) == (404, NO_SUCH_PARENT)
    assert _listed(board) == {}


@pytest.mark.parametrize("parent", ["abc", True, 1.5, [1], {"id": 1}, ""])
def test_the_board_refuses_a_parent_that_is_not_a_whole_number(board, parent):  # noqa: F811
    refused = _refused(board, parent_task_id=parent)

    assert (refused.status_code, refused.detail) == (422, PARENT_ID_REFUSAL)
    assert _listed(board) == {}


def _auto_files(board, parent, **server):  # noqa: F811
    from modules.tools.discovery.handlers_board_task_review import create_board_task
    from services.ticket_numbers import TicketId

    return asyncio.run(create_board_task(board.db, board.ws, {
        "title": "Send the welcome pack", "description": "Beans, brew guide, price list.",
        "parent_task_id": TicketId(parent), **server}))


def test_auto_files_a_ticket_under_one_of_its_own(board):  # noqa: F811
    from core.models.core import BoardTask

    parent = _ticket(board, board.ws, "Onboard The Lantern Room")

    reply = _auto_files(board, parent)

    assert reply["success"] is True
    assert board.db.get(BoardTask, reply["task_id"]).parent_task_id == parent


def test_auto_is_refused_another_workspaces_ticket_as_one_that_does_not_exist(board, seed_workspace):  # noqa: F811
    foreign = _auto_files(board, _elsewhere(board, seed_workspace))
    missing = _auto_files(board, NOT_A_TICKET)

    assert foreign == missing == {"success": False, "error": NO_SUCH_PARENT}
    assert _listed(board) == {}


def test_a_room_filing_refused_for_its_parent_is_not_counted_against_the_turns_limit(
        board, seed_workspace, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "ROOM_TICKETS_PER_TURN", 1)
    foreign, turn = _elsewhere(board, seed_workspace), f"t-{uuid4().hex}"
    mark = RoomTurn(room_id=str(uuid4()), workspace_id=str(board.ws), asker_id=11, agent_id=42)

    with room_turn(mark):
        answers = [_auto_files(board, foreign, _turn_id=turn) for _ in range(2)]

    assert answers == [{"success": False, "error": NO_SUCH_PARENT}] * 2
    assert _listed(board) == {}
