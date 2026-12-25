"""The board snapshot and summary count in the database, and a part that could not be read is named.

* Needs you is read once for a snapshot, and no whole ticket is loaded, to count the board or to number the listed
  tickets.
* The summary loads the newest failed cards only, never a Mission's step.
* A part of the snapshot that fails answers an empty list and is named in ``unavailable``.

Real Postgres through ``db_session`` (rolled back after each test).
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import event, text

from core.models.core import Agent, BoardTask
from modules.tools.discovery import board_waiting
from modules.tools.discovery import handlers_analytics as ha

LONG_TEXT = "board_tasks.raw_prompt"  # a column only a whole ticket's load reads


@pytest.fixture
def board(db_session, seed_workspace, monkeypatch):
    """Seven failed cards, a failed Mission step, two open tickets, all but one of them the Cook's, and one done
    ticket of another workspace."""
    ws, other = UUID(seed_workspace()), UUID(seed_workspace())
    cook, clerk = (Agent(name=name, agent_type="custom", workspace_id=ws, status="active") for name in ("Cook", "Clerk"))
    db_session.add_all([cook, clerk])
    db_session.flush()

    def ticket(title, status, agent=cook, **fields):
        card = BoardTask(title=title, status=status, assigned_agent_id=agent.id, **{"workspace_id": ws, **fields})
        db_session.add(card)
        db_session.flush()
        return card.id

    failed = [ticket(f"Failed {n}", "failed", error_message="stopped") for n in range(7)]
    ticket("A Mission's step", "failed", source_type="orchestration_task")
    ticket("Menu", "in_progress", priority="high")
    ticket("Rota", "inbox", agent=clerk)
    ticket("Elsewhere", "done", workspace_id=other)
    asked: list = []
    monkeypatch.setattr(board_waiting, "whats_waiting", lambda _db, _ws, person=None: asked.append(1) or {"total": 1})
    monkeypatch.setattr(ha, "_scheduled", _nothing_scheduled)
    return NS(db=db_session, ws=ws, failed=failed, asked=asked)


def _nothing_scheduled(_db, _workspace_id):
    return []


def _answer(board, handler):
    """The handler's answer and the statements it ran."""
    seen: list = []

    def record(_conn, _cursor, statement, *_rest):
        seen.append(statement)

    connection = board.db.connection()
    event.listen(connection, "before_cursor_execute", record)
    try:
        return asyncio.run(handler(board.db, board.ws, {})), seen
    finally:
        event.remove(connection, "before_cursor_execute", record)


def test_a_snapshot_reads_needs_you_once_and_counts_without_loading_the_board(board):
    snapshot, statements = _answer(board, ha.board_snapshot)

    assert board.asked == [1]
    assert [s for s in statements if LONG_TEXT in s] == []
    assert {ticket["title"]: ticket["number"] for ticket in snapshot["open_tasks"]}["Menu"] == "#0008"
    assert snapshot["counts"] == {
        "by_status": {"failed": 8, "in_progress": 1, "inbox": 1}, "by_priority": {"medium": 9, "high": 1},
        "busiest_agents": [{"agent": "Cook", "task_count": 9}, {"agent": "Clerk", "task_count": 1}]}
    assert (snapshot["open_task_count"], snapshot["open_task_total"]) == (10, 10)
    assert "unavailable" not in snapshot


def test_a_summary_loads_the_newest_failed_cards_only(board):
    summary, statements = _answer(board, ha.board_summary)

    assert summary["total_tasks"] == 10
    assert [card["id"] for card in summary["failed_tasks"]] == sorted(board.failed, reverse=True)[:5]
    whole = [s for s in statements if LONG_TEXT in s]
    assert len(whole) == 1 and "LIMIT" in whole[0]


def test_a_part_that_cannot_be_read_is_named_and_the_rest_answers(board, monkeypatch, caplog):
    def broken(db, _workspace_id):
        return db.execute(text("SELECT * FROM no_such_table_here")).fetchall()

    monkeypatch.setattr(ha, "_recently_finished", broken)
    with caplog.at_level(logging.ERROR, logger=ha.__name__):
        snapshot, _ = _answer(board, ha.board_snapshot)

    assert snapshot["success"] is True and snapshot["unavailable"] == ["recently_finished"]
    assert snapshot["recently_finished"] == [] and len(snapshot["open_tasks"]) == 10
    assert "no_such_table_here" in caplog.text and "no_such_table_here" not in str(snapshot)
