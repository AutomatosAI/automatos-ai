"""A wait for a ticket gives its database connection back between two looks at it.

Two waits read the ticket, slept and read again inside one open transaction: a Mission's or a Playbook's step that a
Claude Code session works (up to an hour), and platform_wait_for_task inside a chat turn. Each kept a connection of
the pool for as long as it waited. On the real database: the pool is counted while each wait sleeps.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest
from sqlalchemy import create_engine, text


@pytest.fixture(scope="module")
def engine():
    from core.database.database import get_database_url

    try:
        eng = create_engine(get_database_url(), pool_pre_ping=True)
        with eng.connect() as c:
            c.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"counting a pool's connections needs a reachable Postgres: {exc}")
    yield eng
    eng.dispose()


@pytest.fixture
def ticket(new_session):
    """(workspace id, ticket id): one ticket being worked."""
    from core.models.core import BoardTask

    ws = uuid.uuid4()
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'waits')"), {"id": str(ws)})
    s.commit()
    task = BoardTask(workspace_id=ws, title="Count the stock", status="in_progress", priority="medium")
    s.add(task)
    s.commit()
    task_id = task.id
    s.close()
    yield ws, task_id
    s = new_session.sweep()
    s.execute(text("DELETE FROM board_tasks WHERE workspace_id = CAST(:w AS uuid)"), {"w": str(ws)})
    s.execute(text("DELETE FROM workspaces WHERE id = CAST(:w AS uuid)"), {"w": str(ws)})
    s.commit()
    s.close()


@pytest.fixture
def held_while_asleep(engine, ticket, monkeypatch):
    """The connections in use at each sleep. The ticket is done, by another connection, after the second."""
    held = []

    async def asleep(_seconds):
        held.append(engine.pool.checkedout())
        if len(held) == 2:
            with engine.begin() as other:
                other.execute(text("UPDATE board_tasks SET status = 'done', result = '204 bags' WHERE id = :id"),
                              {"id": ticket[1]})

    monkeypatch.setattr(asyncio, "sleep", asleep)
    return held


def test_a_step_waiting_on_its_session_holds_no_connection(new_session, ticket, held_while_asleep):
    from services import cli_ticket_lane as lane

    db = new_session()
    result = asyncio.run(lane._wait_for_ticket(db, ticket[1], "ticket", timeout_s=None, hard_timeout_s=None,
                                               poll_s=0.5, on_poll=None))
    db.close()

    assert (result["status"], result["result"]) == ("success", "204 bags")
    assert held_while_asleep == [0, 0]


def test_a_chat_turn_waiting_on_a_ticket_holds_no_connection(new_session, ticket, held_while_asleep):
    from modules.tools.discovery.board_task_wait import wait_for_board_task

    db = new_session()
    result = asyncio.run(wait_for_board_task(db, ticket[0], {"task_id": ticket[1]}))
    db.close()

    assert result["terminal"] is True and result["status"] == "done"
    assert held_while_asleep == [0, 0]
