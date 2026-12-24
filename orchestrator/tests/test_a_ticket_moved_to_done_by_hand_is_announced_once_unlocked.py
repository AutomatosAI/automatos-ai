"""A person's move of a ticket to Done, by the general PATCH or by a drag, tells the owner once.

The notice and the report go out after the move is committed: they can wait on a slow channel, and the
ticket's row must not stay locked meanwhile. A repeat of Done (a retry, or an edit that carries the
status along) tells nobody again.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from tests import test_prd252_drags_match_buttons as drags
from tests.test_board_task_handlers import _FakeSession

ROUTES = ("update_task", "update_task_status")


@pytest.fixture
def move(monkeypatch):
    """``move(route, task, status)``: how many commits had been made at each notice."""
    from api import board_tasks as bt

    commits_at_notice = []

    async def _completed(db, workspace_id, task):
        commits_at_notice.append(db.commits)

    monkeypatch.setattr(bt, "_dispatch_task_complete", _completed)
    monkeypatch.setattr(bt, "notify_board_event", lambda *a, **k: None)

    def run(route, task, status):
        db = _FakeSession(agent=NS(id=5), task=task)
        answer = asyncio.run(getattr(bt, route)(task.id, drags._Req({"status": status}), ctx=drags.CTX, db=db))
        assert (answer["status"], task.status) == (status, status)
        return commits_at_notice

    return run


@pytest.mark.parametrize("route", ROUTES)
def test_the_notice_waits_for_the_moves_commit(move, route):
    task = drags._ticket("blocked", workspace_seq=61)

    assert move(route, task, "done") == [1]


@pytest.mark.parametrize("route", ROUTES)
def test_a_ticket_already_done_is_not_announced_again(move, route):
    task = drags._ticket("done", workspace_seq=61)

    assert move(route, task, "done") == []
