"""A one-shot scheduled task that is skipped when it is due is closed, with the reason.

Its time does not come again. The skip left the row active with nothing on it: the schedule list kept showing a
task that would never run, and the conversation it came from heard nothing. A recurring task is untouched (it
runs at its next time), and so is a follow-up, which its person's list shows as missed.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from services import scheduled_task_service as service
from services.scheduled_task_endings import UNPAID

PAUSED = "Its module is off."
CHAT = "7c1f2f0e-0000-4000-8000-000000000001"


class _Db:
    """Finds ``row`` and records what the row was closed with."""

    def __init__(self, row):
        self.row, self.closed_with = row, []

    def execute(self, statement, params=None):
        if "SET status = :status" in str(statement):
            self.closed_with.append((params["status"], params["error"]))
        return NS(fetchone=lambda: self.row)

    def commit(self): ...

    def rollback(self): ...

    def close(self): ...


@pytest.fixture
def due(monkeypatch):
    """Fire a task while something skips it: what its row was closed with, and what its conversation heard."""
    why = NS(unpaid=True, room=False)
    monkeypatch.setattr(service, "skipped_for_credits", lambda db, task, task_id: why.unpaid)
    monkeypatch.setattr("services.module_host.module_paused.agent_id_paused", lambda db, agent_id: PAUSED)
    monkeypatch.setattr("services.rooms.schedules.is_a_rooms_task", lambda db, task: why.room)

    async def never(db, task, task_id):
        raise AssertionError("a skipped task ran")

    monkeypatch.setattr(service.ScheduledTaskService, "_deliver", staticmethod(never))

    def fire(*, unpaid=True, room=False, **row):
        why.unpaid, why.room = unpaid, room
        task = NS(**{"id": 7, "description": "Send the menu", "deliver_as": "chat", "target_agent_id": 3,
                     "max_runs": None, "run_count": 0, "task_type": "one_shot", "workspace_id": "ws-1",
                     "origin_chat_id": CHAT, "payload": None, **row})
        db, told = _Db(task), []
        monkeypatch.setattr("core.database.database.SessionLocal", lambda: db)
        monkeypatch.setattr("services.chat_messenger.deliver_background_message",
                            lambda _db, **kw: told.append((kw["chat_id"], kw["text"])))
        asyncio.run(service.ScheduledTaskService.execute_task(7))
        return db.closed_with, told

    return fire


@pytest.mark.parametrize("unpaid, reason", [(True, UNPAID), (False, PAUSED)])
def test_a_skipped_one_shot_is_closed_and_its_conversation_hears_why(due, unpaid, reason):
    closed, told = due(unpaid=unpaid)
    assert closed == [("failed", reason)]
    assert told == [(CHAT, f"This scheduled task was not done. {reason}")]


def test_one_with_no_conversation_still_keeps_why_on_its_row(due):
    assert due(origin_chat_id=None) == ([("failed", UNPAID)], [])


def test_a_rooms_one_shot_is_paused_so_it_can_be_resumed(due):
    assert due(room=True) == ([("paused", UNPAID)], [])


@pytest.mark.parametrize("row", [{"task_type": "recurring"}, {"deliver_as": "follow_up"}])
@pytest.mark.parametrize("unpaid", [True, False])
def test_a_recurring_task_and_a_follow_up_are_left_as_they_are(due, unpaid, row):
    assert due(unpaid=unpaid, **row) == ([], [])
