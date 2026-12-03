"""Shared fixtures for the PRD-289 room schedule tests (``test_prd289_room_schedules_*``).

They run on the room ``world`` (``tests/helpers_prd289_rooms.py``): Ed (an editor) made the room ``Launch``,
Vic (a viewer) and the agent Scout are members of it.

``agent_scheduled_tasks`` is raw DDL (alembic prd77) that the test schema's ``create_all`` never builds: each
test gets a temporary table of the migrations' shape (``helpers_prd289_rooms.scheduled_tasks_table``, which
``world`` calls), which shadows any real one and goes with the test's transaction.
"""
from __future__ import annotations

import json
from types import SimpleNamespace as NS
from typing import Any, Optional

import pytest
from sqlalchemy import text

from core.security.room_turn import RoomTurn

WORDS = "Post the launch checklist status"
TOMORROW = "2099-01-01T09:00:00Z"


@pytest.fixture
def tasks(world):
    """``world``, with its temporary ``agent_scheduled_tasks`` table (made by ``world`` before its seed settles, so
    a route's rollback never takes it)."""
    return world


@pytest.fixture
def quiet(monkeypatch):
    """The scheduler's job registry and the owner's notification, recorded instead of reached."""
    from services.scheduled_task_service import ScheduledTaskService

    said = NS(announced=[], registered=[], rescheduled=[])

    async def _announce(self, **kw):
        said.announced.append(kw)

    monkeypatch.setattr(ScheduledTaskService, "_announce_new_schedule", _announce)
    monkeypatch.setattr(ScheduledTaskService, "_register_with_scheduler",
                        lambda self, *a, **kw: said.registered.append(a))
    monkeypatch.setattr(ScheduledTaskService, "_reschedule", lambda self, *a: said.rescheduled.append(a))
    return said


def live(world, asker=None, room=None) -> RoomTurn:
    """The mark of a mention in ``room`` (``world.room``) by ``asker`` (Ed), answered by Scout."""
    return RoomTurn(room_id=str((room or world.room).id), workspace_id=str(world.home),
                    asker_id=(asker or world.ed).pk, agent_id=world.scout)


def a_row(world, *, origin: Any = None, payload: Optional[dict] = None, agent: Optional[int] = None,
          status: str = "active", deliver_as: str = "chat", workspace=None) -> int:
    """A scheduled row, written as the service writes one; its id."""
    return world.db.execute(text(
        "INSERT INTO agent_scheduled_tasks (workspace_id, created_by_agent_id, target_agent_id, task_type, "
        "description, schedule, status, deliver_as, payload, origin_chat_id) VALUES (CAST(:ws AS uuid), :a, :a, "
        "'recurring', :d, '0 9 * * 1', :s, :deliver, CAST(:p AS jsonb), CAST(:o AS uuid)) RETURNING id"),
        {"ws": str(workspace or world.home), "a": agent or world.scout, "d": WORDS, "s": status,
         "deliver": deliver_as, "p": json.dumps(payload) if payload is not None else None,
         "o": str(origin) if origin else None}).scalar_one()


def the_row(world, task_id: int) -> Any:
    world.db.expire_all()
    return world.db.execute(text("SELECT * FROM agent_scheduled_tasks WHERE id = :id"), {"id": task_id}).one()


def room_audit(world, action: str) -> list:
    return world.db.execute(text(
        "SELECT user_id, resource_id, details FROM audit_logs WHERE workspace_id = CAST(:w AS uuid) "
        "AND action = :a ORDER BY id"), {"w": str(world.home), "a": action}).fetchall()


__all__ = ["TOMORROW", "WORDS", "a_row", "live", "quiet", "room_audit", "tasks", "the_row"]
