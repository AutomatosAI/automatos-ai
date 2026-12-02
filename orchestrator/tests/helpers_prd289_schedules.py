"""Shared fixtures for the PRD-289 room schedule tests (``test_prd289_room_schedules_*``).

They run on the room ``world`` (``tests/helpers_prd289_rooms.py``): Ed (an editor) made the room ``Launch``,
Vic (a viewer) and the agent Scout are members of it.

``agent_scheduled_tasks`` is raw DDL (alembic prd77) that the test schema's ``create_all`` never builds: each
test gets a temporary table of the migration's shape (as ``tests/test_f224_a_parent_that_ends_stops_its_sessions``
does, with the columns of ``tests/test_prd268w3_follow_up_routes``), which shadows any real one and goes with
the test's transaction.
"""
from __future__ import annotations

import json
from types import SimpleNamespace as NS
from typing import Any, Optional

import pytest
from sqlalchemy import text

from core.security.room_turn import RoomTurn

SCHEDULED_TASKS = """
    CREATE TEMP TABLE agent_scheduled_tasks (
        id SERIAL PRIMARY KEY, workspace_id UUID NOT NULL, created_by_agent_id INTEGER,
        target_agent_id INTEGER, task_type VARCHAR(20) NOT NULL DEFAULT 'one_shot',
        description TEXT NOT NULL, schedule VARCHAR(100) NOT NULL, max_runs INTEGER,
        run_count INTEGER NOT NULL DEFAULT 0, status VARCHAR(20) NOT NULL DEFAULT 'active',
        last_run_at TIMESTAMPTZ, next_run_at TIMESTAMPTZ, last_error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        created_by_user_id VARCHAR(255), deliver_as VARCHAR(20) NOT NULL DEFAULT 'chat', payload JSONB,
        origin_chat_id UUID, for_user_id INTEGER,
        CONSTRAINT ck_scheduled_task_deliver_as CHECK (deliver_as IN ('chat', 'board_task', 'follow_up')))
"""
WORDS = "Post the launch checklist status"
TOMORROW = "2099-01-01T09:00:00Z"


@pytest.fixture
def tasks(world):
    """The temporary ``agent_scheduled_tasks`` table, in ``world``'s session."""
    world.db.execute(text("DROP TABLE IF EXISTS pg_temp.agent_scheduled_tasks"))
    world.db.execute(text(SCHEDULED_TASKS))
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


__all__ = ["SCHEDULED_TASKS", "TOMORROW", "WORDS", "a_row", "live", "quiet", "room_audit", "tasks", "the_row"]
