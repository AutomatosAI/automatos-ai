"""Shared fixtures for the PRD-289 §5.11 tests of who reads and changes a room's later work
(``test_prd289_room_later_work_*``).

They run on the room ``world`` (``tests/helpers_prd289_rooms.py``): Ed (an editor) owns the room ``Launch``; Wat
(an editor) is a viewer of it; Out (an editor) is in no room of it but owns ``other_room``; Boss owns the
workspace and is in neither room; Stranger is of another workspace. Scheduled tasks live in the temporary table
of ``tests/helpers_prd289_schedules.py``.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from services.rooms.schedules import room_payload
from tests.helpers_prd289_rooms import clerk_ctx, settle
from tests.helpers_prd289_schedules import a_row

FIRST = datetime(2030, 1, 1, tzinfo=timezone.utc)


def routes(world, who: str) -> TestClient:
    """A client on the scheduled task, Watch and calendar routers, as one of ``world``'s people, by name."""
    from api import activity, scheduled_tasks, watches

    someone = getattr(world, who)
    ctx = clerk_ctx(someone.workspace_id, someone)
    app = FastAPI()
    for router in (scheduled_tasks.router, watches.router, activity.router):
        app.include_router(router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: world.db
    return TestClient(app)


@pytest.fixture
def stopped(monkeypatch):
    """The firings a status change stops (``board_cancel.stop_scheduled_task_sessions``), recorded instead."""
    import services.board_cancel as board_cancel

    seen = []
    monkeypatch.setattr(board_cancel, "stop_scheduled_task_sessions",
                        lambda db, ws, task_id, status: seen.append((task_id, status)) or [])
    return seen


def seeded(world) -> NS:
    """Four scheduled rows of ``world.home``, newest first in this order: the room's (set for Ed), the other
    room's (set for Out), one posting to a chat that is no room, and one with no origin."""
    rows = NS(rooms=a_row(world, origin=world.room.id, payload=room_payload(world.ed.pk)),
              others=a_row(world, origin=world.other_room.id, payload=room_payload(world.outsider.pk)),
              personal=a_row(world, origin=uuid.uuid4()), plain=a_row(world))
    for age, task_id in enumerate((rows.rooms, rows.others, rows.personal, rows.plain)):
        world.db.execute(text("UPDATE agent_scheduled_tasks SET created_at = :t WHERE id = :id"),
                         {"t": FIRST - timedelta(minutes=age), "id": task_id})
    settle(world.db)
    return rows


def status_of(world, task_id: int) -> str:
    world.db.expire_all()
    return world.db.execute(text("SELECT status FROM agent_scheduled_tasks WHERE id = :id"),
                            {"id": task_id}).scalar_one()


__all__ = ["routes", "seeded", "status_of", "stopped"]
