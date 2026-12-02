"""PRD-289 Wave 1 (§5.6, US-106): a room's turn is never scored, and the eval dataset leaves rooms out.

* ``FutureAGIService.schedule_live_eval`` (the chat pipeline's per-turn hook) schedules nothing in a room's turn;
  any other turn is scheduled as before.
* ``_collect_optimization_dataset`` reads no room's messages. Real Postgres and the room ``world``
  (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from core.models.core import Chat
from core.security.room_turn import RoomTurn, room_turn
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import Kept

FIXTURES = (db_session, rooms_on, world)
LATER = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=3650)  # newest, inside the dataset's limit


def _service(monkeypatch):
    from core.services import futureagi_service

    service = object.__new__(futureagi_service.FutureAGIService)
    service._scoring_flag, service._live_tasks = None, set()
    monkeypatch.setattr(type(service), "is_available", property(lambda self: True))
    created = MagicMock()
    monkeypatch.setattr(futureagi_service.asyncio, "create_task", created)
    monkeypatch.setattr(service, "eval_live_traffic", MagicMock())
    return service, created


@pytest.mark.parametrize("in_a_room", [True, False], ids=["in a room", "any other turn"])
def test_a_rooms_turn_is_not_scored(monkeypatch, in_a_room):
    service, created = _service(monkeypatch)
    mark = RoomTurn(room_id="5d1c2f9e-0000-4000-8000-000000000006", workspace_id="ws-1", asker_id=9, agent_id=42)

    with room_turn(mark if in_a_room else None):
        service.schedule_live_eval("What did we agree?", "Friday at 10.")

    assert created.call_count == (0 if in_a_room else 1)


def _exchange(world, chat, asked, answered):
    for offset, (role, words) in enumerate((("user", asked), ("assistant", answered))):
        world.db.execute(text(
            "INSERT INTO messages (id, chat_id, workspace_id, role, parts, created_at) VALUES (CAST(:id AS uuid), "
            "CAST(:c AS uuid), CAST(:ws AS uuid), :r, CAST(:p AS jsonb), :at)"),
            {"id": str(uuid.uuid4()), "c": str(chat.id), "ws": str(world.home), "r": role,
             "at": LATER + timedelta(seconds=offset), "p": json.dumps([{"type": "text", "text": words}])})


def test_the_eval_dataset_leaves_rooms_out(world, monkeypatch):
    from core.services import futureagi_service

    personal = Chat(user_id=world.ed.pk, workspace_id=world.home, title="Ed's notes")
    world.db.add(personal)
    world.db.flush()
    _exchange(world, personal, "Draft the agenda", "Here is the agenda")
    _exchange(world, world.room, "Salary bands for the launch team", "The bands are")
    settle(world.db)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: Kept(world.db))

    service = object.__new__(futureagi_service.FutureAGIService)
    dataset = asyncio.run(service._collect_optimization_dataset(limit=2))

    assert {"input": "Draft the agenda", "output": "Here is the agenda"} in dataset
    assert not [pair for pair in dataset if "Salary" in pair["input"]]
