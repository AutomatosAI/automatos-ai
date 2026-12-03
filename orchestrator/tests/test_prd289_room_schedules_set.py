"""PRD-289 §5.3, §5.11: a scheduled task set, or cancelled, in a room's live turn.

* Set: chat delivery only; its agent an active member of the room able to answer; its origin the room the mark
  names (the server's ``_origin_chat_id``, which must name it); the person it is for the mark's asker, written
  by the server into its payload, whatever the call carries; at most ``ROOM_MAX_SCHEDULED_TASKS`` in the room,
  active or paused; one ``room:schedule_set`` audit row, which never carries the task's words.
* Cancelled: only a task set in this room, with a ``room:schedule_cancelled`` row; any other id answers as one
  that does not exist, before any gate or card, and is left as it was.
* Outside a room a schedule is set as before, with no payload.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``); the scheduler's job registry and the
owner's notification are recorded. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from config import config
from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery import handlers_scheduling
from modules.tools.discovery.room_schedules import (AGENT_NOT_HERE, NO_ASKER_HERE, NOT_THIS_ROOM, ONLY_CHAT,
                                                    ROOM_FULL)
from services.rooms import members
from services.rooms.audit import ROOM_SCHEDULE_CANCELLED, ROOM_SCHEDULE_SET
from tests.helpers_prd289_rooms import agent, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import TOMORROW, WORDS, a_row, live, quiet, room_audit, tasks, the_row  # noqa: F401

FIXTURES = (db_session, rooms_on, world, tasks, quiet)
CANCEL = "platform_cancel_scheduled_task"


def _ask(world, mark=None, **params):
    """``platform_schedule_task`` as the executor hands it on, in the room's turn ``mark`` (Ed's mention)."""
    call = {"task_type": "one_shot", "description": WORDS, "schedule": TOMORROW, "_agent_id": world.scout,
            "_origin_chat_id": str(world.room.id), "_user_id": str(world.ed.pk), **params}
    with room_turn(mark if mark is not None else live(world)):
        return asyncio.run(handlers_scheduling.schedule_task(world.db, world.home, call))


def _rows(world) -> int:
    return world.db.execute(text("SELECT count(*) FROM agent_scheduled_tasks")).scalar_one()


# ── set ───────────────────────────────────────────────────────────────────────

def test_a_schedule_set_in_a_room_posts_back_to_it_for_its_asker(tasks, quiet):
    world = tasks
    answer = _ask(world)

    assert answer["success"] is True, answer
    row = the_row(world, answer["task_id"])
    assert str(row.origin_chat_id) == str(world.room.id)
    assert (row.deliver_as, row.target_agent_id) == ("chat", world.scout)
    assert row.payload == {"origin_room": {"asker_id": world.ed.pk}}


def test_the_person_it_is_for_is_the_marks_whatever_the_call_says(tasks, quiet):
    world = tasks
    forged = {"origin_room": {"asker_id": world.boss.pk}}
    answer = _ask(world, payload=forged, origin_room=forged["origin_room"], asker_id=world.boss.pk,
                  _user_id=str(world.boss.pk))

    assert the_row(world, answer["task_id"]).payload == {"origin_room": {"asker_id": world.ed.pk}}


def test_its_audit_row_names_the_asker_and_never_the_words(tasks, quiet):
    world = tasks
    answer = _ask(world)

    rows = room_audit(world, ROOM_SCHEDULE_SET)
    assert len(rows) == 1
    assert (rows[0].user_id, rows[0].resource_id) == (world.ed.pk, str(world.room.id))
    assert rows[0].details["taskId"] == answer["task_id"]
    assert WORDS not in json.dumps(rows[0].details)


@pytest.mark.parametrize("params, said", [
    ({"deliver_as": "board_task", "title": "Checklist"}, ONLY_CHAT),
    ({"_origin_chat_id": None}, NOT_THIS_ROOM),
], ids=["a ticket filed later", "no origin"])
def test_a_schedule_the_room_does_not_allow_is_not_set(tasks, quiet, params, said):
    world = tasks
    answer = _ask(world, **params)

    assert answer == {"success": False, "error": said}
    assert _rows(world) == 0 and room_audit(world, ROOM_SCHEDULE_SET) == []


def test_a_schedule_that_would_post_into_another_room_is_not_set(tasks, quiet):
    world = tasks
    answer = _ask(world, _origin_chat_id=str(world.other_room.id))

    assert answer == {"success": False, "error": NOT_THIS_ROOM}
    assert _rows(world) == 0


def test_a_schedule_run_by_an_agent_outside_the_room_is_not_set(tasks, quiet):
    world = tasks
    lurker = agent(world.db, world.home, "Lurker")
    settle(world.db)

    assert _ask(world, agent_id=lurker) == {"success": False, "error": AGENT_NOT_HERE}
    assert _ask(world, agent_id=world.elsewhere)["success"] is False
    assert _rows(world) == 0


def test_a_schedule_run_by_an_agent_removed_from_the_room_is_not_set(tasks, quiet):
    world = tasks
    members.mark_left(world.db, world.room.id, agent_id=world.scout)
    settle(world.db)

    assert _ask(world) == {"success": False, "error": AGENT_NOT_HERE}


def test_a_mark_that_names_no_asker_sets_nothing(tasks, quiet):
    world = tasks
    nobody = RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=0, agent_id=world.scout)

    assert _ask(world, nobody) == {"success": False, "error": NO_ASKER_HERE}
    assert _rows(world) == 0


def test_a_room_holds_at_most_its_cap_of_schedules_active_or_paused(tasks, quiet, monkeypatch):
    world = tasks
    monkeypatch.setattr(config, "ROOM_MAX_SCHEDULED_TASKS", 2)
    a_row(world, origin=world.room.id)
    a_row(world, origin=world.room.id, status="paused")  # paused: it can be resumed, so it is counted
    a_row(world, origin=world.other_room.id)  # another room's
    settle(world.db)

    assert _ask(world) == {"success": False, "error": ROOM_FULL.format(cap=2)}
    assert _rows(world) == 3


def test_outside_a_room_a_schedule_is_set_as_before(tasks, quiet):
    world = tasks
    personal = {"_origin_chat_id": None}
    with room_turn(None):
        answer = asyncio.run(handlers_scheduling.schedule_task(world.db, world.home, {
            "task_type": "one_shot", "description": WORDS, "schedule": TOMORROW, "_agent_id": world.scout,
            "deliver_as": "chat", **personal}))

    assert answer["success"] is True
    assert the_row(world, answer["task_id"]).payload is None
    assert room_audit(world, ROOM_SCHEDULE_SET) == []


# ── cancel ────────────────────────────────────────────────────────────────────

def _cancel(world, task_id, mark=None):
    with room_turn(mark):
        return asyncio.run(handlers_scheduling.cancel_scheduled_task(world.db, world.home, {"task_id": task_id}))


def test_a_rooms_schedule_is_cancelled_from_the_room_and_audited(tasks, quiet):
    world = tasks
    task_id = a_row(world, origin=world.room.id, payload={"origin_room": {"asker_id": world.ed.pk}})
    settle(world.db)

    answer = _cancel(world, task_id, live(world, world.vic))

    assert answer["success"] is True and the_row(world, task_id).status == "cancelled"
    rows = room_audit(world, ROOM_SCHEDULE_CANCELLED)
    assert [(r.user_id, r.details) for r in rows] == [(world.vic.pk, {"taskId": task_id})]


@pytest.mark.parametrize("where", ["other_room", "personal", "nowhere"])
def test_any_other_schedule_is_not_found_from_a_room_and_left_alone(tasks, quiet, where):
    world = tasks
    origin = {"other_room": world.other_room.id, "personal": None, "nowhere": None}[where]
    task_id = a_row(world, origin=origin)
    settle(world.db)

    answer = _cancel(world, task_id, live(world))

    assert answer == {"success": False, "error": f"Task {task_id} not found"}
    assert the_row(world, task_id).status == "active"
    assert room_audit(world, ROOM_SCHEDULE_CANCELLED) == []


def test_another_rooms_schedule_is_not_found_before_any_gate_or_card(tasks, quiet):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    world = tasks
    task_id = a_row(world, origin=world.other_room.id)
    settle(world.db)
    executor = PlatformActionExecutor(world.db, world.home)
    executor._full_autonomy = lambda: False
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[CANCEL] = handler

    with room_turn(live(world)):
        answer = asyncio.run(executor.execute(CANCEL, {"task_id": task_id}, {"driving_user_id": world.ed.pk}))

    assert answer == {"success": False, "error": f"Task {task_id} not found"}
    handler.assert_not_called()
    assert world.db.execute(text("SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"),
                            {"w": str(world.home)}).scalar_one() == 0

