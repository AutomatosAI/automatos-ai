"""PRD-289 §5.11: a room's scheduled tasks and Watches, as the platform tools and the other readers see them.

* In a room's turn a platform tool lists that room's rows alone (``platform_list_scheduled_tasks``,
  ``platform_list_watches``, ``platform_get_watch``, ``platform_get_schedule``'s tasks, the board snapshot).
* In any other turn a room's rows are left out: listed nowhere, read as a Watch that does not exist, cancelled by
  no tool (``platform_cancel_scheduled_task``, ``platform_cancel_watch`` answer "not found" and change nothing),
  named on no card, and a Watch set on a ticket a room watches answers with a Watch's keys and none of the
  room's words.
* The owner's check-in never carries a room's skipped run or its Watch's events.
* A row that is no room's is read as before.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from core.models.watches import Watch
from core.security.room_turn import room_turn
from modules.tools.discovery import handlers_scheduling, handlers_watches
from tests.helpers_prd289_later_work import seeded, status_of, stopped  # noqa: F401
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import live, quiet, tasks  # noqa: F401
from tests.helpers_prd289_watches import a_rooms_watch, a_watch, heard, ticket  # noqa: F401

FIXTURES = (db_session, rooms_on, world, tasks, quiet, stopped, heard)
NOW = datetime.now(timezone.utc).replace(microsecond=0)
HOUR = timedelta(hours=1)


def _in(world, where):
    """The mark of the turn ``where`` names: this room's, the other room's, or none."""
    if where == "room":
        return live(world)
    if where == "other_room":
        return live(world, world.outsider, world.other_room)
    return None


def _run(mark, call):
    with room_turn(mark):
        return asyncio.run(call)


# ── scheduled tasks ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("where, shown", [
    ("room", ("rooms",)), ("other_room", ("others",)), ("outside", ("personal", "plain")),
], ids=["this rooms turn", "another rooms turn", "outside a room"])
def test_the_list_tool_lists_a_rooms_tasks_in_its_own_turn_alone(tasks, where, shown):
    world = tasks
    rows = seeded(world)

    listed = _run(_in(world, where), handlers_scheduling.list_scheduled_tasks(world.db, world.home, {}))

    assert [task["id"] for task in listed["tasks"]] == [getattr(rows, name) for name in shown]


@pytest.mark.parametrize("where, shown", [
    ("room", ("rooms",)), ("outside", ("personal", "plain")),
], ids=["this rooms turn", "outside a room"])
def test_the_calendar_tool_and_the_board_snapshot_keep_to_the_same_rule(tasks, where, shown):
    from modules.tools.discovery.handlers_analytics import _scheduled
    from services.activity_scheduled_task_items import scheduled_task_items

    world = tasks
    rows = seeded(world)
    wanted = {getattr(rows, name) for name in shown}

    with room_turn(_in(world, where)):
        calendar = scheduled_task_items(world.db, world.home, NOW, NOW + timedelta(days=14))
        snapshot = _scheduled(world.db, world.home)

    assert {item["scheduled_task_id"] for item in calendar} == wanted
    assert {item["id"] for item in snapshot} == wanted


def test_outside_a_room_a_rooms_task_is_cancelled_by_no_tool(tasks, stopped):
    world = tasks
    rows = seeded(world)

    answer = _run(None, handlers_scheduling.cancel_scheduled_task(world.db, world.home, {"task_id": rows.rooms}))

    assert answer == {"success": False, "error": f"Task {rows.rooms} not found"}
    assert status_of(world, rows.rooms) == "active" and stopped == []


def test_outside_a_room_a_task_that_is_no_rooms_is_cancelled_as_before(tasks):
    world = tasks
    rows = seeded(world)

    answer = _run(None, handlers_scheduling.cancel_scheduled_task(world.db, world.home, {"task_id": rows.personal}))

    assert answer["success"] is True and status_of(world, rows.personal) == "cancelled"


def test_outside_a_room_no_card_names_a_rooms_task(tasks):
    from modules.tools.execution.subject_targets import resolve_targets

    world = tasks
    rows = seeded(world)
    action = "platform_cancel_scheduled_task"

    with room_turn(None):
        hidden, missing = resolve_targets(world.db, world.home, {"task_id": rows.rooms}, action)
        named, _ = resolve_targets(world.db, world.home, {"task_id": rows.plain}, action)
    with room_turn(live(world)):
        in_the_room, _ = resolve_targets(world.db, world.home, {"task_id": rows.rooms}, action)

    assert hidden == [] and [(t.ident, t.name) for t in missing] == [(rows.rooms, None)]
    assert [t.ident for t in named] == [rows.plain] and [t.ident for t in in_the_room] == [rows.rooms]


def test_the_owners_check_in_never_carries_a_rooms_skipped_run(tasks):
    from services.proactive import signals

    world = tasks
    rows = seeded(world)
    world.db.execute(text("UPDATE agent_scheduled_tasks SET task_type = 'one_shot', next_run_at = :at "
                          "WHERE workspace_id = CAST(:ws AS uuid)"), {"at": NOW - HOUR / 2, "ws": str(world.home)})

    found = signals._skipped_runs(world.db, signals._Window(world.home, NOW - HOUR, NOW + timedelta(minutes=1)))

    assert {signal.ref[1] for signal in found} == {str(rows.personal), str(rows.plain)}


# ── Watches ───────────────────────────────────────────────────────────────────

def _watches(world):
    rooms, plain = a_rooms_watch(world), a_watch(world, ticket(world), rooms=False)
    settle(world.db)
    return rooms, plain


@pytest.mark.parametrize("where", ["room", "other_room", "outside"])
def test_the_watch_tools_read_a_rooms_watch_in_its_own_turn_alone(world, heard, where):
    rooms, plain = _watches(world)
    mark = _in(world, where)

    listed = _run(mark, handlers_watches.list_watches(world.db, world.home, {}))
    read = _run(mark, handlers_watches.get_watch(world.db, world.home, {"watch_id": str(rooms.id)}))

    shown = {"room": {str(rooms.id)}, "other_room": set(), "outside": {str(plain.id)}}[where]
    assert {w["id"] for w in listed["watches"]} == shown
    if where == "room":
        assert read["success"] is True and read["watch"]["id"] == str(rooms.id)
    else:
        assert read == {"success": False, "error": f"Watch {rooms.id} not found"}


def test_outside_a_room_a_rooms_watch_is_cancelled_by_no_tool(world, heard):
    rooms, plain = _watches(world)

    answer = _run(None, handlers_watches.cancel_watch(world.db, world.home, {"watch_id": str(rooms.id)}))
    theirs = _run(None, handlers_watches.cancel_watch(world.db, world.home, {"watch_id": str(plain.id)}))

    assert answer == {"success": False, "error": f"Watch {rooms.id} not found in workspace {world.home}"}
    world.db.expire_all()
    assert world.db.get(Watch, rooms.id).status == "watching"
    assert theirs["success"] is True and world.db.get(Watch, plain.id).status == "cancelled"


def test_outside_a_room_a_watch_set_on_a_rooms_ticket_does_not_show_the_rooms_words(world, heard):
    import json

    from modules.tools.discovery.room_watches import NEUTRAL_TITLE
    from tests.helpers_prd289_watches import CRITERIA, TITLE

    rooms, plain = _watches(world)
    call = {"target_type": "board_task", "_agent_id": world.scout, "_created_by": world.boss.clerk_id}

    on_rooms = _run(None, handlers_watches.create_watch(world.db, world.home, {**call, "target_id": rooms.target_id}))
    on_plain = _run(None, handlers_watches.create_watch(world.db, world.home, {**call, "target_id": plain.target_id}))

    assert (on_rooms["success"], on_rooms["existing"]) == (True, True)
    shown, row = on_rooms["watch"], handlers_watches.watch_to_dict(rooms, include_lineage=True)
    named = {"target_type": "board_task", "target_id": rooms.target_id}
    assert set(shown) == set(handlers_watches.watch_to_dict(rooms))
    assert {key: value for key, value in shown.items() if value is not None} == {"title": NEUTRAL_TITLE, **named}
    rooms_values = {json.dumps(value, default=str) for key, value in row.items()
                    if value is not None and key not in named}
    assert [key for key, value in shown.items()
            if key not in named and json.dumps(value, default=str) in rooms_values] == []
    assert TITLE not in json.dumps(on_rooms) and CRITERIA not in json.dumps(on_rooms)
    assert str(rooms.id) not in json.dumps(on_rooms)
    assert on_plain["existing"] is True and on_plain["watch"]["id"] == str(plain.id)
    assert on_plain["watch"]["title"] == TITLE


def test_the_owners_check_in_never_carries_a_rooms_watch_events(world, heard):
    from services.proactive import signals
    from services.watch_service import WatchService

    rooms, plain = _watches(world)
    for watch in (rooms, plain):
        WatchService.ingest(world.db, watch, event_type="missed_run", event_key=f"missed:{watch.id}",
                            summary="A run was missed")
    world.db.flush()
    recorded = world.db.execute(text("SELECT now()")).scalar_one()  # the events' own clock

    found = signals._watch_events(world.db, signals._Window(world.home, recorded - HOUR, recorded + HOUR))

    assert {signal.ref[1] for signal in found} == {str(plain.id)}
