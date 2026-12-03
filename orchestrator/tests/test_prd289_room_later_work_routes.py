"""PRD-289 §5.11: a room's scheduled tasks and Watches are read and changed, through the routes, by its members only.

* ``GET /api/v1/scheduled-tasks``, ``GET /api/v1/watches`` and the calendar (``GET /api/activity/schedule``) list
  a room's row only to an active member of its room still active in the workspace; anyone else (a member of the
  workspace who is not in the room, its owner included, or a caller of another workspace) never sees it. A row
  that is no room's is listed as before, with the same fields, in the same order.
* A room's task is cancelled (``PATCH …/status``, ``POST …/cancel``, ``DELETE``), paused or resumed only by one
  whose room role may post there (owner or member); anyone else, a room viewer included, is answered "not found"
  and nothing changes. A room's Watch is read by a member of its room alone, and cancelled only by one whose room
  role may post there.
* Each change through a route writes the room's audit row (``room:schedule_cancelled``, ``room:schedule_paused``,
  ``room:schedule_resumed``, ``room:watch_cancelled``) with the person as actor, never the task's words or the
  Watch's title, in the same transaction as the change; a change whose row cannot be written is never committed
  and is answered 503.
* A resumed task's next run is re-checked as every run of a room's task is.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from core.models.watches import Watch
from services.rooms import members
from services.rooms.audit import (NOT_SAVED, ROOM_SCHEDULE_CANCELLED, ROOM_SCHEDULE_PAUSED, ROOM_SCHEDULE_RESUMED,
                                  ROOM_WATCH_CANCELLED, RoomNotSaved)
from services.rooms.later_runs import ASKER_LEFT
from services.rooms.schedules import PAUSED_ERROR
from tests.helpers_prd289_later_work import routes, seeded, status_of, stopped  # noqa: F401
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import WORDS, quiet, room_audit, tasks, the_row  # noqa: F401
from tests.helpers_prd289_watches import TITLE, a_rooms_watch, a_watch, heard, ticket  # noqa: F401

FIXTURES = (db_session, rooms_on, world, tasks, quiet, stopped, heard)
BASE = "/api/v1/scheduled-tasks"
NOT_THEIRS = ("outsider", "boss", "stranger")
AUDITED = (ROOM_SCHEDULE_CANCELLED, ROOM_SCHEDULE_PAUSED, ROOM_SCHEDULE_RESUMED)


@pytest.fixture(autouse=True)
def _no_scheduler(quiet, stopped):
    """Every status change's job registry and firings stopped, recorded instead of reached."""
    return quiet, stopped


def _listed(world, who):
    answer = routes(world, who).get(BASE, params={"limit": 100})
    assert answer.status_code == 200, answer.text
    return answer.json()


# ── scheduled tasks: the list ─────────────────────────────────────────────────

@pytest.mark.parametrize("who, shown", [
    ("ed", ("rooms", "personal", "plain")), ("watcher", ("rooms", "personal", "plain")),
    ("outsider", ("others", "personal", "plain")), ("boss", ("personal", "plain")), ("stranger", ()),
], ids=["a room owner", "a room viewer", "a member of another room", "the workspace owner", "another workspace"])
def test_a_rooms_task_is_listed_to_its_members_alone(tasks, who, shown):
    world = tasks
    rows = seeded(world)

    listed = _listed(world, who)

    assert [task["id"] for task in listed["tasks"]] == [getattr(rows, name) for name in shown]


def test_a_task_that_is_no_rooms_is_listed_as_before(tasks):
    world = tasks
    rows = seeded(world)

    member, owner = _listed(world, "ed"), _listed(world, "boss")

    theirs = [task for task in member["tasks"] if task["id"] in (rows.personal, rows.plain)]
    assert theirs == owner["tasks"]
    # The count counts what the reader is shown, by the list's own rule.
    assert (owner["total"], member["total"]) == (len(owner["tasks"]), len(member["tasks"])) == (2, 3)


# ── scheduled tasks: the changes ──────────────────────────────────────────────

CHANGES = {
    "patch cancel": lambda c, i: c.patch(f"{BASE}/{i}/status", json={"status": "cancelled"}),
    "patch pause": lambda c, i: c.patch(f"{BASE}/{i}/status", json={"status": "paused"}),
    "patch resume": lambda c, i: c.patch(f"{BASE}/{i}/status", json={"status": "active"}),
    "cancel": lambda c, i: c.post(f"{BASE}/{i}/cancel"),
    "pause": lambda c, i: c.post(f"{BASE}/{i}/pause"),
    "resume": lambda c, i: c.post(f"{BASE}/{i}/resume"),
    "delete": lambda c, i: c.delete(f"{BASE}/{i}"),
}


def _no_room_audit(world):
    return all(room_audit(world, action) == [] for action in AUDITED)


@pytest.mark.parametrize("who", NOT_THEIRS)
@pytest.mark.parametrize("change", sorted(CHANGES))
def test_a_rooms_task_is_not_found_by_anyone_outside_its_room(tasks, stopped, who, change):
    world = tasks
    rows = seeded(world)

    answer = CHANGES[change](routes(world, who), rows.rooms)

    assert (answer.status_code, answer.json()["detail"]) == (404, f"Task {rows.rooms} not found")
    assert status_of(world, rows.rooms) == "active" and stopped == [] and _no_room_audit(world)


@pytest.mark.parametrize("change", ["patch pause", "patch resume", "pause", "resume"])
def test_a_room_viewer_may_not_pause_or_resume_its_task(tasks, stopped, change):
    world = tasks
    rows = seeded(world)

    answer = CHANGES[change](routes(world, "watcher"), rows.rooms)

    assert answer.status_code == 404
    assert status_of(world, rows.rooms) == "active" and stopped == [] and _no_room_audit(world)


@pytest.mark.parametrize("change", ["patch cancel", "cancel", "delete"])
def test_a_member_of_the_room_who_may_post_cancels_its_task_and_it_is_audited(tasks, change):
    world = tasks
    rows = seeded(world)

    answer = CHANGES[change](routes(world, "ed"), rows.rooms)

    assert answer.status_code == 200 and status_of(world, rows.rooms) == "cancelled"
    (row,) = room_audit(world, ROOM_SCHEDULE_CANCELLED)
    assert (row.user_id, row.resource_id, row.details) == (world.ed.pk, str(world.room.id), {"taskId": rows.rooms})
    assert WORDS not in json.dumps(row.details)


@pytest.mark.parametrize("change", ["patch cancel", "cancel", "delete"])
def test_a_room_viewer_may_not_cancel_its_task(tasks, stopped, change):
    world = tasks
    rows = seeded(world)

    answer = CHANGES[change](routes(world, "watcher"), rows.rooms)

    assert (answer.status_code, answer.json()["detail"]) == (404, f"Task {rows.rooms} not found")
    assert status_of(world, rows.rooms) == "active" and stopped == [] and _no_room_audit(world)


def test_a_member_who_may_post_pauses_and_resumes_its_task_and_each_is_audited(tasks):
    world = tasks
    rows = seeded(world)
    ed = routes(world, "ed")

    assert ed.post(f"{BASE}/{rows.rooms}/pause").status_code == 200
    assert status_of(world, rows.rooms) == "paused"
    assert ed.post(f"{BASE}/{rows.rooms}/resume").status_code == 200
    assert status_of(world, rows.rooms) == "active"

    for action in (ROOM_SCHEDULE_PAUSED, ROOM_SCHEDULE_RESUMED):
        assert [(r.user_id, r.details) for r in room_audit(world, action)] == [(world.ed.pk, {"taskId": rows.rooms})]


def test_a_change_whose_audit_row_cannot_be_written_is_undone(tasks, quiet, monkeypatch):
    import services.rooms.schedules as schedules

    world = tasks
    rows = seeded(world)

    def _refused(*args, **kwargs):
        raise RoomNotSaved(NOT_SAVED)

    monkeypatch.setattr(schedules, "audited", _refused)
    answer = routes(world, "ed").post(f"{BASE}/{rows.rooms}/pause")

    assert (answer.status_code, answer.json()["detail"]) == (503, NOT_SAVED)
    assert status_of(world, rows.rooms) == "active"
    assert quiet.rescheduled == []  # never committed, so the scheduler was never told


@pytest.mark.parametrize("change", ["pause", "cancel", "patch resume"])
def test_a_task_that_is_no_rooms_is_changed_as_before_and_not_audited(tasks, change):
    world = tasks
    rows = seeded(world)

    answer = CHANGES[change](routes(world, "outsider"), rows.plain)

    assert answer.status_code == 200 and answer.json()["task_id"] == rows.plain
    assert _no_room_audit(world)


def test_a_resumed_rooms_task_is_checked_again_when_it_next_runs(tasks, heard, monkeypatch):
    import modules.agents.factory.agent_factory as factory_mod
    from services.scheduled_task_service import ScheduledTaskService

    world = tasks
    rows = seeded(world)
    runs = []
    monkeypatch.setattr(factory_mod, "AgentFactory", lambda db_session=None: NS(execute_with_prompt=runs.append))
    ed = routes(world, "ed")
    ed.post(f"{BASE}/{rows.rooms}/pause")
    ed.post(f"{BASE}/{rows.rooms}/resume")
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)
    settle(world.db)

    asyncio.run(ScheduledTaskService._deliver(world.db, the_row(world, rows.rooms), rows.rooms))

    after = the_row(world, rows.rooms)
    assert runs == [] and after.status == "paused"
    assert after.last_error == PAUSED_ERROR.format(reason=ASKER_LEFT)


# ── the calendar ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("who, shown", [
    ("ed", ("rooms", "personal", "plain")), ("outsider", ("others", "personal", "plain")),
    ("boss", ("personal", "plain")),
], ids=["a room owner", "a member of another room", "the workspace owner"])
def test_the_calendar_shows_a_rooms_task_to_its_members_alone(tasks, who, shown):
    world = tasks
    rows = seeded(world)

    answer = routes(world, who).get("/api/activity/schedule", params={"range": "14d"})

    assert answer.status_code == 200, answer.text
    on_it = {item["scheduled_task_id"] for item in answer.json()["scheduled"] if item.get("type") == "task"}
    assert on_it == {getattr(rows, name) for name in shown}


# ── Watches ───────────────────────────────────────────────────────────────────

def _watches(world) -> NS:
    seen = NS(rooms=a_rooms_watch(world), plain=a_watch(world, ticket(world), rooms=False),
              others=a_watch(world, ticket(world), origin=world.other_room.id, created_by=world.outsider.clerk_id))
    settle(world.db)
    return seen


def _watch_status(world, watch) -> str:
    world.db.expire_all()
    return world.db.get(Watch, watch.id).status


@pytest.mark.parametrize("who, shown", [
    ("ed", ("rooms", "plain")), ("watcher", ("rooms", "plain")), ("outsider", ("others", "plain")),
    ("boss", ("plain",)), ("stranger", ()),
], ids=["a room owner", "a room viewer", "a member of another room", "the workspace owner", "another workspace"])
def test_a_rooms_watch_is_listed_to_its_members_alone(world, heard, who, shown):
    seen = _watches(world)

    answer = routes(world, who).get("/api/v1/watches")

    assert answer.status_code == 200, answer.text
    assert {w["id"] for w in answer.json()["watches"]} == {str(getattr(seen, name).id) for name in shown}


@pytest.mark.parametrize("who, status", [("ed", 200), ("watcher", 200), ("outsider", 404), ("boss", 404),
                                         ("stranger", 404)])
def test_a_rooms_watch_is_read_by_its_members_alone(world, heard, who, status):
    seen = _watches(world)

    assert routes(world, who).get(f"/api/v1/watches/{seen.rooms.id}").status_code == status
    assert routes(world, "outsider").get(f"/api/v1/watches/{seen.plain.id}").status_code == 200


@pytest.mark.parametrize("who", NOT_THEIRS)
def test_a_rooms_watch_is_not_found_to_cancel_outside_its_room(world, heard, who):
    seen = _watches(world)

    answer = routes(world, who).post(f"/api/v1/watches/{seen.rooms.id}/cancel")

    assert (answer.status_code, answer.json()["detail"]) == (404, "Watch not found")
    assert _watch_status(world, seen.rooms) == "watching" and room_audit(world, ROOM_WATCH_CANCELLED) == []


def test_a_member_of_the_room_who_may_post_cancels_its_watch_and_it_is_audited(world, heard):
    seen = _watches(world)

    answer = routes(world, "ed").post(f"/api/v1/watches/{seen.rooms.id}/cancel")

    assert answer.status_code == 200 and _watch_status(world, seen.rooms) == "cancelled"
    (row,) = room_audit(world, ROOM_WATCH_CANCELLED)
    assert (row.user_id, row.resource_id, row.details) == (
        world.ed.pk, str(world.room.id), {"watchId": str(seen.rooms.id)})
    assert TITLE not in json.dumps(row.details)


def test_a_room_viewer_may_read_its_watch_but_not_cancel_it(world, heard):
    seen = _watches(world)
    watcher = routes(world, "watcher")

    assert watcher.get(f"/api/v1/watches/{seen.rooms.id}").status_code == 200
    answer = watcher.post(f"/api/v1/watches/{seen.rooms.id}/cancel")

    assert (answer.status_code, answer.json()["detail"]) == (404, "Watch not found")
    assert _watch_status(world, seen.rooms) == "watching" and room_audit(world, ROOM_WATCH_CANCELLED) == []


def test_a_watch_cancel_whose_audit_row_cannot_be_written_is_undone(world, heard, monkeypatch):
    import services.rooms.schedules as schedules

    seen = _watches(world)

    def _refused(*args, **kwargs):
        raise RoomNotSaved(NOT_SAVED)

    monkeypatch.setattr(schedules, "audited", _refused)
    answer = routes(world, "ed").post(f"/api/v1/watches/{seen.rooms.id}/cancel")

    assert (answer.status_code, answer.json()["detail"]) == (503, NOT_SAVED)
    assert _watch_status(world, seen.rooms) == "watching"


def test_a_watch_that_is_no_rooms_is_cancelled_as_before_and_not_audited(world, heard):
    seen = _watches(world)

    answer = routes(world, "outsider").post(f"/api/v1/watches/{seen.plain.id}/cancel")

    assert answer.status_code == 200 and _watch_status(world, seen.plain) == "cancelled"
    assert room_audit(world, ROOM_WATCH_CANCELLED) == []
