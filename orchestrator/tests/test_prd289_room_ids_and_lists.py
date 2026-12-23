"""PRD-289 §5.11: a room's later work is named by one strict id, and listed by one rule in the query.

* **Ids** (``services.rooms.ids``): a task id or ticket number is an ``int`` that is not a ``bool``, or a string
  of ASCII digits after ``strip()``, within the column's range; a Watch id is a uuid in its canonical form. The
  parsed id is the one the room's check reads and the one the change acts on, so ``"+12"``, ``"12.0"``,
  ``12.0``, ``"²"``, ``True`` or a very large number never names a room's task that the check did not see, and a
  room's Watch stores its ticket as the number it checked.
* **Lists** (``services.rooms.listed``): the room rule is in the query, so a page is full and ``total`` counts
  what the reader is shown; a room's rows are recognised whatever case their chat id is written in.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from core.models.watches import Watch
from core.security.room_turn import room_turn
from modules.tools.discovery import handlers_scheduling, handlers_watches
from services.rooms.ids import INT4_MAX, task_number, watch_id
from tests.helpers_prd289_later_work import routes, seeded, status_of, stopped  # noqa: F401
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import live, quiet, tasks  # noqa: F401
from tests.helpers_prd289_watches import CRITERIA, TITLE, a_rooms_watch, a_watch, heard, ticket  # noqa: F401

FIXTURES = (db_session, rooms_on, world, tasks, quiet, stopped, heard)
HUGE = 10 ** 30


def _not_an_id(number: int) -> list:
    """Ways of writing ``number`` that name no task, and a few that name nothing at all."""
    return [f"+{number}", f"{number}.0", float(number), "²", "٣", True, False, HUGE, str(HUGE), INT4_MAX + 1,
            -number, f"0x{number:x}", f"{number}_0", None, [number], {"id": number}]


# ── the parsers ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value, parsed", [
    (12, 12), ("12", 12), (" 12 ", 12), ("\t12\n", 12), ("+12", None), ("12.0", None), (12.0, None), ("²", None),
    ("٣", None), (True, None), (False, None), (0, None), (-12, None), (INT4_MAX, INT4_MAX), (INT4_MAX + 1, None),
    (HUGE, None), ("9" * 5000, None), ("", None), (None, None), ("1 2", None),
])
def test_a_task_id_is_read_one_strict_way(value, parsed):
    assert task_number(value) == parsed


def test_a_watch_id_is_read_one_strict_way():
    real = uuid.uuid4()
    text = str(real)

    assert watch_id(real) == text and watch_id(text) == text
    assert watch_id(f"  {text.upper()} ") == text
    for value in (f"{{{text}}}", text.replace("-", ""), f"urn:uuid:{text}", text + "0", True, 12, None, ""):
        assert watch_id(value) is None, value


# ── a task id at each entry point ─────────────────────────────────────────────

def _cancel(world, mark, task_id):
    with room_turn(mark):
        return asyncio.run(handlers_scheduling.cancel_scheduled_task(world.db, world.home, {"task_id": task_id}))


def test_no_other_spelling_of_a_rooms_task_id_cancels_it_outside_the_room(tasks, stopped):
    world = tasks
    rows = seeded(world)

    for value in [*_not_an_id(rows.rooms), f" {rows.rooms} ", rows.rooms, str(rows.rooms)]:
        answer = _cancel(world, None, value)
        assert answer["success"] is False, (value, answer)

    assert status_of(world, rows.rooms) == "active" and stopped == []


def test_no_other_spelling_of_a_rooms_task_id_is_found_in_its_room(tasks, stopped):
    world = tasks
    rows = seeded(world)

    for value in _not_an_id(rows.rooms):
        answer = _cancel(world, live(world), value)
        assert answer["success"] is False and "not found" in answer["error"], (value, answer)
    assert status_of(world, rows.rooms) == "active"

    answer = _cancel(world, live(world), f" {rows.rooms} ")

    assert answer["success"] is True and status_of(world, rows.rooms) == "cancelled"


@pytest.mark.parametrize("entry", ["this_rooms_task", "a_rooms_task", "task_change"])
def test_each_task_lookup_reads_only_a_strict_id(tasks, entry):
    from services.rooms.later_work_changes import a_rooms_task, task_change
    from services.rooms.schedules import this_rooms_task

    world = tasks
    rows = seeded(world)
    looks = {"this_rooms_task": lambda v: this_rooms_task(world.db, world.home, world.room.id, v),
             "a_rooms_task": lambda v: a_rooms_task(world.db, world.home, v),
             "task_change": lambda v: task_change(world.db, world.home, world.ed.pk, v, "cancelled")}[entry]

    assert [value for value in _not_an_id(rows.rooms) if looks(value)] == []
    assert looks(f" {rows.rooms} ")


def test_a_route_hands_the_parsed_id_on(tasks, stopped):
    world = tasks
    rows = seeded(world)

    answer = routes(world, "ed").post(f"/api/v1/scheduled-tasks/{rows.rooms}/cancel")

    assert answer.status_code == 200 and status_of(world, rows.rooms) == "cancelled"


# ── a Watch id ────────────────────────────────────────────────────────────────

def _cancel_watch(world, mark, value):
    with room_turn(mark):
        return asyncio.run(handlers_watches.cancel_watch(world.db, world.home, {"watch_id": value}))


def _status(world, watch) -> str:
    world.db.expire_all()
    return world.db.get(Watch, watch.id).status


def test_no_other_spelling_of_a_rooms_watch_id_cancels_it(world, heard):
    rooms = a_rooms_watch(world)
    settle(world.db)
    text = str(rooms.id)
    spellings = [f"{{{text}}}", text.replace("-", ""), f"urn:uuid:{text}", text.upper(), f" {text} ", True, 12]

    for value in spellings:
        assert _cancel_watch(world, None, value)["success"] is False, value
    for value in spellings[:3] + [True, 12]:
        assert _cancel_watch(world, live(world), value)["success"] is False, value

    assert _status(world, rooms) == "watching"
    assert _cancel_watch(world, live(world), text.upper())["success"] is True
    assert _status(world, rooms) == "cancelled"


def test_a_watch_that_is_no_rooms_is_cancelled_by_its_id_in_any_case(world, heard):
    plain = a_watch(world, ticket(world), rooms=False)
    settle(world.db)

    assert _cancel_watch(world, None, str(plain.id).upper())["success"] is True
    assert _status(world, plain) == "cancelled"


# ── a room's ticket ───────────────────────────────────────────────────────────

def _ask(world, target_id):
    call = {"target_type": "board_task", "target_id": target_id, "title": TITLE, "success_criteria": CRITERIA,
            "_agent_id": world.scout, "_origin_chat_id": str(world.room.id)}
    with room_turn(live(world)):
        return asyncio.run(handlers_watches.create_watch(world.db, world.home, call))


def test_a_rooms_watch_stores_its_ticket_as_the_number_it_checked(world, heard):
    from modules.tools.discovery.room_watches import ALREADY_WATCHED, NO_TICKET

    number = ticket(world)
    settle(world.db)

    for value in (f"+{number}", f"{number}.0", float(number), "²", True, HUGE):
        assert _ask(world, value)["error"] == NO_TICKET.format(target_id=str(value).strip()), value
    answer = _ask(world, f" {number} ")
    assert answer["success"] is True, answer
    world.db.expire_all()
    assert world.db.get(Watch, uuid.UUID(answer["watch"]["id"])).target_id == str(number)
    assert _ask(world, f"{number} ")["error"] == ALREADY_WATCHED
    assert _ask(world, number)["error"] == ALREADY_WATCHED


# ── the lists ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("who, total", [("ed", 3), ("watcher", 3), ("outsider", 3), ("boss", 2), ("stranger", 0)])
def test_a_page_of_tasks_is_full_and_its_total_is_what_the_reader_is_shown(tasks, who, total):
    world = tasks
    seeded(world)
    client = routes(world, who)

    pages = [client.get("/api/v1/scheduled-tasks", params={"limit": 1, "offset": n}).json() for n in range(4)]

    assert [len(page["tasks"]) for page in pages] == [1] * total + [0] * (4 - total)
    assert {page["total"] for page in pages} == {total}


@pytest.mark.parametrize("who, shown", [("ed", 2), ("boss", 1), ("outsider", 1)])
def test_a_page_of_watches_is_full_and_its_total_is_what_the_reader_is_shown(world, heard, who, shown):
    a_rooms_watch(world)
    a_watch(world, ticket(world), rooms=False)
    settle(world.db)
    client = routes(world, who)

    first = client.get("/api/v1/watches", params={"limit": 1}).json()
    every = client.get("/api/v1/watches", params={"limit": 100}).json()

    assert len(first["watches"]) == 1 and every["total"] == len(every["watches"]) == shown


def test_a_rooms_marked_watch_whose_room_is_gone_is_listed_to_no_one(world, heard):
    from core.models.core import Chat

    rooms = a_rooms_watch(world)
    settle(world.db)
    world.db.query(Chat).filter(Chat.id == world.room.id).delete(synchronize_session=False)
    settle(world.db)

    listed = routes(world, "ed").get("/api/v1/watches", params={"limit": 100}).json()

    assert str(rooms.id) not in [watch["id"] for watch in listed["watches"]]


def test_a_rooms_chat_id_is_recognised_in_any_case(world):
    from services.rooms.later_work import reach_of

    for written in (str(world.room.id).upper(), str(world.room.id), world.room.id):
        reach = reach_of(world.db, world.home, world.ed.pk, [written])
        assert reach.holds_room(written) and reach.reads(written) and reach.runs(written), written
