"""PRD-289 §5.11: a room's later work is held to its limits, and its state stays true.

* **The cap** counts a room's scheduled tasks active or paused, and is read again when one is resumed (409 at
  the cap). A schedule or Watch set in a room is counted and added while the room's ``chats`` row is locked
  (``SELECT … FOR UPDATE``), so two turns cannot both find room for one more; a resume takes the same lock.
* **The shortest gap**: a recurring schedule set in a room never fires twice within
  ``config.ROOM_SCHEDULE_MIN_INTERVAL_MINUTES``.
* **A one-shot** whose re-check fails is paused, not counted (so not completed); resumed, it is due now and runs
  once, through the re-check.
* **A room's new schedule** is said in the room alone: the owner's announcement is not rung for it.
* **A room's Watch** closed on a failed re-check leaves one note in the room. A Watch the server marked as a
  room's is a room's even with no origin chat: its re-check finds no room, it is closed, and nothing is posted.
  Whether a Watch is a room's is read once per seam; a read that fails is raised, never taken as "not a room's",
  and a Watch with no mark and no origin is decided with no read.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``), except where a test says no database.
Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import event, text

from config import config
from core.models.watches import Watch
from core.security.room_turn import room_turn
from modules.tools.discovery import handlers_scheduling, handlers_watches
from modules.tools.discovery.room_schedules import ROOM_FULL, TOO_OFTEN
from services.rooms import members
from services.rooms.audit import ROOM_SCHEDULE_RESUMED
from services.rooms.later_runs import AGENT_GONE, ASKER_LEFT, ROOM_GONE
from services.rooms.schedules import fires_too_often, room_payload
from services.rooms.watch_runs import CLOSED_NOTE, CLOSED_VERDICT, said_in_its_room, told_in_its_room_only
from services.rooms.watches import is_a_rooms_watch
from services.scheduled_task_service import ScheduledTaskService
from services.watch_ticker import WatchTicker
from tests.helpers_prd289_later_work import routes, status_of, stopped  # noqa: F401
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import TOMORROW, WORDS, a_row, live, quiet, room_audit, tasks, the_row  # noqa: F401
from tests.helpers_prd289_watches import CRITERIA, TITLE, a_rooms_watch, a_watch, heard, room_lines, ticket  # noqa: F401

FIXTURES = (db_session, rooms_on, world, tasks, quiet, stopped, heard)
BASE = "/api/v1/scheduled-tasks"
PAST = "2020-01-01T09:00:00Z"
SAID = "Checklist: 3 of 5 done."
NOW = datetime(2030, 1, 1, 10, 59, 30, tzinfo=timezone.utc)


def _set(world, mark=None, **params):
    """``platform_schedule_task`` in the room's live turn ``mark`` (Ed's mention), as the executor hands it on."""
    call = {"task_type": "one_shot", "description": WORDS, "schedule": TOMORROW, "_agent_id": world.scout,
            "_origin_chat_id": str(world.room.id), "_user_id": str(world.ed.pk), **params}
    with room_turn(mark if mark is not None else live(world)):
        return asyncio.run(handlers_scheduling.schedule_task(world.db, world.home, call))


def _watch_set(world):
    call = {"target_type": "board_task", "target_id": ticket(world), "title": TITLE, "success_criteria": CRITERIA,
            "_agent_id": world.scout, "_origin_chat_id": str(world.room.id)}
    with room_turn(live(world)):
        return asyncio.run(handlers_watches.create_watch(world.db, world.home, call))


def _rooms_task(world, status: str = "active") -> int:
    return a_row(world, origin=world.room.id, payload=room_payload(world.ed.pk), status=status)


def _rows(world) -> int:
    return world.db.execute(text("SELECT count(*) FROM agent_scheduled_tasks")).scalar_one()


class _Statements:
    """The SQL the world's connection runs while recording, in order."""

    def __init__(self, world):
        self.connection, self.seen = world.db.get_bind(), []

    def _record(self, conn, cursor, statement, parameters, context, executemany):
        self.seen.append(" ".join(statement.split()))

    def __enter__(self):
        event.listen(self.connection, "before_cursor_execute", self._record)
        return self

    def __exit__(self, *exc):
        event.remove(self.connection, "before_cursor_execute", self._record)

    def first(self, *words: str) -> int:
        return next(i for i, said in enumerate(self.seen) if all(word in said for word in words))


# ── the cap, under the room's lock ────────────────────────────────────────────

def test_a_schedule_is_counted_and_added_while_the_room_is_locked(tasks, quiet):
    world = tasks
    with _Statements(world) as sql:
        assert _set(world)["success"] is True

    lock = sql.first("FROM chats", "FOR UPDATE")
    counted = sql.first("COUNT(*)", "agent_scheduled_tasks", "status IN ('active', 'paused')")
    assert lock < counted < sql.first("INSERT INTO agent_scheduled_tasks")


def test_a_watch_is_counted_and_added_while_the_room_is_locked(world, heard):
    settle(world.db)
    with _Statements(world) as sql:
        assert _watch_set(world)["success"] is True

    lock = sql.first("FROM chats", "FOR UPDATE")
    assert lock < sql.first("count(watches.id)") < sql.first("INSERT INTO watches")


def test_a_resume_at_the_rooms_cap_is_refused_and_changes_nothing(tasks, quiet, stopped, monkeypatch):
    world = tasks
    monkeypatch.setattr(config, "ROOM_MAX_SCHEDULED_TASKS", 2)
    _rooms_task(world)
    _rooms_task(world)
    paused = _rooms_task(world, status="paused")  # three: written past the cap, as rows from before it
    settle(world.db)

    answer = routes(world, "ed").post(f"{BASE}/{paused}/resume")

    assert (answer.status_code, answer.json()["detail"]) == (409, ROOM_FULL.format(cap=2))
    assert status_of(world, paused) == "paused"
    assert room_audit(world, ROOM_SCHEDULE_RESUMED) == [] and quiet.rescheduled == [] and stopped == []


def test_a_resume_takes_the_rooms_lock_before_it_changes_the_task(tasks, quiet, stopped):
    world = tasks
    paused = _rooms_task(world, status="paused")
    settle(world.db)

    with _Statements(world) as sql:
        assert routes(world, "ed").post(f"{BASE}/{paused}/resume").status_code == 200

    assert sql.first("FROM chats", "FOR UPDATE") < sql.first("UPDATE agent_scheduled_tasks", "SET status")
    assert status_of(world, paused) == "active"


# ── the shortest gap ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("task_type, schedule, too_often", [
    ("recurring", "*/5 * * * *", True), ("recurring", "*/14 * * * *", True), ("recurring", "*/15 * * * *", False),
    ("recurring", "0 * * * *", False), ("recurring", "0,10 9 * * *", True), ("recurring", "59 23 * * *", False),
    ("recurring", "0,59 0,23 * * *", True), ("recurring", "0 9 * * 1", False), ("one_shot", PAST, False),
    ("recurring", "not a cron", False),
])
def test_a_recurring_schedules_gaps_are_read_between_its_fires(monkeypatch, task_type, schedule, too_often):
    monkeypatch.setattr(config, "ROOM_SCHEDULE_MIN_INTERVAL_MINUTES", 15)

    assert fires_too_often(task_type, schedule, now=NOW) is too_often


def test_a_schedule_set_in_a_room_runs_at_most_once_every_few_minutes(tasks, quiet, monkeypatch):
    world = tasks
    monkeypatch.setattr(config, "ROOM_SCHEDULE_MIN_INTERVAL_MINUTES", 15)

    refused = _set(world, task_type="recurring", schedule="*/5 * * * *")

    assert refused == {"success": False, "error": TOO_OFTEN.format(minutes=15)}
    assert _rows(world) == 0
    assert _set(world, task_type="recurring", schedule="0 * * * *")["success"] is True


def test_outside_a_room_a_frequent_schedule_is_set_as_before(tasks, quiet, monkeypatch):
    world = tasks
    monkeypatch.setattr(config, "ROOM_SCHEDULE_MIN_INTERVAL_MINUTES", 15)
    with room_turn(None):
        answer = asyncio.run(handlers_scheduling.schedule_task(world.db, world.home, {
            "task_type": "recurring", "description": WORDS, "schedule": "*/5 * * * *", "_agent_id": world.scout,
            "deliver_as": "chat", "_origin_chat_id": None}))

    assert answer["success"] is True


# ── a one-shot re-checked before it is counted ────────────────────────────────

@pytest.fixture
def agent_runs(monkeypatch):
    """The agent's runs, recorded; its answer is ``SAID``."""
    import modules.agents.factory.agent_factory as factory_mod

    runs = []

    class _Factory:
        def __init__(self, db_session=None):
            pass

        async def execute_with_prompt(self, **kwargs):
            runs.append(kwargs)
            return {"response": SAID}

    monkeypatch.setattr(factory_mod, "AgentFactory", _Factory)
    return runs


def _fire(world, task_id):
    asyncio.run(ScheduledTaskService._deliver(world.db, the_row(world, task_id), task_id))


def _a_missed_one_shot(world) -> int:
    task_id = _rooms_task(world)
    world.db.execute(text("UPDATE agent_scheduled_tasks SET task_type = 'one_shot', schedule = :s, "
                          "next_run_at = CAST(:s AS timestamptz) WHERE id = :id"), {"s": PAST, "id": task_id})
    settle(world.db)
    return task_id


def test_a_one_shot_whose_check_fails_is_paused_and_not_counted(tasks, quiet, stopped, heard, agent_runs,
                                                                  monkeypatch):
    import services.rooms.schedules as schedules

    world = tasks
    task_id = _a_missed_one_shot(world)
    monkeypatch.setattr(schedules, "why_it_does_not_run", lambda db, run: AGENT_GONE)

    _fire(world, task_id)

    row = the_row(world, task_id)
    assert agent_runs == [] and (row.status, row.run_count, row.last_run_at) == ("paused", 0, None)


def test_a_one_shot_resumed_after_its_time_is_due_now_and_runs_once(tasks, quiet, stopped, heard, agent_runs,
                                                                     monkeypatch):
    import services.rooms.schedules as schedules

    world = tasks
    task_id = _a_missed_one_shot(world)
    real, reasons = schedules.why_it_does_not_run, [AGENT_GONE]
    monkeypatch.setattr(schedules, "why_it_does_not_run",
                        lambda db, run: reasons.pop() if reasons else real(db, run))
    _fire(world, task_id)
    before = datetime.now(timezone.utc).replace(microsecond=0)

    assert routes(world, "ed").post(f"{BASE}/{task_id}/resume").status_code == 200
    resumed = the_row(world, task_id)
    assert resumed.status == "active" and resumed.next_run_at >= before and resumed.schedule != PAST
    assert quiet.rescheduled[-1] == (task_id, "active")

    _fire(world, task_id)

    done = the_row(world, task_id)
    assert len(agent_runs) == 1 and (done.status, done.run_count) == ("completed", 1)


# ── a room's new schedule is said in the room alone ───────────────────────────

def test_a_rooms_new_schedule_rings_no_announcement(tasks, quiet):
    world = tasks

    assert _set(world)["success"] is True
    assert quiet.announced == []


def test_a_new_schedule_outside_a_room_is_announced_as_before(tasks, quiet):
    world = tasks
    with room_turn(None):
        answer = asyncio.run(handlers_scheduling.schedule_task(world.db, world.home, {
            "task_type": "one_shot", "description": WORDS, "schedule": TOMORROW, "_agent_id": world.scout,
            "deliver_as": "chat", "_origin_chat_id": None}))

    assert answer["success"] is True and len(quiet.announced) == 1


# ── a room's Watch ────────────────────────────────────────────────────────────

def _check(world, watch):
    world.db.expire_all()
    asyncio.run(WatchTicker()._check_watch(world.db, world.db.get(Watch, watch.id), NOW))
    world.db.expire_all()
    return world.db.get(Watch, watch.id)


def test_a_rooms_watch_closed_on_its_check_leaves_one_note(world, heard):
    watch = a_rooms_watch(world)
    settle(world.db)
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)
    settle(world.db)

    after = _check(world, watch)

    assert after.final_verdict == CLOSED_VERDICT.format(reason=ASKER_LEFT)
    assert room_lines(world) == [(world.scout, CLOSED_NOTE.format(watch_id=watch.id, reason=ASKER_LEFT))]
    assert len(heard.posts) == 1 and heard.bells == []


def test_a_watch_marked_as_a_rooms_with_no_origin_is_a_rooms_and_is_closed(world, heard):
    from services.watch_notifications import dispatch_watch_notification

    watch = a_watch(world, ticket(world), origin=None, rooms=True)
    settle(world.db)

    assert is_a_rooms_watch(world.db, watch) is True
    after = _check(world, watch)

    assert (after.status, after.final_verdict) == ("cancelled", CLOSED_VERDICT.format(reason=ROOM_GONE))
    told = asyncio.run(dispatch_watch_notification(world.db, after, event_type="watch_verdict", title="Verdict",
                                                   message=None))
    assert told is True and heard.posts == [] and heard.bells == []


# ── whether a Watch is a room's: no read, or a read that is raised (no database) ──

def _a_watch_like(origin=None) -> NS:
    return NS(id=uuid.uuid4(), workspace_id=uuid.uuid4(), origin_chat_id=origin, lineage=None,
              created_by="user_x", owner_agent_id=7)


@pytest.fixture
def reads(monkeypatch):
    """Every read of whether a chat is a room, recorded; each one fails."""
    import services.rooms.watches as watches

    seen = []

    def _fails(db, workspace_id, chat_id):
        seen.append(chat_id)
        raise RuntimeError("the database is gone")

    monkeypatch.setattr(watches, "is_a_room", _fails)
    return seen


def _seams():
    said, rung = [], []

    def say(db, watch, target_type, target_id, summary):
        said.append(watch.id)

    async def dispatch(db, watch, *, event_type, title, message, status="ok"):
        rung.append(watch.id)
        return True

    return said_in_its_room(say), told_in_its_room_only(dispatch), said, rung


def test_a_watch_with_no_mark_and_no_origin_is_decided_with_no_read(reads):
    say, dispatch, said, rung = _seams()
    watch = _a_watch_like()

    say(None, watch, "board_task", "1", None)
    asyncio.run(dispatch(None, watch, event_type="watch_verdict", title="Verdict", message=None))

    assert reads == [] and said == [watch.id] and rung == [watch.id]


def test_a_read_that_fails_is_raised_not_taken_as_no_room(reads):
    say, dispatch, said, rung = _seams()
    watch = _a_watch_like(origin=uuid.uuid4())

    with pytest.raises(RuntimeError):
        say(None, watch, "board_task", "1", None)
    with pytest.raises(RuntimeError):
        asyncio.run(dispatch(None, watch, event_type="watch_verdict", title="Verdict", message=None))

    assert said == [] and rung == [] and len(reads) == 2
