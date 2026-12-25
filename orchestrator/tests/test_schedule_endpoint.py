"""PRD-162 S1 — DB-first, stateless `get_schedule` + the shared schedule util.

Two layers:

  * Pure recurrence math (`schedule_util`) — no DB, no croniter needed for
    `interval_to_cron` (the legacy oracle); croniter-backed bits skip cleanly
    when the optional dep is absent (CI has it).
  * `ActivityService.get_schedule` over a tiny FAKE session (the repo's
    mock-db idiom) — proves the calendar is a STATELESS read: identical across
    instances/workers, one round-trip per source (no N+1), structured
    recurrence fields, and resilient (one bad source never blanks the rest).

No in-process APScheduler state is consulted, which is the whole point of the
PRD — so there is nothing per-worker to mock.
"""
from __future__ import annotations

import importlib.util as _ilu  # noqa: F401  (kept parallel to sibling test headers)
import os
from uuid import uuid4

import pytest

# Dummy POSTGRES_* satisfies the config import chain (blessed pattern — see
# tests/test_prd143_selection_at_scale.py). Nothing here touches a real DB.
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from services import schedule_util  # noqa: E402
from services.activity_service import ActivityService  # noqa: E402

_HAS_CRONITER = _ilu.find_spec("croniter") is not None
_needs_croniter = pytest.mark.skipif(not _HAS_CRONITER, reason="croniter not installed (CI has it)")


# ── Pure recurrence math (no DB, no croniter) ──────────────────────────────

def test_interval_to_cron_matches_legacy_oracle():
    """interval_to_cron must reproduce the legacy heartbeat trigger exactly."""
    assert schedule_util.interval_to_cron(15) == "0,15,30,45 * * * *"
    assert schedule_util.interval_to_cron(30) == "0,30 * * * *"
    assert schedule_util.interval_to_cron(60) == "0 * * * *"
    assert schedule_util.interval_to_cron(120) == "0 */2 * * *"
    assert schedule_util.interval_to_cron(480) == "0 */8 * * *"
    assert schedule_util.interval_to_cron(1440) == "0 9 * * *"
    assert schedule_util.interval_to_cron(10080) == "0 9 * * 1"


def test_interval_to_cron_guards_nonsense():
    assert schedule_util.interval_to_cron(0) == "0 * * * *"
    assert schedule_util.interval_to_cron(-5) == "0 * * * *"


def test_parse_hhmm():
    assert schedule_util._parse_hhmm("09:30") == 570
    assert schedule_util._parse_hhmm("00:00") == 0
    assert schedule_util._parse_hhmm("nonsense") is None
    assert schedule_util._parse_hhmm(None) is None


# ── croniter-backed math ───────────────────────────────────────────────────

@_needs_croniter
def test_is_valid_cron():
    assert schedule_util.is_valid_cron("0 9 * * 1") is True
    assert schedule_util.is_valid_cron("*/15 * * * *") is True
    assert schedule_util.is_valid_cron("not a cron") is False
    assert schedule_util.is_valid_cron("") is False
    assert schedule_util.is_valid_cron(None) is False


@_needs_croniter
def test_next_run_is_future_and_utc():
    from datetime import datetime, timezone
    now = datetime(2026, 6, 12, 10, 0, tzinfo=timezone.utc)
    nxt = schedule_util.next_run("0 * * * *", now=now)
    assert nxt is not None
    assert nxt.tzinfo is not None
    assert nxt > now
    assert nxt.hour == 11 and nxt.minute == 0


@_needs_croniter
def test_next_run_active_hours_mask():
    """An occurrence outside the active window is skipped to the next inside it."""
    from datetime import datetime, timezone
    now = datetime(2026, 6, 12, 2, 0, tzinfo=timezone.utc)  # 02:00
    # hourly cron, but only 09:00–17:00 is active → next must land at 09:00
    nxt = schedule_util.next_run(
        "0 * * * *", now=now, tz="UTC", active_hours={"start": "09:00", "end": "17:00"}
    )
    assert nxt is not None and nxt.hour == 9


def _utc(*parts):
    from datetime import datetime, timezone
    return datetime(*parts, tzinfo=timezone.utc)


@_needs_croniter
@pytest.mark.parametrize("zone, now, runs_at", [
    ("Asia/Tokyo", _utc(2026, 12, 14, 12), _utc(2026, 12, 15, 0)),
    # Clocks in Lisbon go back an hour on 25 October 2026.
    ("Europe/Lisbon", _utc(2026, 10, 23, 12), _utc(2026, 10, 24, 8)),
    ("Europe/Lisbon", _utc(2026, 10, 24, 12), _utc(2026, 10, 25, 9)),
    ("Europe/Lisbon", _utc(2026, 10, 25, 12), _utc(2026, 10, 26, 9)),
])
def test_next_run_reads_the_cron_in_its_own_zone(zone, now, runs_at):
    assert schedule_util.next_run("0 9 * * *", now=now, cron_tz=zone) == runs_at


@_needs_croniter
def test_the_active_hours_zone_does_not_move_the_cron():
    """A heartbeat's cron fires in server time, whatever zone its active hours are in."""
    assert schedule_util.next_run("0 9 * * *", now=_utc(2026, 12, 14, 2), tz="Asia/Tokyo") == _utc(2026, 12, 14, 9)


@_needs_croniter
def test_a_cron_with_a_day_and_a_weekday_needs_both():
    """1 February 2027 is the next 1st that is a Monday, and when the scheduler fires it."""
    assert schedule_util.next_run("0 9 1 * 1", now=_utc(2026, 12, 2)) == _utc(2027, 2, 1, 9)
    fires = schedule_util.scheduler_cron_trigger("0 9 1 * 1", timezone="UTC")
    assert fires.get_next_fire_time(None, _utc(2026, 12, 2)) == _utc(2027, 2, 1, 9)


@_needs_croniter
def test_next_run_looks_no_further_than_until():
    now = _utc(2026, 12, 14, 12)  # a Monday
    thursdays = {"days": [3]}
    assert schedule_util.next_run("0 9 * * *", now=now, active_hours=thursdays) == _utc(2026, 12, 17, 9)
    assert schedule_util.next_run("0 9 * * *", now=now, active_hours=thursdays, until=_utc(2026, 12, 16)) is None
    assert schedule_util.next_run("0 9 * * *", now=now, until=_utc(2026, 12, 15)) is None
    assert schedule_util.next_run("0 9 * * *", now=now, until=_utc(2026, 12, 15, 9)) == _utc(2026, 12, 15, 9)


@_needs_croniter
def test_next_run_bad_expression_returns_none():
    assert schedule_util.next_run("totally invalid") is None


# ── get_schedule over a fake session — stateless DB read ───────────────────

class _Row:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _FakeQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *a, **k):
        return self

    def all(self):
        return self._rows


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _FakeScheduleDB:
    """Minimal session: 1st query()→agents, 2nd→templates, execute()→tasks.

    Order is fixed because get_schedule calls heartbeat→playbook→task. Counts
    calls so a test can prove there is no per-row N+1.
    """

    def __init__(self, agents=None, templates=None, tasks=None, missions=None, board_tasks=None,
                 raise_on_query=None):
        self._agents = agents or []
        self._templates = templates or []
        self._tasks = tasks or []
        self._missions = missions or []
        self._board_tasks = board_tasks or []
        self._raise_on_query = raise_on_query
        self.query_calls = 0
        self.execute_calls = 0
        self.rollbacks = 0

    def query(self, *cols):
        self.query_calls += 1
        if self._raise_on_query == self.query_calls:
            raise RuntimeError("simulated source failure")
        return _FakeQuery(self._agents if self.query_calls == 1 else self._templates)

    def execute(self, stmt, params=None):
        self.execute_calls += 1
        # get_schedule calls execute() in a fixed order: scheduled_tasks, then
        # mission SLAs, then board-task SLAs.
        by_call = {1: self._tasks, 2: self._missions, 3: self._board_tasks}
        rows = by_call.get(self.execute_calls, [])
        return _FakeResult(rows)

    def rollback(self):
        self.rollbacks += 1


def _svc(db):
    return ActivityService(db, uuid4())


def _heartbeat_agent(agent_id, minutes=30, **hb):
    # Enabled unless the test says otherwise — the feed lists a heartbeat only
    # when the scheduler would fire it (`enabled` truthy).
    cfg = {"heartbeat": {"interval_minutes": minutes, "enabled": True, **hb}}
    return _Row(id=agent_id, name=f"Agent {agent_id}", configuration=cfg)


@_needs_croniter
def test_get_schedule_structured_recurrence_fields():
    db = _FakeScheduleDB(
        agents=[_heartbeat_agent(1, 30, timezone="UTC")],
        templates=[_Row(id=10, name="Weekly Report",
                        schedule_config={"type": "cron", "cron_expression": "0 9 * * 1"})],
        tasks=[],
    )
    out = _svc(db).get_schedule(range_days=30)
    assert out["scheduler_active"] is True
    assert len(out["scheduled"]) == 2
    for item in out["scheduled"]:
        rec = item["recurrence"]
        assert set(rec) == {"cron_expression", "interval_minutes", "timezone", "active_hours"}
        assert item["next_run_at"] is not None
    routine = next(i for i in out["scheduled"] if i["type"] == "routine")
    assert routine["recurrence"]["interval_minutes"] == 30
    assert routine["recurrence"]["cron_expression"] == "0,30 * * * *"


@_needs_croniter
def test_get_schedule_gives_a_playbook_the_time_it_runs_in_its_own_zone():
    from datetime import datetime, timezone
    db = _FakeScheduleDB(templates=[_Row(id=10, name="Morning digest", schedule_config={
        "type": "cron", "cron_expression": "0 9 * * *", "timezone": "Asia/Tokyo"})])
    playbook = next(i for i in _svc(db).get_schedule(range_days=7)["scheduled"] if i["type"] == "recipe")
    runs_at = datetime.fromisoformat(playbook["next_run_at"]).astimezone(timezone.utc)
    assert (runs_at.hour, runs_at.minute) == (0, 0)


@_needs_croniter
def test_get_schedule_no_n_plus_one_at_scale():
    """200 heartbeat agents → still exactly 2 queries + 1 execute (no N+1)."""
    db = _FakeScheduleDB(
        agents=[_heartbeat_agent(i, 60) for i in range(200)],
        templates=[],
        tasks=[],
    )
    out = _svc(db).get_schedule(range_days=7)
    assert len(out["scheduled"]) == 200
    assert db.query_calls == 2      # agents + templates, regardless of row count
    assert db.execute_calls == 3    # scheduled tasks + mission SLAs + board SLAs (one each)


@_needs_croniter
def test_get_schedule_identical_across_instances():
    """Two independent services over identical data → identical listing.

    This is the worker-invariance guarantee: no in-process scheduler state, so
    every worker computes the same answer from the same DB rows.
    """
    def fresh_db():
        return _FakeScheduleDB(
            agents=[_heartbeat_agent(1, 30), _heartbeat_agent(2, 1440)],
            templates=[_Row(id=10, name="P", schedule_config={"type": "cron", "cron_expression": "0 9 * * 1"})],
            tasks=[],
        )
    a = _svc(fresh_db()).get_schedule(range_days=30)
    b = _svc(fresh_db()).get_schedule(range_days=30)
    assert [i["id"] for i in a["scheduled"]] == [i["id"] for i in b["scheduled"]]
    assert [i["recurrence"]["cron_expression"] for i in a["scheduled"]] == \
           [i["recurrence"]["cron_expression"] for i in b["scheduled"]]


@_needs_croniter
def test_get_schedule_resilient_to_one_failing_source():
    """A failing source (Q49) must not blank the others; session is rolled back."""
    db = _FakeScheduleDB(
        agents=[_heartbeat_agent(1, 30)],
        templates=[],
        tasks=[],
        raise_on_query=2,  # the playbook/template query blows up
    )
    out = _svc(db).get_schedule(range_days=7)
    assert any(i["type"] == "routine" for i in out["scheduled"])  # heartbeat survived
    assert db.rollbacks >= 1


@_needs_croniter
def test_get_schedule_disabled_heartbeat_excluded():
    db = _FakeScheduleDB(
        agents=[_heartbeat_agent(1, 30, enabled=False), _heartbeat_agent(2, 30)],
        templates=[],
        tasks=[],
    )
    out = _svc(db).get_schedule(range_days=7)
    ids = {i["id"] for i in out["scheduled"]}
    assert "routine-2" in ids and "routine-1" not in ids


@_needs_croniter
def test_get_schedule_heartbeat_without_enabled_flag_excluded():
    """A block with no `enabled` key never fires (heartbeat_service loads only
    truthy `enabled`), so it is not a routine. The old `is False` test showed
    every such agent hourly on the calendar."""
    unset = _Row(id=3, name="Agent 3", configuration={"heartbeat": {"interval_minutes": 60}})
    null = _Row(id=4, name="Agent 4", configuration={"heartbeat": {"interval_minutes": 60, "enabled": None}})
    db = _FakeScheduleDB(agents=[unset, null, _heartbeat_agent(5, 60)], templates=[], tasks=[])
    out = _svc(db).get_schedule(range_days=7)
    ids = {i["id"] for i in out["scheduled"]}
    assert ids == {"routine-5"}


# ── S2: mission SLA deadlines (the 5th feed source) ────────────────────────

@_needs_croniter
def test_get_schedule_includes_mission_sla_deadlines():
    """Uncompleted missions with an SLA deadline appear as a 'mission' feed item."""
    from datetime import datetime, timezone, timedelta
    soon = (datetime.now(timezone.utc) + timedelta(days=1)).replace(microsecond=0)
    db = _FakeScheduleDB(
        agents=[],
        templates=[],
        tasks=[],
        missions=[_Row(id=7, goal="Ship PRD-162\nwith calendar truth", state="running", deadline=soon)],
    )
    out = _svc(db).get_schedule(range_days=30)
    mission = next(i for i in out["scheduled"] if i["type"] == "mission")
    assert mission["id"] == "mission-7"
    assert mission["mission_id"] == 7  # explicit id: the calendar's 'Open mission' action
    assert mission["name"] == "Ship PRD-162"  # first line of the goal only
    assert mission["frequency"] == "SLA deadline"
    assert mission["next_run_at"] == soon.isoformat()


# ── Board-task SLA deadlines (the 6th feed source) ─────────────────────────

@_needs_croniter
def test_get_schedule_includes_board_task_sla_deadlines():
    """Open board tasks with an SLA deadline appear as 'task_due' items — the
    same rule as missions: within the horizon, overdue included, closed never."""
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc).replace(microsecond=0)
    soon = now + timedelta(hours=6)
    overdue = now - timedelta(hours=3)
    far = now + timedelta(days=90)
    db = _FakeScheduleDB(
        board_tasks=[
            _Row(id=42, title="  Fix the calendar  ", status="assigned", priority="high",
                 sla_deadline=soon, assigned_agent_id=3, agent_name="Ops"),
            _Row(id=43, title="Stale inbox item", status="inbox", priority="medium",
                 sla_deadline=overdue, assigned_agent_id=None, agent_name=None),
            _Row(id=44, title="Next quarter", status="assigned", priority="low",
                 sla_deadline=far, assigned_agent_id=None, agent_name=None),
        ],
    )
    out = _svc(db).get_schedule(range_days=30)
    due = {i["board_task_id"]: i for i in out["scheduled"] if i["type"] == "task_due"}
    assert set(due) == {42, 43}  # 44 is past the horizon
    assert due[42]["id"] == "board-42"
    assert due[42]["name"] == "Fix the calendar"
    assert due[42]["frequency"] == "SLA deadline"
    assert due[42]["next_run_at"] == soon.isoformat()
    assert due[42]["agent_name"] == "Ops" and due[42]["agent_id"] == 3
    assert due[42]["status"] == "assigned" and due[42]["priority"] == "high"
    assert due[43]["next_run_at"] == overdue.isoformat()  # overdue stays visible
    assert db.execute_calls == 3


def test_board_task_sla_source_only_reads_open_tasks():
    """Closed tasks are excluded in SQL, not in Python — the query carries the
    closed-status list, so a done task's deadline never reaches the calendar."""
    from datetime import datetime, timezone

    class _CaptureDB(_FakeScheduleDB):
        def execute(self, stmt, params=None):
            self.last_sql = str(stmt)
            return super().execute(stmt, params)

    db = _CaptureDB()
    now = datetime.now(timezone.utc)
    _svc(db)._board_task_sla_items(now, now)
    for status in ("done", "failed", "cancelled", "closed"):
        assert f"'{status}'" in db.last_sql
    assert "sla_deadline IS NOT NULL" in db.last_sql


def test_scheduler_health_returns_none_when_unknown():
    """The advisory health probe never raises: a failing query → healthy=None."""

    class _BoomExec(_FakeScheduleDB):
        def execute(self, stmt, params=None):
            raise RuntimeError("no heartbeat_results table here")

    out = _svc(_BoomExec()).get_scheduler_health()
    assert out == {"healthy": None, "last_fired_at": None}


# ── S3: platform_get_schedule tool ─────────────────────────────────────────

@_needs_croniter
def test_platform_get_schedule_tool_returns_workspace_unified_feed():
    """The tool returns the SAME DB-first feed the calendar shows, scoped to ws."""
    import asyncio
    from modules.tools.discovery.handlers_scheduling import get_schedule as schedule_tool

    db = _FakeScheduleDB(
        agents=[_heartbeat_agent(1, 60)],
        templates=[_Row(id=10, name="Weekly", schedule_config={"type": "cron", "cron_expression": "0 9 * * 1"})],
        tasks=[],
    )
    out = asyncio.run(schedule_tool(db, uuid4(), {}))
    assert out["success"] is True
    assert out["count"] == 2
    assert {i["type"] for i in out["scheduled"]} == {"routine", "recipe"}
    assert all("recurrence" in i for i in out["scheduled"])
