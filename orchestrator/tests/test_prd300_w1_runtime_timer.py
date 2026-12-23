"""PRD-300 Wave 1 (US-111): the timer that runs dashboards' tool feeds.

* A tick runs only the feeds that are due, of shown versions: a feed due later is not run, and a row whose
  definition is not the shown version's is brought in line (pending, due at once) and not run.
* A tick claims at most ``feeds_per_tick()`` feeds, the oldest first, and at most ``FEEDS_PER_WORKSPACE_PER_TICK`` of
  one workspace (its oldest), so another workspace's due feed is claimed in the same tick; it gives each one a short
  lease before any runs: claiming twice at the same moment claims nothing the second time.
* A workspace where background work is paused is not run: its feeds say so, and keep their data.
* With ``DASHBOARDS_ENABLED`` off a tick, and the job's handler, do nothing.
* The kind ``dashboards.feeds`` is registered (one at a time, a backlog run once), every worker loads it, its
  service is in the boot list behind the switch, and it is declared as an anchored interval on the platform
  schedule.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the executor is a fake.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from core.models.workspaces import Workspace
from services.dashboards import feed_claims
from services.dashboards import feed_scheduler as timer
from services.dashboards.feeds.definition import EVERY_DEFAULT_SECONDS
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

MOMENT = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)
ELEVEN = 11


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(feed_claims, "background_allowed", lambda _db, _ws: True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return r.caller_of(ws, h.member(db, ws, "owner")[1])


@pytest.fixture
def shop(db, ws):
    return r.shop(db, ws)


def _tick(db, executor):
    return asyncio.run(timer.run_tick(MOMENT, executor=executor, db_work=r.inline_work(db)))


def _due(db, owner, shop, every=None):
    dashboard_id = r.dashboard_id_of(r.make(db, owner, {"orders": r.orders_feed(*shop, every=every)}))
    r.due_now(db, dashboard_id, MOMENT)
    return dashboard_id


def test_only_feeds_that_are_due_run(db, owner, shop):
    due = _due(db, owner, shop)
    later = r.dashboard_id_of(r.make(db, owner, {"orders": r.orders_feed(*shop)}))
    for row in r.rows(db, later).values():
        row.next_run_at = MOMENT + timedelta(minutes=5)
    db.commit()
    executor = r.FakeExecutor(answer=r.result_of(r.ORDERS))

    _tick(db, executor)

    assert len(executor.calls) == 1
    assert r.rows(db, due)["orders"].status == "ok"
    assert r.rows(db, later)["orders"].status == "pending"


def test_a_row_whose_definition_is_not_the_shown_versions_is_brought_in_line_and_not_run(db, owner, shop):
    dashboard_id = _due(db, owner, shop)
    row = r.rows(db, dashboard_id)["orders"]
    right = row.definition_digest
    row.definition_digest, row.status, row.data = "0" * 64, "ok", {"value": 5}
    db.commit()
    executor = r.FakeExecutor(answer=r.result_of(r.ORDERS))

    _tick(db, executor)

    assert executor.calls == []
    row = r.rows(db, dashboard_id)["orders"]
    assert (row.definition_digest, row.status, row.data) == (right, "pending", None)
    assert row.next_run_at == MOMENT


def test_a_row_whose_stored_definition_no_longer_passes_its_check_is_kept_and_runs_once_it_passes(db, owner, shop,
                                                                                                   monkeypatch):
    dashboard_id = _due(db, owner, shop, every=300)
    row = r.rows(db, dashboard_id)["orders"]
    row.status, row.data = "ok", {"value": 5}
    db.commit()
    monkeypatch.setattr(config, "DASHBOARD_FEED_MIN_SECONDS", 600)  # the stored every of 300 no longer passes
    executor = r.FakeExecutor(answer=r.result_of(r.ORDERS))

    _tick(db, executor)

    assert executor.calls == []
    row = r.rows(db, dashboard_id)["orders"]
    assert (row.status, row.data) == ("ok", {"value": 5})
    assert row.next_run_at == MOMENT + timedelta(seconds=EVERY_DEFAULT_SECONDS)

    monkeypatch.setattr(config, "DASHBOARD_FEED_MIN_SECONDS", 300)
    r.due_now(db, dashboard_id, MOMENT)
    _tick(db, executor)

    assert len(executor.calls) == 1 and r.rows(db, dashboard_id)["orders"].data == {"value": 3}

def test_a_tick_claims_at_most_its_cap_oldest_first(db, owner, shop, monkeypatch):
    monkeypatch.setattr(feed_claims, "FEEDS_PER_WORKSPACE_PER_TICK", 2 * ELEVEN)  # one workspace's cap out of the way
    feeds = {f"orders_{n}": r.orders_feed(*shop) for n in range(ELEVEN)}
    first = r.dashboard_id_of(r.make(db, owner, feeds))
    second = r.dashboard_id_of(r.make(db, owner, feeds))
    for offset, dashboard_id in enumerate((first, second)):
        for row in r.rows(db, dashboard_id).values():
            row.next_run_at = MOMENT - timedelta(minutes=10 - offset)
        db.commit()  # before rows() is asked again: it reads afresh and would drop these edits

    claimed = feed_claims.claim_due(db, MOMENT)

    assert len(claimed) == feed_claims.feeds_per_tick() == 20
    assert sum(1 for item in claimed if str(item.dashboard_id) == first) == ELEVEN
    left = [row for row in r.rows(db, second).values() if row.next_run_at <= MOMENT]
    assert len(left) == 2 * ELEVEN - feed_claims.feeds_per_tick()


def _many_due(db, owner, shop, minutes_ago):
    """Two dashboards of ELEVEN tool feeds each in ``owner``'s workspace, all due ``minutes_ago``."""
    feeds = {f"orders_{n}": r.orders_feed(*shop) for n in range(ELEVEN)}
    made = [r.dashboard_id_of(r.make(db, owner, feeds)) for _ in range(2)]
    for dashboard_id in made:
        for row in r.rows(db, dashboard_id).values():
            row.next_run_at = MOMENT - timedelta(minutes=minutes_ago)
        db.commit()  # before rows() is asked again: it reads afresh and would drop these edits
    return made


def test_a_tick_claims_at_most_its_cap_of_one_workspace_so_another_workspaces_feed_runs_too(db, owner, shop):
    crowded = _many_due(db, owner, shop, minutes_ago=30)
    other_ws = h.workspace(db)
    other_owner = r.caller_of(other_ws, h.member(db, other_ws, "owner")[1])
    other = _due(db, other_owner, r.shop(db, other_ws))

    claimed = feed_claims.claim_due(db, MOMENT)

    by_workspace = [str(item.workspace_id) for item in claimed]
    assert by_workspace.count(str(owner.workspace_id)) == feed_claims.FEEDS_PER_WORKSPACE_PER_TICK == 10
    assert [(str(item.dashboard_id), item.feed.key) for item in claimed if str(item.workspace_id) == str(other_ws)
            ] == [(other, "orders")]
    left = [row for dashboard_id in crowded for row in r.rows(db, dashboard_id).values() if row.next_run_at <= MOMENT]
    assert len(left) == 2 * ELEVEN - feed_claims.FEEDS_PER_WORKSPACE_PER_TICK


def test_the_feeds_a_workspace_claims_in_a_tick_are_its_oldest(db, owner, shop):
    older, newer = _many_due(db, owner, shop, minutes_ago=30)
    for row in r.rows(db, older).values():
        row.next_run_at = MOMENT - timedelta(minutes=40)
    db.commit()

    claimed = feed_claims.claim_due(db, MOMENT)

    assert {str(item.dashboard_id) for item in claimed} == {older}
    assert len(claimed) == feed_claims.FEEDS_PER_WORKSPACE_PER_TICK

@pytest.mark.parametrize("column", ["paused_at", "deleted_at"])
def test_a_paused_or_deleted_workspaces_due_feed_is_not_claimed(db, ws, owner, shop, column):
    dashboard_id = _due(db, owner, shop)
    db.query(Workspace).filter(Workspace.id == ws).update({column: MOMENT.replace(tzinfo=None)},
                                                         synchronize_session=False)
    db.commit()

    assert feed_claims.claim_due(db, MOMENT) == ()
    assert r.rows(db, dashboard_id)["orders"].next_run_at <= MOMENT

def test_a_claimed_feed_is_not_claimed_again_and_its_next_run_is_a_short_lease(db, owner, shop):
    dashboard_id = _due(db, owner, shop, every=900)

    first = feed_claims.claim_due(db, MOMENT)
    second = feed_claims.claim_due(db, MOMENT)

    assert [(str(item.dashboard_id), item.feed.key) for item in first] == [(dashboard_id, "orders")]
    assert second == ()
    lease = MOMENT + timedelta(seconds=feed_claims.claim_lease_seconds())
    assert r.rows(db, dashboard_id)["orders"].next_run_at == lease < MOMENT + timedelta(seconds=900)


def test_a_workspace_with_background_work_paused_is_not_run_and_keeps_its_data(db, owner, shop, monkeypatch):
    dashboard_id = _due(db, owner, shop)
    row = r.rows(db, dashboard_id)["orders"]
    row.status, row.data = "ok", {"value": 7}
    db.commit()
    monkeypatch.setattr(feed_claims, "background_allowed", lambda _db, _ws: False)
    executor = r.FakeExecutor(answer=r.result_of(r.ORDERS))

    counts = _tick(db, executor)

    assert executor.calls == [] and counts == {"ran": 0, "paused": 1, "not_stored": 0}
    row = r.rows(db, dashboard_id)["orders"]
    assert (row.status, row.error, row.data) == ("unavailable", feed_claims.PAUSED, {"value": 7})


def test_with_the_switch_off_a_tick_does_nothing(db, owner, shop, monkeypatch):
    dashboard_id = _due(db, owner, shop)
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)
    executor = r.FakeExecutor(answer=r.result_of(r.ORDERS))

    assert _tick(db, executor) == {"ran": 0, "paused": 0, "not_stored": 0}
    assert executor.calls == []
    assert r.rows(db, dashboard_id)["orders"].next_run_at == MOMENT - timedelta(seconds=1)


def test_with_the_switch_off_the_handler_reads_nothing(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)

    def untouchable(*_args):
        raise AssertionError("the tick read the database while dashboards are off")

    monkeypatch.setattr(timer, "own_session_work", untouchable)
    asyncio.run(timer.run_dashboard_feeds(object()))


# --------------------------------------------------------------------------- the kind and its schedule


def test_the_kind_is_registered_one_at_a_time_and_a_backlog_runs_once():
    from core.jobs import worker
    from core.jobs.registry import CATCH_UP_LATEST, kind_of
    from services import scheduler_boot

    spec = kind_of(timer.DASHBOARD_FEEDS_KIND)
    assert timer.DASHBOARD_FEEDS_KIND == "dashboards.feeds"
    assert (spec.catch_up, spec.concurrency, spec.workspace_concurrency) == (CATCH_UP_LATEST, 1, 1)
    assert spec.handler is timer.run_dashboard_feeds
    assert "services.dashboards.feed_scheduler" in worker.HANDLER_MODULES
    assert ("DASHBOARDS_ENABLED", "DashboardFeedsScheduler", "services.dashboards.feed_scheduler",
            "get_dashboard_feeds_scheduler") in scheduler_boot._BEFORE_SCHEDULED_TASKS


def test_the_timer_is_an_anchored_interval_on_the_platform_schedule(monkeypatch):
    from core.jobs import schedules

    declared = []
    monkeypatch.setattr(config, "DASHBOARD_FEEDS_TICK_SECONDS", 45)
    monkeypatch.setattr(schedules, "schedule", lambda scheduler, kind, sid, trigger: declared.append((kind, sid, trigger)))

    asyncio.run(timer.DashboardFeedsScheduler().start(scheduler=object()))

    (kind, sid, trigger), = declared
    assert (kind, sid) == (timer.DASHBOARD_FEEDS_KIND, schedules.PLATFORM)
    assert trigger.interval == timedelta(seconds=45)
    assert trigger.start_date == schedules.ANCHOR
