"""PRD-300 dashboards review, package 4, second review: the stop notice, the leases.

* The managers are told of a stop whenever the run just stored stopped a feed that did not show a stop before:
  after a refresh came during the run that reached the limit, after the limit was lowered below a feed's
  failures, and when the run's outcome is stored as ``NOT_STORED_SENTENCE``. A stopped feed run again by a
  refresh that fails again says nothing.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the executor is a fake.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from services.dashboards import feed_claims
from services.dashboards import feed_scheduler as timer
from services.dashboards.feed_run import FeedOutcome
from services.dashboards.feeds.problem import STATUS_FAILED
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

MOMENT = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)
EVERY = 900
FAILED = FeedOutcome(STATUS_FAILED, None, "The app did not answer.", 5)
EARLIER = {"value": 41}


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


@pytest.fixture
def told(monkeypatch):
    sent = []

    async def tell(notice):
        sent.append(notice)

    monkeypatch.setattr(timer, "tell_managers", tell)
    return sent


def _failing(db, owner, shop, failures):
    """A due feed whose row ran well once, then failed ``failures`` times in a row: its dashboard's id."""
    made = r.make(db, owner, {"orders_0": r.orders_feed(*shop, every=EVERY)})
    dashboard_id = r.dashboard_id_of(made)
    r.due_now(db, dashboard_id, MOMENT)
    row = r.rows(db, dashboard_id)["orders_0"]
    row.status, row.data, row.failures = "failed", dict(EARLIER), failures
    db.commit()
    return dashboard_id


def _tick(db, at):
    return asyncio.run(timer.run_tick(at, executor=r.FakeExecutor(answer=r.failed_result()),
                                      db_work=r.inline_work(db)))


# --------------------------------------------------------------------------- the stop notice


def test_a_stop_reached_after_a_refresh_during_the_run_at_the_limit_is_told(db, owner, shop, told):
    limit = feed_claims.stop_after()
    dashboard_id = _failing(db, owner, shop, failures=limit - 1)
    (item,) = feed_claims.claim_due(db, MOMENT)
    refreshed = MOMENT + timedelta(seconds=10)
    row = r.rows(db, dashboard_id)["orders_0"]
    row.next_run_at = refreshed  # a refresh while the run at the limit was running
    db.commit()

    assert feed_claims.settle_run(db, item, FAILED, MOMENT + timedelta(seconds=20)) == feed_claims.Settled(
        stored=True, stopped=False)
    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.failures, row.next_run_at) == (limit, refreshed)

    _tick(db, refreshed)

    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.status, row.failures, row.next_run_at) == ("unavailable", limit + 1, None)
    assert len(told) == 1 and "orders_0" in told[0].message


def test_a_stop_after_the_limit_was_lowered_below_a_feeds_failures_is_told(db, owner, shop, told, monkeypatch):
    dashboard_id = _failing(db, owner, shop, failures=5)
    monkeypatch.setattr(config, "DASHBOARD_FEED_STOP_AFTER_FAILURES", 3)

    _tick(db, MOMENT)

    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.status, row.failures, row.next_run_at) == ("unavailable", 6, None)
    assert len(told) == 1


def test_a_stop_reached_by_a_run_stored_as_not_stored_is_told(db, owner, shop, told, monkeypatch):
    limit = feed_claims.stop_after()
    dashboard_id = _failing(db, owner, shop, failures=limit - 1)
    real = timer.settle_run

    def refuses_the_first(db_, item, outcome, now):
        if outcome.error != timer.NOT_STORED_SENTENCE:
            raise ValueError("the database would not store this outcome")
        return real(db_, item, outcome, now)

    monkeypatch.setattr(timer, "settle_run", refuses_the_first)

    counts = _tick(db, MOMENT)

    row = r.rows(db, dashboard_id)["orders_0"]
    assert counts["not_stored"] == 1
    assert (row.status, row.failures, row.next_run_at) == ("unavailable", limit, None)
    assert len(told) == 1


def test_a_stopped_feed_run_again_by_a_refresh_that_fails_again_says_nothing(db, owner, shop, told):
    limit = feed_claims.stop_after()
    dashboard_id = _failing(db, owner, shop, failures=limit - 1)
    _tick(db, MOMENT)
    assert len(told) == 1
    later = MOMENT + timedelta(seconds=EVERY)
    row = r.rows(db, dashboard_id)["orders_0"]
    row.next_run_at = later  # a refresh, which leaves the stop's sentence until the run is stored
    db.commit()

    _tick(db, later)

    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.status, row.failures, row.next_run_at) == ("unavailable", limit + 1, None)
    assert len(told) == 1
