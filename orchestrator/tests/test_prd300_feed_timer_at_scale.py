"""PRD-300 dashboards review, package 4: the feeds timer at scale.

* The claim holds a row for a short lease, not a whole interval: a run's outcome sets the real next time (the
  claim's time plus the interval), a process that stops mid-tick leaves only the lease, so its feeds are due again
  when it ends, and a refresh asked while a feed runs is kept.
* A workspace where background work is paused is due again an interval after the claim.
* A tick runs its feeds at once, at most ``DASHBOARD_FEEDS_AT_ONCE`` in all and
  ``DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE`` of one workspace.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the executor is a fake.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from services.dashboards import feed_claims
from services.dashboards import feed_scheduler as timer
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

MOMENT = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)
EVERY = 900
GOOD = FeedOutcome(STATUS_OK, {"value": 3}, None, 5)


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


def _due(db, owner, shop, feeds=1):
    made = r.make(db, owner, {f"orders_{n}": r.orders_feed(*shop, every=EVERY) for n in range(feeds)})
    dashboard_id = r.dashboard_id_of(made)
    r.due_now(db, dashboard_id, MOMENT)
    return dashboard_id


def _lease():
    return MOMENT + timedelta(seconds=feed_claims.claim_lease_seconds())


# --------------------------------------------------------------------------- the lease


def test_the_lease_outlasts_a_whole_tick_and_is_shorter_than_any_interval():
    deadline = feed_claims.feed_deadline_seconds()
    assert deadline > int(config.DASHBOARD_FEED_TIMEOUT_SECONDS)
    assert feed_claims.claim_lease_seconds() > feed_claims.WAVES_PER_TICK * deadline
    assert feed_claims.claim_lease_seconds() < int(config.DASHBOARD_FEED_MIN_SECONDS)


def test_a_settled_run_sets_the_next_run_to_the_claims_time_plus_its_interval(db, owner, shop):
    dashboard_id = _due(db, owner, shop)
    (item,) = feed_claims.claim_due(db, MOMENT)
    assert r.rows(db, dashboard_id)["orders_0"].next_run_at == _lease()

    assert feed_claims.settle(db, item, GOOD, MOMENT + timedelta(seconds=20)) is True

    assert r.rows(db, dashboard_id)["orders_0"].next_run_at == MOMENT + timedelta(seconds=EVERY)


def test_a_claim_that_never_settles_is_due_again_when_its_lease_ends_not_an_interval_later(db, owner, shop):
    dashboard_id = _due(db, owner, shop)
    assert len(feed_claims.claim_due(db, MOMENT)) == 1

    assert feed_claims.claim_due(db, _lease() - timedelta(seconds=1)) == ()
    (again,) = feed_claims.claim_due(db, _lease())

    assert (str(again.dashboard_id), again.feed.key) == (dashboard_id, "orders_0")


def test_a_refresh_asked_while_the_feed_runs_is_kept(db, owner, shop):
    dashboard_id = _due(db, owner, shop)
    (item,) = feed_claims.claim_due(db, MOMENT)
    row = r.rows(db, dashboard_id)["orders_0"]
    row.next_run_at = MOMENT + timedelta(seconds=10)  # the refresh made it due now
    db.commit()

    feed_claims.settle(db, item, GOOD, MOMENT + timedelta(seconds=20))

    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.status, row.next_run_at) == ("ok", MOMENT + timedelta(seconds=10))


def test_a_paused_workspaces_feed_is_due_again_an_interval_after_its_claim(db, owner, shop, monkeypatch):
    dashboard_id = _due(db, owner, shop)
    monkeypatch.setattr(feed_claims, "background_allowed", lambda _db, _ws: False)

    counts = asyncio.run(timer.run_tick(MOMENT, executor=r.FakeExecutor(), db_work=r.inline_work(db)))

    assert counts["paused"] == 1
    assert r.rows(db, dashboard_id)["orders_0"].next_run_at == MOMENT + timedelta(seconds=EVERY)


# --------------------------------------------------------------------------- bounded concurrency


class CountingExecutor(r.FakeExecutor):
    """A fake executor that answers after a short wait and records how many calls were in flight at most, in all
    and in each workspace."""

    def __init__(self) -> None:
        super().__init__(answer=r.result_of(r.ORDERS), sleep_seconds=0.05)
        self.now = Counter()
        self.most = Counter()

    async def execute(self, action, params, agent_id, workspace_id, app_name=None, skip_validation=False):
        for key in ("all", str(workspace_id)):
            self.now[key] += 1
            self.most[key] = max(self.most[key], self.now[key])
        try:
            return await super().execute(action, params, agent_id, workspace_id, app_name, skip_validation)
        finally:
            for key in ("all", str(workspace_id)):
                self.now[key] -= 1


def test_a_tick_runs_its_feeds_at_once_within_its_bound_and_each_workspaces(db, owner, shop, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEEDS_AT_ONCE", 3)
    monkeypatch.setattr(config, "DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE", 2)
    first = _due(db, owner, shop, feeds=4)
    other_ws = h.workspace(db)
    other_owner = r.caller_of(other_ws, h.member(db, other_ws, "owner")[1])
    second = _due(db, other_owner, r.shop(db, other_ws), feeds=4)
    executor = CountingExecutor()

    counts = asyncio.run(timer.run_tick(MOMENT, executor=executor, db_work=r.inline_work(db)))

    assert counts == {"ran": 6, "paused": 0, "not_stored": 0}  # feeds_per_tick() is 2 waves of 3
    assert executor.most["all"] == 3
    assert executor.most[str(owner.workspace_id)] == 2 and executor.most[str(other_ws)] == 2
    ran = [row for dashboard_id in (first, second) for row in r.rows(db, dashboard_id).values()
           if row.status == "ok"]
    assert len(ran) == 6 and {row.next_run_at for row in ran} == {MOMENT + timedelta(seconds=EVERY)}
