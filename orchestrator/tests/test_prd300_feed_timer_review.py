"""PRD-300 dashboards review, package 4, second review: the stop notice, the leases.

* The managers are told of a stop whenever the run just stored stopped a feed that did not show a stop before:
  after a refresh came during the run that reached the limit, after the limit was lowered below a feed's
  failures, and when the run's outcome is stored as ``NOT_STORED_SENTENCE``. A stopped feed run again by a
  refresh that fails again says nothing.
* A tool feed's claim holds its row longer than a tick can take for any split of its feeds among workspaces and any
  order their runs ask in (checked against a simulation of the timer's two bounds, every run lasting its whole
  slot), and is shorter than any interval at the defaults. A live feed's claim holds its row for its interval, or
  for the longest a telemetry tick can take when that is longer.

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


# --------------------------------------------------------------------------- the lease outlasts any tick


def _simulated_slots(split, at_once, of_one_at_once, order):
    """When a tick's last run ends, in slots, when every run lasts one whole slot: each run takes a place of its
    workspace, then a place of the tick, each first come first served, as the timer's two semaphores give them.
    ``split`` is how many feeds each workspace has; ``order`` the workspaces in the order their runs ask."""
    from collections import deque

    tick = {"free": at_once, "waiting": deque()}
    places = [{"free": of_one_at_once, "waiting": deque()} for _ in split]
    ending, now, last = [], 0, 0

    def ask_tick(w):
        if tick["free"] and not tick["waiting"]:
            tick["free"] -= 1
            ending.append((now + 1, w))
        else:
            tick["waiting"].append(w)

    def ask(w):
        if places[w]["free"] and not places[w]["waiting"]:
            places[w]["free"] -= 1
            ask_tick(w)
        else:
            places[w]["waiting"].append(w)

    for w in order:
        ask(w)
    while ending:
        now = min(end for end, _w in ending)
        done = [w for end, w in ending if end == now]
        ending[:] = [(end, w) for end, w in ending if end != now]
        last = now
        for w in done:
            if tick["waiting"]:
                ending.append((now + 1, tick["waiting"].popleft()))
            else:
                tick["free"] += 1
            if places[w]["waiting"]:
                ask_tick(places[w]["waiting"].popleft())
            else:
                places[w]["free"] += 1
    return last


def _orders(split):
    """Several orders the runs may ask in: each workspace's runs one workspace after another (every order of the
    workspaces, up to a few), and round robin."""
    from itertools import islice, permutations

    orders = [[w for w in chosen for _ in range(split[w])]
              for chosen in islice(permutations(range(len(split))), 24)]
    turns = max(split)
    orders.append([w for turn in range(turns) for w in range(len(split)) if turn < split[w]])
    return orders


def _splits(claimed, of_one):
    """Ways a tick's claimed feeds may fall among workspaces, at most ``of_one`` of one workspace."""
    def filled(size):
        sizes = [size] * (claimed // size)
        return sizes + ([claimed % size] if claimed % size else [])

    found = {tuple(filled(size)) for size in range(1, of_one + 1)}
    found.add((of_one,))
    found.update({tuple(filled(of_one)[:n]) for n in range(1, len(filled(of_one)) + 1)})
    return [list(split) for split in found if split]


@pytest.mark.parametrize("at_once, of_one_at_once", [(10, 5), (10, 1), (3, 2), (1, 1), (4, 4), (10, 10), (2, 7)])
def test_the_lease_outlasts_the_longest_tick_of_any_split(at_once, of_one_at_once, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEEDS_AT_ONCE", at_once)
    monkeypatch.setattr(config, "DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE", of_one_at_once)
    claimed = feed_claims.feeds_per_tick()
    of_one = min(feed_claims.FEEDS_PER_WORKSPACE_PER_TICK, claimed)
    lease = feed_claims.claim_lease_seconds()

    for split in _splits(claimed, of_one):
        for order in _orders(split):
            slots = _simulated_slots(split, at_once, of_one_at_once, order)
            assert slots * feed_claims.slot_seconds() <= lease, (split, order, slots, lease)


def test_the_splits_the_review_named_take_three_and_ten_slots():
    assert _simulated_slots([5, 5, 10], 10, 5, [0] * 5 + [1] * 5 + [2] * 10) == 3
    assert _simulated_slots([10, 10], 10, 1, [0] * 10 + [1] * 10) == 10


def test_at_the_defaults_the_lease_is_shorter_than_any_interval():
    assert feed_claims.claim_lease_seconds() == 193
    assert feed_claims.claim_lease_seconds() < int(config.DASHBOARD_FEED_MIN_SECONDS)


def test_a_telemetry_lease_outlasts_the_longest_tick_and_is_never_shorter_than_the_interval():
    from services.dashboards.telemetry import ticker

    slot = float(config.DASHBOARD_LIVE_FEED_DEADLINE_SECONDS) + feed_claims.FEED_DEADLINE_MARGIN_SECONDS
    claimed, at_once = ticker.TELEMETRY_FEEDS_PER_TICK, ticker.TELEMETRY_MAX_CONCURRENCY
    worst = max(_simulated_slots([claimed], at_once, at_once, order) for order in _orders([claimed]))

    assert worst * slot <= ticker.telemetry_lease_seconds(10) == 85
    assert ticker.telemetry_lease_seconds(900) == 900
