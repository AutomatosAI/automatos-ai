"""PRD-300, the dashboards review's package 5, "Alerts that fire, clear and reach people".

* **LV-5, an empty answer is clean and a gap clears the pending time**: a good run with no number in it (a PromQL
  comparison answers nothing while all is well) clears a pending breach and resolves a firing alert; a breach whose
  last good run came more than ``PENDING_GAP_INTERVALS`` intervals before is pending afresh; breaches in a row over
  ``for_seconds`` still fire.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from services.dashboards.feeds.problem import STATUS_FAILED
from services.dashboards.telemetry.threshold_alerts import (
    ALERT_STATUS_FIRING, ALERT_STATUS_OK, ALERT_STATUS_PENDING, ALERT_STATUS_RESOLVED, PENDING_GAP_INTERVALS,
    evaluate_threshold_tick,
)
from services.dashboards.telemetry.ticker import run_telemetry_tick
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_alerts as a

T0 = datetime(2026, 12, 22, 9, 0, 0, tzinfo=timezone.utc)
BREACH = FeedOutcome(STATUS_OK, {"value": 0.5}, None, 5)
EMPTY = FeedOutcome(STATUS_OK, {"value": None}, None, 5)
NOTHING = FeedOutcome(STATUS_OK, None, None, 5)
DOWN = FeedOutcome(STATUS_FAILED, None, "The datasource did not answer.", 5)


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _tick(db, feed, row, outcome, at, previous_good_at=None):
    return evaluate_threshold_tick(db, row=row, feed=feed, outcome=outcome, now=at, previous_good_at=previous_good_at)


# --------------------------------------------------------------------------- LV-5: empty answers and gaps


@pytest.mark.parametrize("empty", [EMPTY, NOTHING], ids=["no-number", "no-data"])
def test_an_empty_good_answer_resolves_a_firing_alert(db, empty):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, resolve_ticks=2)

    fired = _tick(db, feed, row, BREACH, T0)
    assert fired is not None and fired.kind == "fired" and row.alert_status == ALERT_STATUS_FIRING

    assert _tick(db, feed, row, empty, T0 + timedelta(seconds=10)) is None
    assert row.alert_status == ALERT_STATUS_FIRING and row.alert_clean_ticks == 1
    resolved = _tick(db, feed, row, empty, T0 + timedelta(seconds=20))

    assert resolved is not None and resolved.kind == "resolved"
    assert row.alert_status == ALERT_STATUS_RESOLVED and row.alert_active_fired_at is None
    (alert,) = a.alert_rows(db, ws)
    assert alert.status == "resolved" and alert.resolved_at is not None


def test_an_empty_good_answer_clears_a_pending_breach_and_a_failed_run_does_not(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)

    assert _tick(db, feed, row, BREACH, T0) is None and row.alert_pending_since == T0
    assert _tick(db, feed, row, DOWN, T0 + timedelta(seconds=10)) is None
    assert row.alert_status == ALERT_STATUS_PENDING and row.alert_pending_since == T0  # a failed run is neither
    assert _tick(db, feed, row, EMPTY, T0 + timedelta(seconds=20)) is None
    assert row.alert_status == ALERT_STATUS_OK and row.alert_pending_since is None


def test_a_breach_after_a_gap_is_pending_afresh_and_does_not_fire(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    a_day_on = T0 + timedelta(days=1)

    assert _tick(db, feed, row, BREACH, T0) is None and row.alert_pending_since == T0
    assert _tick(db, feed, row, BREACH, a_day_on, previous_good_at=T0) is None

    assert row.alert_status == ALERT_STATUS_PENDING and row.alert_pending_since == a_day_on
    assert a.alert_rows(db, ws) == []


def test_the_gap_allowed_is_a_few_intervals_so_one_failed_run_between_breaches_keeps_the_pending_time(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    allowed = PENDING_GAP_INTERVALS * a.EVERY
    assert 2 * a.EVERY <= allowed < 4 * a.EVERY  # one failed run between, kept; two in a row, a gap

    assert _tick(db, feed, row, BREACH, T0) is None
    within = T0 + timedelta(seconds=allowed)
    assert _tick(db, feed, row, BREACH, within, previous_good_at=T0) is None
    assert row.alert_pending_since == T0
    past = within + timedelta(seconds=allowed + 1)
    assert _tick(db, feed, row, BREACH, past, previous_good_at=within) is None
    assert row.alert_pending_since == past


def test_breaches_in_a_row_over_for_seconds_still_fire_once(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    previous = None
    fired = []
    for step in range(0, 61, a.EVERY):
        at = T0 + timedelta(seconds=step)
        transition = _tick(db, feed, row, BREACH, at, previous_good_at=previous)
        fired.extend([transition] if transition is not None else [])
        previous = at

    assert [t.kind for t in fired] == ["fired"]
    assert fired[0].at == T0 + timedelta(seconds=60) and row.alert_status == ALERT_STATUS_FIRING
    assert len(a.alert_rows(db, ws)) == 1


def test_the_ticker_measures_the_gap_from_the_last_good_run_before_it_stores_this_one(db):
    ws = h.workspace(db)
    _dash, _feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    now = datetime.now(timezone.utc) + timedelta(seconds=1)
    long_ago = now - timedelta(days=1)
    row.alert_status, row.alert_pending_since, row.fetched_at = ALERT_STATUS_PENDING, long_ago, long_ago
    row.next_run_at = now - timedelta(seconds=1)
    db.flush()

    async def breach(_feed, _ws, **_kw):
        return BREACH

    ran = asyncio.run(run_telemetry_tick(db_work=a.inline_work(db), now=now, active_dashboards=set(), runner=breach))

    assert ran == 1
    db.refresh(row)
    assert row.alert_status == ALERT_STATUS_PENDING and row.alert_pending_since == now
    assert a.alert_rows(db, ws) == []
