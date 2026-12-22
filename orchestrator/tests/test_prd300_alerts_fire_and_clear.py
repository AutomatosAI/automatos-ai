"""PRD-300, the dashboards review's package 5, "Alerts that fire, clear and reach people".

* **LV-5, an empty answer is clean and a gap clears the pending time**: a good run whose query answered no series
  (a PromQL comparison answers nothing while all is well) clears a pending breach and resolves a firing alert; a run
  whose samples were there but none a usable number (NaN) changes nothing; +Inf and -Inf are values, compared with
  the threshold; a breach whose last good run came more than ``PENDING_GAP_INTERVALS`` intervals before is pending
  afresh; breaches in a row over ``for_seconds`` still fire.
"""
from __future__ import annotations

import asyncio
import math
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from services.dashboards.feeds.problem import STATUS_FAILED
from services.dashboards.telemetry import adapters
from services.dashboards.telemetry.threshold_alerts import (
    ALERT_STATUS_FIRING, ALERT_STATUS_OK, ALERT_STATUS_PENDING, ALERT_STATUS_RESOLVED, PENDING_GAP_INTERVALS,
    evaluate_threshold_tick, extract_observed_value,
)
from services.dashboards.telemetry.ticker import run_telemetry_tick
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_alerts as a

T0 = datetime(2026, 12, 22, 9, 0, 0, tzinfo=timezone.utc)
BREACH = FeedOutcome(STATUS_OK, {"value": 0.5}, None, 5)
CLEAN = FeedOutcome(STATUS_OK, {"value": 0.01}, None, 5)
DOWN = FeedOutcome(STATUS_FAILED, None, "The datasource did not answer.", 5)


def _instant(*samples):
    """A Prometheus instant answer with one series for each sample, as the source writes it."""
    return {"status": "success", "data": {"resultType": "vector", "result": [
        {"metric": {"__name__": "errors", "pod": f"p{at}"}, "value": [1766394000, sample]}
        for at, sample in enumerate(samples)]}}


def _range(*samples):
    """A Prometheus range answer with one series whose samples are ``samples``, oldest first."""
    return {"status": "success", "data": {"resultType": "matrix", "result": [
        {"metric": {"__name__": "errors"}, "values": [[1766394000 + at, sample] for at, sample in enumerate(samples)]}]}}


def _ran(data):
    return FeedOutcome(STATUS_OK, data, None, 5)


EMPTY = _ran(adapters._shape_prometheus_instant(_instant(), "value", "workspace"))
EMPTY_SERIES = _ran(adapters._shape_prometheus_range({"status": "success", "data": {"result": []}}, "workspace"))
NAN = _ran(adapters._shape_prometheus_instant(_instant("NaN"), "value", "workspace"))
UNREADABLE = _ran(adapters._shape_prometheus_instant(_instant("not a number"), "value", "workspace"))
PLUS_INF = _ran(adapters._shape_prometheus_instant(_instant("+Inf"), "value", "workspace"))
MINUS_INF = _ran(adapters._shape_prometheus_instant(_instant("-Inf"), "value", "workspace"))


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


@pytest.mark.parametrize("empty", [EMPTY, EMPTY_SERIES], ids=["value", "series"])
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


# --------------------------------------------------------------------------- LV-5: what counts as a value


def test_the_adapters_mark_an_empty_answer_and_an_infinite_sample_and_mark_nothing_for_nan():
    assert EMPTY.data == {"value": None, adapters.EMPTY_KEY: True}
    assert EMPTY_SERIES.data == {"series": [], adapters.EMPTY_KEY: True}
    assert NAN.data == {"value": None} and UNREADABLE.data == {"value": None}
    assert PLUS_INF.data == {"value": None, adapters.INFINITE_KEY: [adapters.INF_UP]}
    assert MINUS_INF.data == {"value": None, adapters.INFINITE_KEY: [adapters.INF_DOWN]}
    two = adapters._shape_prometheus_instant(_instant("0.2", "+Inf"), "value", "workspace")
    assert two == {"value": 0.2, adapters.VALUES_KEY: [0.2], adapters.INFINITE_KEY: [adapters.INF_UP]}
    newest_inf = adapters._shape_prometheus_range(_range("0.2", "+Inf", "NaN"), "workspace")
    assert newest_inf["series"][0][adapters.INFINITE_KEY] == adapters.INF_UP
    assert adapters.INFINITE_KEY not in adapters._shape_prometheus_range(_range("+Inf", "0.2"), "workspace")["series"][0]


def test_infinite_values_are_compared_in_the_rules_direction():
    assert extract_observed_value(PLUS_INF.data, op="gt") == math.inf
    assert extract_observed_value(MINUS_INF.data, op="lt") == -math.inf
    two = adapters._shape_prometheus_instant(_instant("0.2", "-Inf"), "value", "workspace")
    assert extract_observed_value(two, op="gt") == 0.2 and extract_observed_value(two, op="lt") == -math.inf
    series = adapters._shape_prometheus_range(_range("0.2", "+Inf"), "workspace")
    assert extract_observed_value(series, op="gte") == math.inf
    assert extract_observed_value(NAN.data, op="gt") is None and extract_observed_value(EMPTY.data, op="gt") is None


def test_plus_inf_is_a_breach_of_a_pending_alert_and_fires_it_once_its_time_is_up(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=a.EVERY)

    assert _tick(db, feed, row, BREACH, T0) is None and row.alert_pending_since == T0
    fired = _tick(db, feed, row, PLUS_INF, T0 + timedelta(seconds=a.EVERY), previous_good_at=T0)

    assert fired is not None and fired.kind == "fired" and fired.observed == math.inf
    (alert,) = a.alert_rows(db, ws)
    assert alert.status == "firing" and alert.annotations["observed_value"] == adapters.INF_UP


def test_plus_inf_on_a_firing_alert_is_a_breach_and_holds_it_firing(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, resolve_ticks=2)
    assert _tick(db, feed, row, BREACH, T0).kind == "fired"
    assert _tick(db, feed, row, CLEAN, T0 + timedelta(seconds=10)) is None and row.alert_clean_ticks == 1

    assert _tick(db, feed, row, PLUS_INF, T0 + timedelta(seconds=20)) is None
    assert row.alert_status == ALERT_STATUS_FIRING and row.alert_clean_ticks == 0
    assert _tick(db, feed, row, CLEAN, T0 + timedelta(seconds=30)) is None
    assert row.alert_status == ALERT_STATUS_FIRING  # the +Inf breach began the count again


def test_minus_inf_breaches_a_below_rule(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, op="lt")

    fired = _tick(db, feed, row, MINUS_INF, T0)

    assert fired is not None and fired.kind == "fired" and fired.observed == -math.inf
    assert a.alert_rows(db, ws)[0].annotations["observed_value"] == adapters.INF_DOWN


@pytest.mark.parametrize("unusable", [NAN, UNREADABLE], ids=["nan", "not-a-number"])
def test_samples_with_no_usable_number_leave_a_pending_alert_as_it_was(db, unusable):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    assert _tick(db, feed, row, BREACH, T0) is None and row.alert_pending_since == T0

    assert _tick(db, feed, row, unusable, T0 + timedelta(seconds=10), previous_good_at=T0) is None

    assert row.alert_status == ALERT_STATUS_PENDING and row.alert_pending_since == T0


@pytest.mark.parametrize("unusable", [NAN, UNREADABLE], ids=["nan", "not-a-number"])
def test_samples_with_no_usable_number_never_resolve_a_firing_alert(db, unusable):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, resolve_ticks=2)
    assert _tick(db, feed, row, BREACH, T0).kind == "fired"
    assert _tick(db, feed, row, CLEAN, T0 + timedelta(seconds=10)) is None and row.alert_clean_ticks == 1

    for step in range(2, 6):
        assert _tick(db, feed, row, unusable, T0 + timedelta(seconds=10 * step)) is None

    assert row.alert_status == ALERT_STATUS_FIRING and row.alert_clean_ticks == 1
    assert a.alert_rows(db, ws)[0].status == "firing"
