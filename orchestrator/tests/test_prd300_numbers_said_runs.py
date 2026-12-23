"""PRD-300, the 22 Dec review's package 3, "Numbers that are right, or say they're not": runs, rows and alerts.

* **Why a run is partial** (``partial_said``): an answer that only looks cut off carries no sentence (the tile says
  its own line); a figure over exactly a common page size with no limit, rows not counted and rows dated in the future
  each carry theirs, after the cut-off line when the answer looks cut off too. A tool feed's run says them
  (``feed_run.shaped_outcome``), and a row stores a partial run's sentence beside its data (``store_outcome``).
* **Data that cannot be stored**: the timer and the telemetry ticker store the run as ``failed`` with a sentence and
  no data, so its tile says so; on Postgres a value feed whose text holds a NUL is stored, cleaned.
* **A capped log count**: a LogQL log query's value that reaches its limit is ``partial``, "At least N"; a new alert
  rule on such a feed is refused where it is saved, drafted or tried (a stored one keeps its feed and its alert), and
  one on a table is refused at the check, with its own sentence.
* **The worst series**: a value shape whose query answers several series keeps every series' value, and an alert
  watches the one furthest past its threshold.
* Auto is told a partial trial's own sentence.
"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from config import config
from modules.tools.discovery import dashboard_tile
from services.dashboards import feed_claims, feed_rows
from services.dashboards import feed_scheduler as timer
from services.dashboards import partial_said as said
from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL, FeedOutcome, shaped_outcome
from services.dashboards.feeds.definition import (
    ALERT_ON_A_LOG_COUNT, ALERT_ON_A_TABLE, Feed, check_new_alerts, checked_feed,
)
from services.dashboards.shown import feeds_by_key
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.feeds.problem import STATUS_FAILED
from services.dashboards.shapes.apply import Shaped
from services.dashboards.telemetry import adapters, runner, ticker
from services.dashboards.telemetry.threshold_alerts import extract_observed_value
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

MOMENT = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)
SOURCE = {"kind": "tool", "app": "SHOP", "action": "SHOP_LIST_ORDERS"}
SUM = {"kind": "sum", "rows": "/orders", "field": "/total"}
COUNT = {"kind": "count", "rows": "/orders"}
NOT_COUNTED_ONE = "1 row not counted: its figure is not a number."
ALERT = {"op": "gt", "value": 100, "for_seconds": 0}


def _tool(shape):
    return checked_feed("orders", {"source": SOURCE, "shape": shape})


def _datasource(query, shape_kind="value", **extra):
    source = {"kind": "datasource", "connection_id": str(uuid4()), "engine": "loki", "query": query}
    return {"source": {**source, **extra}, "shape": {"kind": shape_kind}}


def _ran(shape, answer, params=None):
    return shaped_outcome(_tool(shape), answer, params or {}, MOMENT, time.monotonic(), None)


# --------------------------------------------------------------------------- why a run is partial


def test_the_sentences_count_one_row_and_many():
    assert said.counted(said.NOT_COUNTED, 1) == NOT_COUNTED_ONE
    assert said.counted(said.NOT_COUNTED, 3) == "3 rows not counted: their figure is not a number."
    assert said.counted(said.FUTURE, 2) == "2 rows dated in the future left out."
    assert said.shaped_reasons(Shaped({"value": 1}, 0, 0)) == ()
    assert said.shaped_reasons(Shaped({"value": 1}, 2, 1)) == (
        "2 rows not counted: their figure is not a number.", "1 row dated in the future left out.")


def test_a_cut_off_answer_alone_keeps_the_tiles_own_line():
    assert said.partial_sentence(True, ()) is None
    assert said.partial_sentence(False, ()) is None
    assert said.partial_sentence(True, ("A.",)) == f"{said.CUT_OFF} A."
    assert said.partial_sentence(False, ("A.", "B.")) == "A. B."


def test_a_run_whose_rows_are_all_numbers_is_ok_with_no_sentence():
    outcome = _ran(SUM, {"orders": [{"total": "12.50"}, {"total": "$1,000"}]})
    assert (outcome.status, outcome.data, outcome.error) == (STATUS_OK, {"value": 1012.5}, None)


def test_a_run_with_a_row_not_counted_is_partial_and_says_how_many():
    outcome = _ran(SUM, {"orders": [{"total": "12.50"}, {"total": "n/a"}, {"total": None}]})
    assert (outcome.status, outcome.data, outcome.error) == (STATUS_PARTIAL, {"value": 12.5}, NOT_COUNTED_ONE)


def test_a_run_that_looks_cut_off_says_it_first_beside_the_rows_not_counted():
    cut = _ran(SUM, {"orders": [{"total": 5}], "next_cursor": "abc"})
    assert (cut.status, cut.error) == (STATUS_PARTIAL, None)
    both = _ran(SUM, {"orders": [{"total": 5}, {"total": "n/a"}], "next_cursor": "abc"})
    assert (both.status, both.error) == (STATUS_PARTIAL, f"{said.CUT_OFF} {NOT_COUNTED_ONE}")


def test_a_count_of_exactly_a_page_size_with_no_limit_may_be_a_first_page():
    thirty = {"orders": [{"id": n} for n in range(30)]}
    outcome = _ran(COUNT, thirty)
    assert (outcome.status, outcome.data, outcome.error) == (
        STATUS_PARTIAL, {"value": 30}, said.FIRST_PAGE.format(rows=30))
    assert _ran(COUNT, thirty, {"limit": 100}).status == STATUS_OK
    assert _ran(COUNT, {"orders": [{"id": n} for n in range(29)]}).status == STATUS_OK


def test_a_run_with_rows_dated_in_the_future_says_how_many_it_left_out():
    shape = {"kind": "series", "rows": "/orders", "x": {"field": "/at", "bucket": "day"}, "y": {"agg": "count"}}
    outcome = _ran(shape, {"orders": [{"at": "2026-12-09"}, {"at": "2099-01-01"}]})
    assert (outcome.status, outcome.data, outcome.error) == (
        STATUS_PARTIAL, {"points": [{"x": "2026-12-09", "y": 1}]}, "1 row dated in the future left out.")


def test_a_row_stores_a_partial_runs_sentence_beside_its_data_and_an_ok_run_clears_it():
    feed = checked_feed("orders", r.orders_feed("SHOP", "SHOP_LIST_ORDERS"))
    row = feed_rows.new_row("ws", "d", feed, MOMENT)

    feed_claims.store_outcome(row, FeedOutcome(STATUS_PARTIAL, {"value": 3}, NOT_COUNTED_ONE, 12), MOMENT)
    assert (row.status, row.data, row.error, row.failures, row.fetched_at) == (
        STATUS_PARTIAL, {"value": 3}, NOT_COUNTED_ONE, 0, MOMENT)

    feed_claims.store_outcome(row, FeedOutcome(STATUS_OK, {"value": 4}, None, 12), MOMENT)
    assert (row.status, row.data, row.error) == (STATUS_OK, {"value": 4}, None)


def test_auto_is_told_a_partial_trials_own_sentence():
    assert dashboard_tile._partial_said({"status": "partial", "error": NOT_COUNTED_ONE}) == (
        dashboard_tile.PARTIAL_SAID.format(said=NOT_COUNTED_ONE))
    assert dashboard_tile._partial_said({"status": "partial", "error": None}) == dashboard_tile.CUT_OFF


# --------------------------------------------------------------------------- data that cannot be stored


def test_the_timer_stores_a_run_it_could_not_store_as_failed(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    item = feed_claims.Claimed(dashboard_id="d", workspace_id="ws", feed=_tool(COUNT))
    ran = FeedOutcome(STATUS_OK, {"value": "a"}, None, 7)
    stored = []

    async def run(*_args, **_kwargs):
        return ran

    async def work(fn, *args):
        if fn is timer.claim_due:
            return (item,)
        if fn is timer.background_ok:
            return True
        stored.append(args[1])
        if len(stored) == 1:
            raise RuntimeError("the database refused the data")
        return True

    monkeypatch.setattr(timer, "run_tool_feed", run)
    counts = asyncio.run(timer.run_tick(MOMENT, db_work=work))

    assert counts == {"ran": 1, "paused": 0, "not_stored": 1}
    assert stored == [ran, FeedOutcome(STATUS_FAILED, None, timer.NOT_STORED_SENTENCE, 7)]


def test_the_telemetry_ticker_stores_a_run_it_could_not_store_as_failed():
    item = feed_claims.Claimed(dashboard_id="d", workspace_id="ws", feed=checked_feed("cpu", _datasource("up")))
    ran = FeedOutcome(STATUS_OK, {"value": 1.0}, None, 7)
    stored = []

    async def run(*_args, **_kwargs):
        return ran

    async def work(fn, *args):
        if fn is ticker._datasource_revision:
            return None
        if fn is ticker._settle_if_current:
            raise RuntimeError("the database refused the data")
        stored.append(args[1])
        return True, None

    done = asyncio.run(ticker._execute_one_claimed(item, work, MOMENT, run, asyncio.Semaphore(1)))

    assert done is item
    assert stored == [FeedOutcome(STATUS_FAILED, None, timer.NOT_STORED_SENTENCE, 7)]


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(feed_claims, "background_allowed", lambda _db, _ws: True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _ticked(db, shape, answer):
    ws = h.workspace(db)
    owner = r.caller_of(ws, h.member(db, ws, "owner")[1])
    shop = r.shop(db, ws)
    dashboard_id = r.dashboard_id_of(r.make(db, owner, {"orders": r.orders_feed(*shop, shape=shape)}))
    r.due_now(db, dashboard_id, MOMENT)
    counts = asyncio.run(timer.run_tick(MOMENT, executor=r.FakeExecutor(answer=r.result_of(answer)),
                                        db_work=r.inline_work(db)))
    return counts, r.rows(db, dashboard_id)["orders"]


def test_on_postgres_a_value_whose_text_holds_a_nul_is_stored_cleaned(db):
    counts, row = _ticked(db, {"kind": "value", "field": "/note"}, {"note": "paid\x00 in full"})
    assert counts == {"ran": 1, "paused": 0, "not_stored": 0}
    assert (row.status, row.data, row.error) == (STATUS_OK, {"value": "paid in full"}, None)


def test_on_postgres_a_partial_runs_sentence_is_stored_on_its_row(db):
    _counts, row = _ticked(db, SUM, {"orders": [{"id": 1, "total": "12.50"}, {"id": 2, "total": "n/a"}]})
    assert (row.status, row.data, row.error, row.failures) == (STATUS_PARTIAL, {"value": 12.5}, NOT_COUNTED_ONE, 0)
    assert row.next_run_at == MOMENT + timedelta(seconds=3600)


# --------------------------------------------------------------------------- a capped log count


@pytest.mark.parametrize("extra, value, capped", [
    ({}, 50.0, 50), ({}, 49.0, None), ({"limit": 10}, 10.0, 10), ({"limit": 200}, 200.0, 200), ({}, None, None),
])
def test_a_log_count_that_reaches_its_limit_is_at_least_that(extra, value, capped):
    feed = checked_feed("errors", _datasource('{app="shop"} |= "error"', **extra))
    assert runner.capped_count(feed, {"value": value}) == capped


def test_a_capped_log_count_is_partial_and_says_at_least():
    feed = checked_feed("errors", _datasource('{app="shop"} |= "error"'))
    outcome = runner._good_outcome(feed, {"value": 50.0}, 5, None)
    assert (outcome.status, outcome.error) == (STATUS_PARTIAL, "At least 50: the count stops at 50.")
    assert runner._good_outcome(feed, {"value": 3.0}, 5, None).status == STATUS_OK


def test_a_metric_query_or_a_table_is_never_capped():
    metric = checked_feed("errors", _datasource('sum(count_over_time({app="shop"}[5m]))'))
    assert runner.capped_count(metric, {"value": 50.0}) is None
    table = checked_feed("errors", _datasource('{app="shop"}', "table"))
    assert runner.capped_count(table, {"rows": [], "total": 50}) is None


def test_a_new_alert_on_a_log_count_or_a_table_is_refused_with_its_own_sentence():
    stored = checked_feed("errors", {**_datasource('{app="shop"} |= "error"'), "alert": ALERT})
    with pytest.raises(FeedRefused) as on_count:
        check_new_alerts((stored,))
    assert on_count.value.message == ALERT_ON_A_LOG_COUNT.format(key="errors")
    with pytest.raises(FeedRefused) as on_table:
        checked_feed("errors", {**_datasource('sum(rate({app="shop"}[5m]))', "table"), "alert": ALERT})
    assert on_table.value.message == ALERT_ON_A_TABLE.format(key="errors")


def test_a_log_count_alert_the_shown_version_already_has_is_left_alone_on_a_save():
    stored = checked_feed("errors", {**_datasource('{app="shop"} |= "error"'), "alert": ALERT})
    check_new_alerts((stored,), frozenset({stored.digest}))
    changed = checked_feed("errors", {**_datasource('{app="shop"} |= "fatal"'), "alert": ALERT})
    with pytest.raises(FeedRefused):
        check_new_alerts((changed,), frozenset({stored.digest}))


def test_a_stored_alert_on_a_log_count_keeps_its_feed_and_its_alert():
    definition = {**_datasource('{app="shop"} |= "error"'), "alert": ALERT}
    document = {"createSurface": {"metadata": {"extensions": {"app_automatos_feeds": {"errors": definition}}}}}
    found = feeds_by_key(document)
    assert isinstance(found["errors"], Feed) and found["errors"].alert is not None


def test_an_alert_on_a_metric_querys_value_is_kept():
    feed = checked_feed("errors", {**_datasource('sum(count_over_time({app="shop"}[5m]))'), "alert": ALERT})
    assert feed.alert["op"] == "gt"


# --------------------------------------------------------------------------- the worst series


def _instant(*values):
    return {"data": {"result": [{"metric": {"service": f"s{n}"}, "value": [1, str(value)]}
                                for n, value in enumerate(values)]}}


def test_a_value_of_several_series_keeps_every_series_value():
    assert adapters._shape_prometheus_instant(_instant(1, 9, 0.5), "value", "tenant") == {
        "value": 1.0, "values": [1.0, 9.0, 0.5]}
    assert adapters._shape_prometheus_instant(_instant(4), "value", "tenant") == {"value": 4.0}
    matrix = {"data": {"resultType": "matrix", "result": [{"metric": {}, "values": [[1, "2"], [2, "3"]]},
                                                          {"metric": {}, "values": [[1, "7"]]}]}}
    assert adapters._shape_loki_payload(matrix, "value", "tenant", 10) == {"value": 3.0, "values": [3.0, 7.0]}


def test_an_alert_watches_the_worst_series_of_a_value():
    data = {"value": 1.0, "values": [1.0, 9.0, 0.5]}
    assert extract_observed_value(data, op="gt") == 9.0
    assert extract_observed_value(data, op="gte") == 9.0
    assert extract_observed_value(data, op="lt") == 0.5
    assert extract_observed_value({"value": 1.0}, op="lt") == 1.0
    assert extract_observed_value({"value": 2.0, "values": []}, op="gt") == 2.0
