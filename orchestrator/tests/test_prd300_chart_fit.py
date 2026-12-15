"""PRD-300 more chart kinds (14 Dec 2026): a dashboard's charts and figures fit the feeds they read
(``services/dashboards/chart_fit.py``). Pure, no database.

* A chart of a new kind reads the shape its data needs: a series shape for points, a pairs shape for a scatter, a
  grid shape for a heatmap and a one-series stacked chart; each refusal is its sentence.
* Its points bind to .../data/points.
* One scale: bars and a line, the stacked kinds and a radar measure one thing (a count against a sum is refused).
* A figure's trend binds to .../data/trend of its own feed, whose shape has a trend.
* A telemetry feed (PRD-308) answers several series at once: each binds to .../data/series/<n>/points, they are left
  out of the one-scale test, and its query never answers pairs, a grid or a trend.
* A document of each kind that fits passes; the four first kinds are never refused, whatever they bind, but for a
  series bound to a telemetry feed (15 Dec 2026): it binds to .../data/series/<n>/points of a series shape, since a
  telemetry feed keeps nothing at .../data/points and the chart would pass and draw empty. A chart of any kind on a
  LogQL log query with a series shape is refused: a log query answers rows, never series.
* A near-miss path on a telemetry feed (.../data/series/0/pointz, .../data/a/b, /feeds/<key>/points, a series number
  with a leading zero) is refused: its feed is the key after /feeds/, whatever follows it. ``bound_feed`` and
  ``own_feed`` keep their answers. A log query in brackets is a log query.
"""
from __future__ import annotations

import pytest

from services.a2ui_pages.chart_kinds import FIRST_KINDS, agreeing, rule_of
from services.dashboards.chart_fit import (
    LOG_QUERY_NOT_SERIES, NOT_ONE_SCALE, NOT_POINTS, NOT_TELEMETRY_POINTS, TREND_NO_FEED, TREND_NO_TREND, TREND_NOT_OWN, TREND_NOT_TREND, WRONG_SHAPE,
    check_chart_fits,
)
from services.dashboards.feeds.definition import BAD_DS_SHAPE, checked_feed
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.figure_feed import bound_feed, own_feed, path_feed
from services.module_host.module_pages import PageProblem

SOURCE = {"kind": "automatos", "read": "board.stats"}
SHAPES = {
    "orders_day": {"kind": "series", "rows": "/orders", "x": {"field": "/at", "bucket": "day"}, "y": {"agg": "count"}},
    "orders_last": {"kind": "series", "rows": "/orders", "x": {"field": "/at", "bucket": "day"},
                    "y": {"agg": "count"}},
    "revenue_day": {"kind": "series", "rows": "/orders", "x": {"field": "/at", "bucket": "day"},
                    "y": {"agg": "sum", "field": "/total"}},
    "revenue_avg": {"kind": "series", "rows": "/orders", "x": {"field": "/at", "bucket": "day"},
                    "y": {"agg": "avg", "field": "/total"}},
    "by_product": {"kind": "series", "rows": "/orders", "x": {"field": "/product"},
                   "y": {"agg": "sum", "field": "/total"}},
    "customers": {"kind": "pairs", "rows": "/customers", "x": {"field": "/orders"}, "y": {"field": "/spent"}},
    "tickets": {"kind": "grid", "rows": "/tickets", "x": {"field": "/at", "bucket": "day"},
                "group": {"field": "/status"}, "y": {"agg": "count"}},
    "orders": {"kind": "count", "rows": "/orders", "trend": {"field": "/at", "bucket": "week"}},
    "orders_flat": {"kind": "count", "rows": "/orders"},
}
FEEDS = tuple(checked_feed(key, {"source": SOURCE, "shape": shape}) for key, shape in SHAPES.items())


def _series(*keys, name="points"):
    return [{"label": key, "points": {"@path": f"/feeds/{key}/data/{name}"}} for key in keys]


def _chart(kind, *keys, name="points"):
    return {"id": "chart", "component": "Chart", "label": "Sales", "kind": kind, "series": _series(*keys, name=name)}


def _refusal(component):
    with pytest.raises(PageProblem) as refused:
        check_chart_fits([component], FEEDS)
    assert refused.value.status == 422
    return refused.value.message


TILE = '"Sales" (chart)'


@pytest.mark.parametrize("kind, keys", [
    ("pie", ("by_product",)), ("donut", ("by_product",)), ("treemap", ("by_product",)), ("funnel", ("by_product",)),
    ("bar-horizontal", ("by_product",)), ("radar", ("by_product",)), ("bar-line", ("orders_day", "orders_last")),
    ("bar-stacked", ("orders_day", "orders_last")), ("area-stacked", ("revenue_day", "revenue_avg")),
    ("bar-stacked", ("tickets",)), ("area-stacked", ("tickets",)), ("heatmap", ("tickets",)),
    ("scatter", ("customers",))])
def test_a_chart_of_each_kind_that_fits_its_feeds_passes(kind, keys):
    check_chart_fits([_chart(kind, *keys)], FEEDS)


@pytest.mark.parametrize("kind, key, shape, needs", [
    ("scatter", "by_product", "series", "a pairs shape (each row a point of two numbers)"),
    ("heatmap", "by_product", "series", "a grid shape"),
    ("bar-stacked", "by_product", "series", "a grid shape"),
    ("pie", "customers", "pairs", "a series shape"),
    ("funnel", "tickets", "grid", "a series shape")])
def test_a_chart_that_reads_the_wrong_shape_is_refused_naming_what_it_reads(kind, key, shape, needs):
    rule = rule_of(kind)

    assert _refusal(_chart(kind, key)) == WRONG_SHAPE.format(tile=TILE, said=rule.said, verb=agreeing(rule, "reads"),
                                                             n=1, key=key, shape=shape, needs=needs)


def test_a_kind_named_as_many_things_reads_with_a_verb_that_agrees():
    assert _refusal(_chart("bar-stacked", "by_product")).endswith(": stacked bars read a grid shape.")
    assert _refusal(_chart("pie", "customers")).endswith(": a pie reads a series shape.")


def test_a_new_kinds_points_bind_to_data_points():
    assert _refusal(_chart("pie", "by_product", name="rows")) == NOT_POINTS.format(
        tile=TILE, n=1, path='"/feeds/by_product/data/rows"')


@pytest.mark.parametrize("kind", ["bar-line", "bar-stacked", "area-stacked", "radar"])
def test_a_count_against_a_sum_is_two_scales_and_refused(kind):
    message = _refusal(_chart(kind, "orders_day", "revenue_day"))

    assert message == NOT_ONE_SCALE.format(tile=TILE, said=rule_of(kind).said, first="how many rows",
                                           second="the sum of total")


def test_two_aggs_of_one_field_are_one_scale():
    check_chart_fits([_chart("bar-line", "revenue_day", "revenue_avg")], FEEDS)


@pytest.mark.parametrize("kind", FIRST_KINDS)
def test_the_first_kinds_are_never_refused_whatever_they_bind(kind):
    check_chart_fits([_chart(kind, "orders_day", "revenue_day", "customers", "tickets")], FEEDS)
    check_chart_fits([_chart(kind, "orders", name="value")], FEEDS)


def test_a_written_series_has_no_feed_to_fit():
    chart = {**_chart("heatmap", "tickets"), "series": [{"label": "x", "points": [{"x": "Mon", "y": 1, "group": "a"}]}]}

    check_chart_fits([chart], FEEDS)


def _stat(trend, feed="orders", value="orders"):
    stat = {"id": "count", "component": "Stat", "label": "Orders", "value": {"@path": f"/feeds/{value}/data/value"},
            "trend": trend}
    return {**stat, "feed": feed} if feed else stat


def test_a_figures_trend_from_its_own_feed_passes():
    check_chart_fits([_stat({"@path": "/feeds/orders/data/trend"})], FEEDS)
    check_chart_fits([_stat({"@path": "/feeds/orders/data/trend"}, feed=None)], FEEDS)   # its value's feed
    check_chart_fits([_stat([{"x": "2026-12-07", "y": 4}], feed=None, value="orders_flat")], FEEDS)


@pytest.mark.parametrize("stat, sentence", [
    (_stat({"@path": "/feeds/orders/data/value"}),
     TREND_NOT_TREND.format(tile='"Orders" (count)', path='"/feeds/orders/data/value"')),
    (_stat({"@path": "/feeds/orders/data/trend"}, feed="orders_flat", value="orders_flat"),
     TREND_NOT_OWN.format(tile='"Orders" (count)', key="orders", own="orders_flat")),
    (_stat({"@path": "/feeds/orders_flat/data/trend"}, feed="orders_flat", value="orders_flat"),
     TREND_NO_TREND.format(tile='"Orders" (count)', key="orders_flat")),
    ({"id": "count", "component": "Stat", "label": "Orders", "value": 3,
      "trend": {"@path": "/feeds/orders/data/trend"}},
     TREND_NO_FEED.format(tile='"Orders" (count)', key="orders"))])
def test_a_trend_from_another_feed_or_a_shape_without_one_is_refused(stat, sentence):
    assert _refusal(stat) == sentence


# ── charts of a telemetry feed (PRD-308) ─────────────────────────────────────

TELEMETRY = {"kind": "datasource", "connection_id": "11111111-1111-1111-1111-111111111111", "engine": "prometheus",
             "query": "sum by (service) (rate(http_requests_total[5m]))"}
LIVE_FEEDS = FEEDS + (checked_feed("requests", {"source": TELEMETRY, "shape": {"kind": "series"}}),)


def _live_chart(kind, *names):
    series = [{"label": name, "points": {"@path": f"/feeds/requests/data/{name}"}} for name in names]
    return {"id": "chart", "component": "Chart", "label": "Sales", "kind": kind, "series": series}


@pytest.mark.parametrize("kind", ["bar-stacked", "area-stacked", "bar-line", "radar"])
def test_each_series_of_a_telemetry_feed_is_points_for_a_new_kind(kind):
    check_chart_fits([_live_chart(kind, "series/0/points", "series/1/points")], LIVE_FEEDS)


def test_one_telemetry_series_is_points_for_a_kind_that_takes_one():
    check_chart_fits([_live_chart("bar-horizontal", "series/0/points")], LIVE_FEEDS)


@pytest.mark.parametrize("name", ["points", "series", "rows"])
def test_a_telemetry_chart_bound_where_its_feed_keeps_no_points_is_told_where_they_are(name):
    with pytest.raises(PageProblem) as refused:
        check_chart_fits([_live_chart("pie", name)], LIVE_FEEDS)

    assert refused.value.message == NOT_TELEMETRY_POINTS.format(tile=TILE, n=1, path=f'"/feeds/requests/data/{name}"')


def test_only_a_telemetry_feed_keeps_its_points_by_series():
    assert _refusal(_chart("pie", "by_product", name="series/0/points")) == NOT_POINTS.format(
        tile=TILE, n=1, path='"/feeds/by_product/data/series/0/points"')


@pytest.mark.parametrize("shape", [SHAPES["customers"], SHAPES["tickets"], SHAPES["orders"]])
def test_a_telemetry_query_never_answers_pairs_a_grid_or_a_trend(shape):
    with pytest.raises(FeedRefused) as refused:
        checked_feed("requests", {"source": TELEMETRY, "shape": shape})

    assert refused.value.message == BAD_DS_SHAPE.format(key="requests")


# ── a first kind on a telemetry feed (15 Dec 2026) ───────────────────────────

LOGS = {"kind": "datasource", "connection_id": "11111111-1111-1111-1111-111111111111", "engine": "loki",
        "query": "{app=\"shop\"} |= \"error\""}
FIRST_FEEDS = LIVE_FEEDS + (checked_feed("logs", {"source": LOGS, "shape": {"kind": "table"}}),
                            checked_feed("errors", {"source": TELEMETRY, "shape": {"kind": "value"}}),
                            checked_feed("log_lines", {"source": LOGS, "shape": {"kind": "series"}}))


def _first_refusal(chart):
    with pytest.raises(PageProblem) as refused:
        check_chart_fits([chart], FIRST_FEEDS)
    assert refused.value.status == 422
    return refused.value.message


@pytest.mark.parametrize("kind", FIRST_KINDS)
def test_a_first_kind_binds_each_telemetry_series_where_it_is(kind):
    check_chart_fits([_live_chart(kind, "series/0/points", "series/1/points")], FIRST_FEEDS)


@pytest.mark.parametrize("kind", FIRST_KINDS)
@pytest.mark.parametrize("name", ["points", "series", "rows"])
def test_a_first_kind_bound_where_a_telemetry_feed_keeps_no_points_is_told_where_they_are(kind, name):
    assert _first_refusal(_live_chart(kind, "series/0/points", name)) == NOT_TELEMETRY_POINTS.format(
        tile=TILE, n=2, path=f'"/feeds/requests/data/{name}"')


@pytest.mark.parametrize("kind", FIRST_KINDS)
@pytest.mark.parametrize("key, shape", [("logs", "table"), ("errors", "value")])
def test_a_first_kind_on_a_telemetry_feed_that_is_not_a_series_is_refused_naming_its_shape(kind, key, shape):
    rule = rule_of(kind)
    chart = {**_chart(kind), "series": [{"label": key, "points": {"@path": f"/feeds/{key}/data/series/0/points"}}]}

    assert _first_refusal(chart) == WRONG_SHAPE.format(tile=TILE, said=rule.said, verb=agreeing(rule, "reads"), n=1,
                                                       key=key, shape=shape, needs="a series shape")


@pytest.mark.parametrize("kind", FIRST_KINDS)
def test_a_first_kind_is_still_never_refused_on_any_other_feed_a_literal_or_an_unknown_key(kind):
    written = {"label": "written", "points": [{"x": "Mon", "y": 1}]}
    unknown = {"label": "nowhere", "points": {"@path": "/feeds/nowhere/data/points"}}
    chart = {**_chart(kind, "orders_day", "customers", name="rows"), "series": [
        *_series("orders_day", "customers", name="rows"), written, unknown]}

    check_chart_fits([chart], FIRST_FEEDS)


@pytest.mark.parametrize("kind", [*FIRST_KINDS, "bar-horizontal", "radar"])
def test_a_chart_on_a_log_query_with_a_series_shape_is_refused(kind):
    chart = {**_chart(kind), "series": [{"label": "lines", "points": {"@path": "/feeds/log_lines/data/series/0/points"}}]}

    assert _first_refusal(chart) == LOG_QUERY_NOT_SERIES.format(key="log_lines")
    assert "table shape" in LOG_QUERY_NOT_SERIES and "count_over_time" in LOG_QUERY_NOT_SERIES


# ── a near-miss path on a telemetry feed (15 Dec 2026, follow-up) ────────────

NEAR_MISSES = ["/feeds/requests/data/series/0/pointz", "/feeds/requests/data/a/b", "/feeds/requests/points",
               "/feeds/requests/data/series/007/points", "/feeds/requests"]


def _bound_chart(kind, path):
    return {**_chart(kind), "series": [{"label": "requests", "points": {"@path": path}}]}


@pytest.mark.parametrize("kind", [*FIRST_KINDS, "bar-horizontal", "radar"])
@pytest.mark.parametrize("path", NEAR_MISSES)
def test_a_near_miss_path_on_a_telemetry_feed_is_told_where_its_points_are(kind, path):
    assert _first_refusal(_bound_chart(kind, path)) == NOT_TELEMETRY_POINTS.format(tile=TILE, n=1, path=f'"{path}"')


@pytest.mark.parametrize("kind", FIRST_KINDS)
@pytest.mark.parametrize("path", ["/feeds/orders_day/data/a/b", "/feeds/orders_day/points",
                                  "/feeds/nowhere/data/series/0/pointz", "/feeds/nowhere/data/a/b"])
def test_a_first_kind_with_a_near_miss_path_on_any_other_feed_or_an_unknown_key_is_still_never_refused(kind, path):
    check_chart_fits([_bound_chart(kind, path)], FIRST_FEEDS)


@pytest.mark.parametrize("n", ["0", "1", "10", "23"])
def test_a_series_number_without_a_leading_zero_is_points(n):
    check_chart_fits([_bound_chart("line", f"/feeds/requests/data/series/{n}/points")], FIRST_FEEDS)


def test_bound_feed_and_own_feed_keep_their_answers_for_a_near_miss_path():
    near = "/feeds/requests/data/series/0/pointz"
    assert bound_feed({"@path": near}) == (near, "", "")
    assert bound_feed({"@path": "/feeds/requests/data/series/0/points"}) == (
        "/feeds/requests/data/series/0/points", "requests", "series/0/points")
    assert own_feed({"value": {"@path": near}}) is None
    assert own_feed({"value": {"@path": "/feeds/requests/data/value"}}) == "requests"


@pytest.mark.parametrize("path, key", [
    ("/feeds/requests/data/series/0/pointz", "requests"), ("/feeds/requests", "requests"), ("/feeds/requests/", "requests"),
    ("/feeds/Requests/data/points", ""), ("/feed/requests/data/points", ""), ("feeds/requests/data/points", "")])
def test_path_feed_reads_the_key_after_feeds_whatever_follows_it(path, key):
    assert path_feed(path) == key


@pytest.mark.parametrize("query", ["({app=\"shop\"})", "( {app=\"shop\"} |= \"error\" )"])
def test_a_chart_on_a_log_query_in_brackets_with_a_series_shape_is_refused(query):
    feeds = FIRST_FEEDS + (checked_feed("bracketed", {"source": {**LOGS, "query": query}, "shape": {"kind": "series"}}),)
    chart = _bound_chart("line", "/feeds/bracketed/data/series/0/points")

    with pytest.raises(PageProblem) as refused:
        check_chart_fits([chart], feeds)
    assert refused.value.message == LOG_QUERY_NOT_SERIES.format(key="bracketed")
