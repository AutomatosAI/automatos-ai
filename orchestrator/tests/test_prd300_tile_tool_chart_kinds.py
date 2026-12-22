"""PRD-300 more chart kinds (14 Dec 2026): Auto's one-tile tool lays out the new kinds and options
(``services/dashboards/one_tile.py``). Pure, no database.

* A series shape is drawn as any kind of one series of points (bar when kind is left out); a pairs shape as a
  scatter; a grid shape as a heatmap (when left out), stacked bars or stacked areas.
* A kind that compares two or more series needs more than one feed, so one tile refuses it; a kind of another
  shape's is refused naming the kinds the shape takes.
* A figure whose shape has a trend binds its trend line to its own feed; a figure with a target draws a ring when
  asked, and ring without a target is refused.
* Every tile laid out passes the page check and the chart-to-feed fit check a draft runs.
* A telemetry feed (15 Dec 2026) is laid out from its shape's kind alone: a value as a figure (no fixed digits, never
  a change or a trend whatever its shape holds), a series as a line (area or bar) of its first series at
  .../data/series/0/points, a table as the known columns of its query (a log query's with presentation "log"), its
  limit held to the catalogue's; any other shape kind, any other chart kind, a log query with a series shape and an
  alert are refused with one sentence; its thresholds stay on the feed. The keys core names for its data are the
  adapters' own. A log query in brackets (``({app="shop"})``) is a log query; a metric query in brackets is not. An
  answer keeps at most twenty series, the cut the browser's ``TELEMETRY_SERIES_MOST`` mirrors.
"""
from __future__ import annotations

import copy
import dataclasses

import pytest

from services.a2ui_pages.catalogue import DASHBOARD, TABLE_LIMIT_MAX
from services.a2ui_pages.document import checked_page, components_of
from services.dashboards import one_tile, one_tile_telemetry
from services.dashboards.chart_fit import check_chart_fits
from services.dashboards.draft import DRAFT_SURFACE_ID
from services.dashboards.feeds.definition import checked_feeds
from services.dashboards.telemetry import adapters
from services.dashboards.telemetry.shaped import (
    LOG_COLUMNS, LOG_QUERY_NOT_SERIES, METRIC_COLUMNS, TELEMETRY_CHART_KINDS, TELEMETRY_DATA_KEYS, is_log_query,
)
from services.module_host.module_pages import PageProblem

LABEL, KEY = "Orders this week", "orders_this_week"
SOURCE = {"kind": "tool", "app": "SHOP", "action": "SHOP_LIST_ORDERS"}
COUNT = {"kind": "count", "rows": "/orders"}
TRENDED = {**COUNT, "trend": {"field": "/created_at", "bucket": "day"}}
SERIES = {"kind": "series", "rows": "/orders", "x": {"field": "/product"}, "y": {"agg": "count"}}
PAIRS = {"kind": "pairs", "rows": "/customers", "x": {"field": "/orders"}, "y": {"field": "/spent"},
         "label": "/name"}
GRID = {"kind": "grid", "rows": "/orders", "x": {"field": "/created_at", "bucket": "weekday"},
        "group": {"field": "/status"}, "y": {"agg": "count"}}
TOP = {"kind": "top", "rows": "/orders", "by": "/product", "y": {"agg": "count"}, "limit": 5}


def _params(shape, **extra):
    return {"label": LABEL, "feed": {"source": copy.deepcopy(SOURCE), "shape": copy.deepcopy(shape)}, **extra}


def _bound(name):
    return {"@path": f"/feeds/{KEY}/data/{name}"}


def _laid_out(shape, **extra):
    """The one tile for ``shape``, through the page check and the fit check a draft runs."""
    document = one_tile.one_tile_document(one_tile.tile_of(_params(shape, **extra)))
    page = checked_page(document, kind=DASHBOARD, surface_id=DRAFT_SURFACE_ID)
    components = components_of(page.document)
    check_chart_fits(components, checked_feeds(page.feeds))
    return next(part for part in components if part["id"] != "root")


def _refusal(shape, **extra):
    with pytest.raises(PageProblem) as refused:
        one_tile.tile_of(_params(shape, **extra))
    assert refused.value.status == 422
    return refused.value.message


def test_the_kinds_each_shape_takes_the_default_first():
    assert one_tile.KINDS_FOR_SHAPE == {
        "series": ("bar", "line", "area", "parts", "bar-horizontal", "pie", "donut", "treemap", "funnel", "radar"),
        "pairs": ("scatter",),
        "grid": ("heatmap", "bar-stacked", "area-stacked"),
    }


@pytest.mark.parametrize("kind", one_tile.KINDS_FOR_SHAPE["series"])
def test_a_series_shape_is_drawn_as_any_kind_of_one_series(kind):
    tile = _laid_out(SERIES, kind=kind)

    assert (tile["component"], tile["kind"]) == ("Chart", kind)
    assert tile["series"] == [{"label": LABEL, "points": _bound("points")}]


@pytest.mark.parametrize("shape, kind, drawn", [
    (PAIRS, None, "scatter"), (PAIRS, "scatter", "scatter"), (GRID, None, "heatmap"),
    (GRID, "bar-stacked", "bar-stacked"), (GRID, "area-stacked", "area-stacked")])
def test_a_pairs_shape_is_a_scatter_and_a_grid_shape_a_heatmap_or_a_stacked_chart(shape, kind, drawn):
    tile = _laid_out(shape, **({"kind": kind} if kind else {}))

    assert (tile["component"], tile["kind"], tile["series"]) == (
        "Chart", drawn, [{"label": LABEL, "points": _bound("points")}])


@pytest.mark.parametrize("kind", ["bar-line", "bar-stacked", "area-stacked"])
def test_a_kind_that_compares_series_is_refused_from_one_series_shape(kind):
    assert _refusal(SERIES, kind=kind) == one_tile.KIND_NEEDS_SERIES.format(kind=kind)


@pytest.mark.parametrize("shape, name, kind", [
    (SERIES, "series", "scatter"), (SERIES, "series", "heatmap"), (PAIRS, "pairs", "bar"),
    (GRID, "grid", "pie"), (GRID, "grid", "line")])
def test_a_kind_of_another_shape_is_refused_naming_what_the_shape_takes(shape, name, kind):
    kinds = one_tile.KINDS_FOR_SHAPE[name]

    assert _refusal(shape, kind=kind) == one_tile.KIND_NOT_FOR_SHAPE.format(
        kind=kind, shape=name, kinds=", ".join(kinds), default=kinds[0])


def test_kind_on_a_shape_not_drawn_as_a_chart_is_refused():
    assert _refusal(TOP, kind="bar") == one_tile.KIND_NOT_A_SERIES
    assert _refusal(COUNT, kind="pie") == one_tile.KIND_NOT_A_SERIES
    assert _refusal(SERIES, kind="spiral") == one_tile.BAD_KIND


def test_a_figure_whose_shape_has_a_trend_binds_its_trend_line_to_its_own_feed():
    tile = _laid_out(TRENDED)

    assert (tile["component"], tile["trend"], tile["feed"]) == ("Stat", _bound("trend"), KEY)
    assert "trend" not in _laid_out(COUNT)


@pytest.mark.parametrize("ring", [True, "yes", " TRUE "])
def test_a_figure_with_a_target_draws_a_ring_when_asked(ring):
    tile = _laid_out(COUNT, target=100, ring=ring)

    assert (tile["component"], tile["of"], tile["ring"]) == ("Progress", 100, True)


@pytest.mark.parametrize("ring", [None, False, "no", "false"])
def test_a_target_without_ring_is_a_bar(ring):
    extra = {} if ring is None else {"ring": ring}

    assert "ring" not in _laid_out(COUNT, target=100, **extra)


def test_ring_needs_a_target_and_is_true_or_false():
    assert _refusal(COUNT, ring=True) == one_tile.RING_NEEDS_TARGET
    assert _refusal(COUNT, target=100, ring="round") == one_tile.BAD_RING
    assert _refusal(COUNT, target=100, ring=1) == one_tile.BAD_RING


# ── a telemetry feed (15 Dec 2026) ───────────────────────────────────────────

PROMETHEUS = {"kind": "datasource", "connection_id": "11111111-1111-1111-1111-111111111111", "engine": "prometheus",
              "query": "sum(rate(http_requests_total[5m]))"}
LOKI_LOGS = {**PROMETHEUS, "engine": "loki", "query": "{app=\"shop\"} |= \"error\""}
LOKI_METRIC = {**PROMETHEUS, "engine": "loki", "query": "sum(count_over_time({app=\"shop\"}[5m]))"}
THRESHOLDS = {"warn": 50.0, "critical": 80.0}


def _live(shape, source=PROMETHEUS, feed_extra=None, **extra):
    feed = {"source": copy.deepcopy(source), "shape": copy.deepcopy(shape), **(feed_extra or {})}
    return {"label": LABEL, "feed": feed, **extra}


def _live_laid_out(shape, source=PROMETHEUS, **extra):
    document = one_tile.one_tile_document(one_tile.tile_of(_live(shape, source, **extra)))
    page = checked_page(document, kind=DASHBOARD, surface_id=DRAFT_SURFACE_ID)
    components = components_of(page.document)
    check_chart_fits(components, checked_feeds(page.feeds))
    return next(part for part in components if part["id"] != "root"), document


def _live_refusal(shape, source=PROMETHEUS, **extra):
    with pytest.raises(PageProblem) as refused:
        one_tile.tile_of(_live(shape, source, **extra))
    assert refused.value.status == 422
    return refused.value.message


def test_a_telemetry_value_is_a_figure_with_no_change_or_trend():
    # Its format has no digits since the fix round of 15 Dec 2026 (0.03 errors a second showed as 0 with digits 0).
    tile, _ = _live_laid_out({"kind": "value"})

    assert tile == {"id": KEY, "component": "Stat", "label": LABEL, "value": _bound("value"),
                    "format": {"style": "number"}, "feed": KEY}
    progress, _ = _live_laid_out({"kind": "value"}, target=100, ring=True)
    assert (progress["component"], progress["format"], progress["ring"]) == ("Progress", {"style": "number"}, True)


def test_a_telemetry_figure_in_money_keeps_the_currency_format_and_other_figures_keep_theirs():
    money, _ = _live_laid_out({"kind": "value"}, currency="EUR")

    assert money["format"] == {"style": "currency", "currency": "EUR", "digits": 2}
    assert _laid_out(COUNT)["format"] == {"style": "number", "digits": 0}
    assert _laid_out(COUNT, target=100)["format"] == {"style": "number", "digits": 0}


def test_a_telemetry_figure_never_shows_a_change_or_a_trend_whatever_its_shape_holds():
    asked = one_tile.tile_of(_live({"kind": "value"}))
    held = dataclasses.replace(asked.feed, shape={**asked.feed.shape, "compare": {"field": "/at", "bucket": "week"},
                                                 "trend": {"field": "/at", "bucket": "day"}})

    tile = one_tile.one_tile(dataclasses.replace(asked, feed=held))

    assert "change" not in tile and "trend" not in tile and tile["component"] == "Stat"


def test_a_log_query_with_a_series_shape_is_refused_and_its_value_allowed():
    assert _live_refusal({"kind": "series"}, LOKI_LOGS) == LOG_QUERY_NOT_SERIES.format(key=KEY)
    assert _live_laid_out({"kind": "value"}, LOKI_LOGS)[0]["component"] == "Stat"
    assert _live_laid_out({"kind": "series"}, LOKI_METRIC)[0]["component"] == "Chart"


BRACKETED_LOGS = ["({app=\"shop\"})", "( {app=\"shop\"} |= \"error\" )", "((\n {app=\"shop\"}))"]
BRACKETED_METRICS = ["(sum(rate({app=\"shop\"}[5m])))", "sum(count_over_time({app=\"shop\"}[5m]))"]


@pytest.mark.parametrize("query", BRACKETED_LOGS)
def test_a_log_query_in_brackets_is_a_log_query(query):
    source = {**LOKI_LOGS, "query": query}

    assert _live_refusal({"kind": "series"}, source) == LOG_QUERY_NOT_SERIES.format(key=KEY)
    tile, _ = _live_laid_out({"kind": "table"}, source)
    assert [column["key"] for column in tile["columns"]] == list(LOG_COLUMNS) and tile["presentation"] == "log"
    assert is_log_query(source)


@pytest.mark.parametrize("query", BRACKETED_METRICS)
def test_a_metric_query_in_brackets_is_still_a_metric_query(query):
    source = {**LOKI_METRIC, "query": query}

    assert _live_laid_out({"kind": "series"}, source)[0]["component"] == "Chart"
    tile, _ = _live_laid_out({"kind": "table"}, source)
    assert [column["key"] for column in tile["columns"]] == list(METRIC_COLUMNS) and "presentation" not in tile
    assert not is_log_query(source)


@pytest.mark.parametrize("kind, drawn", [(None, "line"), ("line", "line"), ("area", "area"), ("bar", "bar")])
def test_a_telemetry_series_is_a_chart_of_its_first_series(kind, drawn):
    tile, _ = _live_laid_out({"kind": "series"}, **({"kind": kind} if kind else {}))

    assert (tile["component"], tile["kind"]) == ("Chart", drawn)
    assert tile["series"] == [{"label": LABEL, "points": _bound("series/0/points")}]
    assert TELEMETRY_CHART_KINDS[0] == "line"


def test_a_telemetry_series_written_as_a_full_shape_is_still_its_first_series():
    tile, _ = _live_laid_out(SERIES)

    assert tile["series"] == [{"label": LABEL, "points": _bound("series/0/points")}]


@pytest.mark.parametrize("kind", ["pie", "donut", "parts", "treemap", "funnel", "radar", "bar-horizontal",
                                  "scatter", "heatmap", "bar-stacked"])
def test_a_kind_a_time_on_x_does_not_fit_is_refused_with_one_sentence(kind):
    assert _live_refusal({"kind": "series"}, kind=kind) == one_tile_telemetry.KIND_NOT_FOR_TELEMETRY.format(
        kind=kind, kinds="line, area or bar", default="line")


def test_a_log_query_is_a_log_table_of_its_known_columns():
    tile, _ = _live_laid_out({"kind": "table"}, LOKI_LOGS)

    assert tile == {"id": KEY, "component": "Table", "label": LABEL, "columns": [
        {"key": "timestamp", "label": "Timestamp", "format": {"style": "datetime"}},
        {"key": "level", "label": "Level"}, {"key": "app", "label": "App"}, {"key": "message", "label": "Message"}],
        "rows": _bound("rows"), "limit": adapters.DEFAULT_LOG_LIMIT, "presentation": "log", "feed": KEY}


@pytest.mark.parametrize("source", [PROMETHEUS, LOKI_METRIC], ids=["promql", "logql_metric"])
def test_any_other_query_is_a_table_of_metric_label_and_value(source):
    tile, _ = _live_laid_out({"kind": "table"}, source)

    assert [column["key"] for column in tile["columns"]] == list(METRIC_COLUMNS)
    assert "presentation" not in tile and all("format" not in column for column in tile["columns"])


def test_a_tables_columns_and_limit_come_from_the_query_never_the_shape():
    shape = {"kind": "table", "rows": "/x", "limit": 3, "columns": [{"key": "secret", "field": "/secret"}]}
    tile, _ = _live_laid_out(shape, {**LOKI_LOGS, "limit": 120})

    assert [column["key"] for column in tile["columns"]] == list(LOG_COLUMNS)
    assert tile["limit"] == TABLE_LIMIT_MAX
    assert _live_laid_out({"kind": "table"}, {**LOKI_LOGS, "limit": 7})[0]["limit"] == 7


@pytest.mark.parametrize("shape", [COUNT, TOP, {"kind": "sum", "rows": "/x", "field": "/y"}])
def test_any_other_shape_kind_on_a_telemetry_feed_is_refused_naming_the_three(shape):
    message = _live_refusal(shape)

    assert message == one_tile_telemetry.NOT_A_TELEMETRY_SHAPE.format(
        shapes=one_tile_telemetry.SHAPES_SAID, kind=f'"{shape["kind"]}"')
    assert all(f'{{"kind": "{kind}"}}' in message for kind in ("value", "series", "table"))


def test_an_alert_is_refused_in_the_chat_and_thresholds_stay_on_the_feed():
    alert = {"op": "gt", "value": 80, "for_seconds": 60}
    assert _live_refusal({"kind": "series"}, feed_extra={"alert": alert}) == one_tile_telemetry.ALERT_NOT_IN_THE_CHAT

    _, document = _live_laid_out({"kind": "series"}, feed_extra={"thresholds": THRESHOLDS})
    assert document["createSurface"]["metadata"]["extensions"]["app_automatos_feeds"][KEY]["thresholds"] == THRESHOLDS


def test_the_keys_core_names_for_telemetry_data_are_the_adapters_own():
    payload = {"data": {"result": [{"metric": {"__name__": "up", "service": "checkout"}, "value": [1, "1"],
                                    "values": [[1, "1"]]}]}}
    logs = {"data": {"resultType": "streams", "result": [{"stream": {"app": "shop"}, "values": [["1", "line"]]}]}}
    two = {"data": {"result": payload["data"]["result"] * 2}}       # a value of two series keeps both values
    written = set()
    for data in (adapters._shape_prometheus_instant(payload, "table", "tenant"),
                 adapters._shape_prometheus_instant(payload, "value", "tenant"),
                 adapters._shape_prometheus_instant(two, "value", "tenant"),
                 adapters._shape_prometheus_range(payload, "tenant"),
                 adapters._shape_loki_payload(logs, "table", "tenant", 10)):
        written |= set(data)
        for row in data.get("rows", []):
            written |= set(row)
        for series in data.get("series", []):
            written |= set(series) | {key for point in series["points"] for key in point}
    assert written == set(TELEMETRY_DATA_KEYS)


# The most series the server keeps of a telemetry answer. The browser's ``TELEMETRY_SERIES_MOST`` in
# frontend/components/dashboards/tiles/chart-notes.ts mirrors it to say "Showing 1 of 20 or more series".
SERIES_KEPT = 20


def test_a_telemetry_answer_keeps_at_most_twenty_series_as_the_browser_says():
    """Fifty series shaped by the adapter, a Prometheus range and a Loki metric query alike, give twenty. The browser's
    ``TELEMETRY_SERIES_MOST`` (frontend/components/dashboards/tiles/chart-notes.ts) mirrors this cut, so changing it
    here fails this test until both are changed."""
    result = [{"metric": {"__name__": "up", "service": f"route_{at}"}, "values": [[1, "1"], [2, "2"]]} for at in range(50)]
    payload = {"data": {"resultType": "matrix", "result": result}}

    assert len(adapters._shape_prometheus_range(payload, "tenant")["series"]) == SERIES_KEPT
    assert len(adapters._shape_loki_payload(payload, "series", "tenant", 10)["series"]) == SERIES_KEPT
