"""PRD-300 more chart kinds (14 Dec 2026): Auto's change tool switches a chart's kind, draws a target as a ring and
shows a figure's trend line, by the page's rules (``services/dashboards/chart_edits.py``). Pure, no database.

* A switch keeps the chart's data: points switch among the points kinds whose series range holds the chart's count;
  pairs stay a scatter; a grid is a heatmap or a one-series stacked chart. The family comes from the feed each
  series binds to, else from the chart's own kind.
* ``ring`` is a Progress's alone: on writes ``ring: true``, off leaves it out.
* ``trend`` is a Stat's alone: on binds to its own feed's trend (its ``feed``, else the feed its ``value`` reads),
  which that feed's shape must have, as the save's check reads it; off is always allowed and leaves it out.
* Each refusal names the tile and says the server's sentence; the document given never changes.
"""
from __future__ import annotations

import copy

import pytest

from services.a2ui_pages.catalogue import CATALOG_ID
from services.a2ui_pages.chart_kinds import rule_of
from services.dashboards.change import (
    BAR_SAID, NOT_FOR_THIS_TILE, RING_SAID, TREND_HIDDEN, TREND_SHOWN, Change, apply_change, change_of, tile_words,
)
from services.dashboards.chart_edits import (
    KIND_KEEPS_GRID, KIND_KEEPS_PAIRS, KIND_NEEDS_GRID, KIND_NEEDS_PAIRS, NOT_A_FIGURE_TREND, NOT_A_PROGRESS_RING,
    TREND_NEEDS_DATES, chart_data_of, kind_series, set_chart_kind, set_progress_ring, set_stat_trend,
)
from services.dashboards.chart_fit import check_chart_fits
from services.dashboards.feeds.definition import checked_feeds
from services.module_host.module_pages import PageProblem

SOURCE = {"kind": "automatos", "read": "board.stats"}
FEEDS = {
    "orders_day": {"source": SOURCE, "shape": {"kind": "series", "rows": "/orders",
                                               "x": {"field": "/at", "bucket": "day"}, "y": {"agg": "count"}}},
    "customers": {"source": SOURCE, "shape": {"kind": "pairs", "rows": "/customers", "x": {"field": "/orders"},
                                              "y": {"field": "/spent"}}},
    "tickets": {"source": SOURCE, "shape": {"kind": "grid", "rows": "/tickets", "x": {"field": "/at", "bucket": "day"},
                                            "group": {"field": "/status"}, "y": {"agg": "count"}}},
    "orders": {"source": SOURCE, "shape": {"kind": "count", "rows": "/orders",
                                           "trend": {"field": "/at", "bucket": "week"}}},
    "orders_flat": {"source": SOURCE, "shape": {"kind": "count", "rows": "/orders"}},
}


def _bound(*keys):
    return [{"label": key, "points": {"@path": f"/feeds/{key}/data/points"}} for key in keys]


def _chart(part_id, kind, series):
    return {"id": part_id, "component": "Chart", "label": part_id.capitalize(), "kind": kind, "series": series}


PARTS = [
    _chart("trend_two", "bar", _bound("orders_day", "orders_day")),
    _chart("daily", "line", _bound("orders_day")),
    _chart("spend", "scatter", _bound("customers")),
    _chart("load", "heatmap", _bound("tickets")),
    _chart("written", "heatmap", [{"label": "Load", "points": [{"x": "Mon", "group": "open", "y": 2}]}]),
    _chart("undeclared", "bar-stacked", _bound("gone")),
    {"id": "count", "component": "Stat", "label": "Orders", "feed": "orders",
     "value": {"@path": "/feeds/orders/data/value"}},
    {"id": "flat", "component": "Stat", "label": "Flat", "feed": "orders_flat",
     "value": {"@path": "/feeds/orders_flat/data/value"}},
    {"id": "goal", "component": "Progress", "label": "Goal", "value": 3, "of": 10},
    {"id": "unnamed", "component": "Stat", "label": "Unnamed", "value": {"@path": "/feeds/orders/data/value"}},
]


def _document():
    components = [{"id": "root", "component": "Stack", "children": [part["id"] for part in PARTS]}, *PARTS]
    create = {"surfaceId": "x", "catalogId": CATALOG_ID, "components": copy.deepcopy(components),
              "metadata": {"extensions": {"app_automatos_feeds": copy.deepcopy(FEEDS)}}}
    return {"version": "1.0", "createSurface": create}


@pytest.fixture
def page():
    return _document()


def _part(document, part_id):
    return next(part for part in document["createSurface"]["components"] if part["id"] == part_id)


# ── a switch of kind keeps the chart's data ───────────────────────────────────

@pytest.mark.parametrize("part_id, data", [
    ("trend_two", "points"), ("daily", "points"), ("spend", "pairs"), ("load", "grid"), ("written", "grid"),
    ("undeclared", "grid")])
def test_the_data_family_comes_from_the_bound_feed_else_the_charts_own_kind(page, part_id, data):
    assert chart_data_of(_part(page, part_id), FEEDS) == data


@pytest.mark.parametrize("part_id, kind", [
    ("trend_two", "bar-stacked"), ("trend_two", "bar-line"), ("trend_two", "area-stacked"), ("trend_two", "radar"),
    ("daily", "pie"), ("daily", "funnel"), ("daily", "bar-horizontal"), ("daily", "parts"),
    ("load", "bar-stacked"), ("load", "area-stacked"), ("written", "bar-stacked"), ("spend", "scatter")])
def test_a_switch_that_keeps_the_data_changes_only_the_kind(page, part_id, kind):
    given = copy.deepcopy(page)

    edited = set_chart_kind(page, part_id, kind)

    assert edited.refused is None and page == given
    assert _part(edited.document, part_id) == {**_part(page, part_id), "kind": kind}


@pytest.mark.parametrize("part_id, kind, sentence", [
    ("trend_two", "pie", kind_series(rule_of("pie"), 2)),
    ("daily", "scatter", KIND_NEEDS_PAIRS),
    ("daily", "heatmap", KIND_NEEDS_GRID),
    ("spend", "bar", KIND_KEEPS_PAIRS),
    ("load", "line", KIND_KEEPS_GRID),
    ("load", "pie", KIND_KEEPS_GRID),
    ("written", "bar", KIND_KEEPS_GRID)])
def test_a_switch_that_would_lose_the_data_is_refused_with_its_sentence(page, part_id, kind, sentence):
    edited = set_chart_kind(page, part_id, kind)

    assert edited.refused == sentence and edited.document == page


def test_the_series_sentence_says_the_kinds_range():
    assert kind_series(rule_of("pie"), 2) == ("A pie takes one series, and this chart has 2: keep one series, or "
                                              "choose bars, lines or an area.")
    assert kind_series(rule_of("radar"), 4).startswith("A radar takes 1 to 3 series, and this chart has 4")
    assert kind_series(rule_of("bar"), 6).startswith("Bars take 1 to 5 series, and this chart has 6")
    assert kind_series(rule_of("bar-stacked"), 6).startswith("Stacked bars take 2 to 5 series")


def test_the_change_tool_refuses_a_switch_naming_the_tile(page):
    with pytest.raises(PageProblem) as refused:
        apply_change(page, "spend", change_of({"kind": "bar"}))

    assert refused.value.message == NOT_FOR_THIS_TILE.format(tile=tile_words(_part(page, "spend")),
                                                             component="Chart", sentence=KIND_KEEPS_PAIRS)


# ── a target drawn as a ring ──────────────────────────────────────────────────

def test_ring_on_writes_true_and_off_leaves_it_out(page):
    on = apply_change(page, "goal", change_of({"ring": "true"}))
    off = apply_change(on.document, "goal", change_of({"ring": False}))

    assert _part(on.document, "goal")["ring"] is True and on.said == (RING_SAID,)
    assert "ring" not in _part(off.document, "goal") and off.said == (BAR_SAID,)
    assert "ring" not in _part(page, "goal")


def test_ring_is_a_progress_alone(page):
    assert set_progress_ring(page, "count", True).refused == NOT_A_PROGRESS_RING
    with pytest.raises(PageProblem) as refused:
        apply_change(page, "daily", Change(ring=True))
    assert refused.value.message.endswith(NOT_A_PROGRESS_RING)


# ── a figure's trend line ─────────────────────────────────────────────────────

def test_trend_on_binds_to_the_figures_own_feed_and_off_leaves_it_out(page):
    on = apply_change(page, "count", change_of({"trend": True}))
    off = apply_change(on.document, "count", change_of({"trend": "no"}))

    assert _part(on.document, "count")["trend"] == {"@path": "/feeds/orders/data/trend"}
    assert on.said == (TREND_SHOWN,) and off.said == (TREND_HIDDEN,)
    assert "trend" not in _part(off.document, "count") and "trend" not in _part(page, "count")


def test_a_figure_with_no_feed_property_takes_the_trend_of_the_feed_its_value_reads(page):
    applied = apply_change(page, "unnamed", change_of({"trend": True}))

    stat = _part(applied.document, "unnamed")
    assert stat["trend"] == {"@path": "/feeds/orders/data/trend"} and "feed" not in stat
    check_chart_fits([stat], checked_feeds(FEEDS))          # the save's check takes the same own feed


def test_trend_needs_its_own_feed_to_have_one_and_is_a_stats_alone(page):
    assert set_stat_trend(page, "flat", True).refused == TREND_NEEDS_DATES
    assert set_stat_trend(page, "flat", False).refused is None
    assert set_stat_trend(page, "goal", True).refused == NOT_A_FIGURE_TREND
    assert set_stat_trend(page, "daily", False).refused == NOT_A_FIGURE_TREND


def test_ring_and_trend_read_true_or_false_from_flat_parameters():
    assert change_of({"ring": "yes", "trend": "false"}) == Change(ring=True, trend=False)
    with pytest.raises(PageProblem):
        change_of({"ring": "sometimes"})
