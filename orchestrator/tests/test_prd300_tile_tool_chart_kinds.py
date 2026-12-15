"""PRD-300 more chart kinds (14 Dec 2026): Auto's one-tile tool lays out the new kinds and options
(``services/dashboards/one_tile.py``). Pure, no database.

* A series shape is drawn as any kind of one series of points (bar when kind is left out); a pairs shape as a
  scatter; a grid shape as a heatmap (when left out), stacked bars or stacked areas.
* A kind that compares two or more series needs more than one feed, so one tile refuses it; a kind of another
  shape's is refused naming the kinds the shape takes.
* A figure whose shape has a trend binds its trend line to its own feed; a figure with a target draws a ring when
  asked, and ring without a target is refused.
* Every tile laid out passes the page check and the chart-to-feed fit check a draft runs.
"""
from __future__ import annotations

import copy

import pytest

from services.a2ui_pages.catalogue import DASHBOARD
from services.a2ui_pages.document import checked_page, components_of
from services.dashboards import one_tile
from services.dashboards.chart_fit import check_chart_fits
from services.dashboards.draft import DRAFT_SURFACE_ID
from services.dashboards.feeds.definition import checked_feeds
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
