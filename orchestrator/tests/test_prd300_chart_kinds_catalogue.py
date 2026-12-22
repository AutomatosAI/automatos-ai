"""PRD-300 more chart kinds (14 Dec 2026): the catalogue's fifteen kinds, a point's group and label, a Stat's trend
and a Progress's ring, and the contract the browser reads. Pure, no database.

* The kinds are one closed word in the contract's order, the four a page could be before first and unchanged.
* ``orchestrator/contracts/a2ui-chart-kinds.json`` is ``chart_kinds.CHART_KIND_RULES``, the shapes each data takes,
  the keys of a point and the limits, word for word.
* A point may carry ``group`` and ``label``, never required; a Stat takes ``trend`` (it binds) after ``good``, and a
  Progress ``ring`` (true or false, never a binding) after ``unit``.
* Old documents stay valid: every one of the four kinds, with 1 to 5 series, and parts with 3, passes as before.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from services.a2ui_pages.catalogue import (
    CHART_KINDS, DASHBOARD, POINTS_MAX, RING, TREND, catalog_document, component_named, describe_catalogue,
)
from services.a2ui_pages.chart_kinds import (
    CHART_KIND_RULES, FIRST_KINDS, GRID_COLUMNS_MAX, GRID_GROUPS_MAX, PAIRS_MAX, POINT_KEYS, SHAPES_FOR_DATA,
    TREND_POINTS, TREND_POINTS_MAX, rule_of, series_words,
)
from services.a2ui_pages.document import PageRefused, checked_page
from services.a2ui_pages.library import check_with_library
from tests import helpers_prd300_a2ui as h

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
KINDS_CONTRACT = CONTRACTS / "a2ui-chart-kinds.json"
ORDER = ("bar", "line", "area", "parts", "bar-horizontal", "bar-stacked", "bar-line", "area-stacked", "pie", "donut",
         "treemap", "funnel", "radar", "scatter", "heatmap")


def _contract():
    return json.loads(KINDS_CONTRACT.read_text(encoding="utf-8"))


def _names(component):
    return [prop.name for prop in component_named(component).props]


def test_the_kinds_are_one_closed_word_in_the_contracts_order_the_first_four_unchanged():
    assert CHART_KINDS == ORDER and FIRST_KINDS == ("bar", "line", "area", "parts")
    assert catalog_document()["components"]["Chart"]["properties"]["kind"]["enum"] == list(ORDER)
    assert all(rule_of(kind) is not None for kind in ORDER) and rule_of("spiral") is None and rule_of(3) is None


def test_the_contract_file_is_the_table_the_shapes_the_point_and_the_limits():
    contract = _contract()

    assert set(contract) == {"kinds", "shapes", "point_keys", "limits"}
    assert contract["kinds"] == [{"name": rule.name, "series": [rule.least, rule.most], "data": rule.data,
                                  "or_grid": rule.or_grid, "one_scale": rule.one_scale} for rule in CHART_KIND_RULES]
    assert contract["shapes"] == {data: list(shapes) for data, shapes in SHAPES_FOR_DATA.items()}
    assert contract["point_keys"] == list(POINT_KEYS)
    assert contract["limits"] == {"trend_points": TREND_POINTS, "trend_points_max": TREND_POINTS_MAX,
                                  "pairs_max": PAIRS_MAX, "grid_columns_max": GRID_COLUMNS_MAX,
                                  "grid_groups_max": GRID_GROUPS_MAX}
    assert KINDS_CONTRACT.read_text(encoding="utf-8").endswith("}\n")


def test_a_pairs_shape_keeps_as_many_points_as_a_chart_takes():
    assert PAIRS_MAX == POINTS_MAX


@pytest.mark.parametrize("kind, words", [
    ("bar", "1 to 5 series"), ("pie", "one series"), ("radar", "1 to 3 series"),
    ("bar-stacked", "2 to 5 series, or one series whose points carry a group")])
def test_how_many_series_a_kind_takes_in_words(kind, words):
    assert series_words(rule_of(kind)) == words


def test_a_point_may_carry_a_group_and_a_label_never_required():
    point = catalog_document()["components"]["Chart"]["properties"]["series"]["items"]["properties"]["points"]
    written = point["oneOf"][0]["items"]

    assert list(written["properties"]) == ["x", "y", "group", "label"] and written["required"] == ["x", "y"]


def test_a_stat_takes_a_trend_that_binds_after_good_and_a_progress_a_ring_that_never_does():
    assert _names("Stat")[_names("Stat").index("good") + 1] == TREND
    assert _names("Progress")[_names("Progress").index("unit") + 1] == RING
    assert component_named("Stat").prop(TREND).binds and not component_named("Stat").prop(TREND).required
    assert not component_named("Progress").prop(RING).binds and not component_named("Progress").prop(RING).required
    pages = json.loads((CONTRACTS / "a2ui-pages-catalogue.json").read_text(encoding="utf-8"))
    by_name = {entry["name"]: entry for entry in pages["components"]}
    assert {"name": TREND, "required": False, "binds": True} in by_name["Stat"]["properties"]
    assert {"name": RING, "required": False, "binds": False} in by_name["Progress"]["properties"]


def test_the_words_name_every_kind_and_the_guides_charts_part():
    chart = next(entry for entry in describe_catalogue()["components"] if entry["name"] == "Chart")
    kind = next(prop for prop in chart["properties"] if prop["name"] == "kind")

    assert all(name in kind["what"] for name in ORDER) and "charts part" in kind["what"]
    assert "parts is a pie" not in json.dumps(describe_catalogue())


def _dashboard_with_chart(kind, series):
    document = h.dashboard()
    chart = h.component(document, "by_day")
    chart["kind"], chart["series"] = kind, series
    return document


def _series(count):
    bound = {"label": "Orders", "points": {"@path": "/feeds/orders_by_day/data/points"}}
    written = [{"label": f"Line {n}", "points": [{"x": "2026-12-01", "y": n}]} for n in range(count - 1)]
    return [bound, *written]


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("kind", FIRST_KINDS)
def test_an_old_document_of_each_first_kind_with_one_to_five_series_passes_as_before(kind, count):
    document = _dashboard_with_chart(kind, _series(count))
    given = copy.deepcopy(document)

    checked_page(document, kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)
    check_with_library(document)
    assert document == given


def test_an_old_parts_chart_with_three_series_passes():
    checked_page(_dashboard_with_chart("parts", _series(3)), kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)


def test_a_stat_with_a_written_trend_and_a_progress_drawn_as_a_ring_pass():
    document = h.dashboard()
    h.component(document, "revenue")[TREND] = [{"x": "2026-12-0" + str(day), "y": day * 10} for day in range(1, 8)]
    h.component(document, "goal")[RING] = True

    checked_page(document, kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)
    check_with_library(document)


@pytest.mark.parametrize("prop, component, value", [
    (RING, "goal", "yes"), (RING, "goal", {"@path": "/feeds/board/data/value"}),
    (TREND, "revenue", [{"x": "Mon"}]), (TREND, "revenue", [{"x": "Mon", "y": 1}] * (TREND_POINTS_MAX + 1))])
def test_a_ring_that_is_not_true_or_false_and_a_trend_off_its_form_are_refused(prop, component, value):
    document = h.dashboard()
    h.component(document, component)[prop] = value

    with pytest.raises(PageRefused) as refused:
        checked_page(document, kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)
    assert refused.value.code == "shape" and prop in refused.value.message
