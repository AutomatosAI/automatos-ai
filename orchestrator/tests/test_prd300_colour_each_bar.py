"""PRD-300 (12 Dec 2026): "bars in different colours" has an answer. A Chart takes ``colourEachBar``.

The owner asked Auto for "a bar chart, in different colours", and a Chart had no colour setting: only the parts of a
whole took one colour each. Pinned here, pure, no database:

* a Chart takes an optional ``colourEachBar``, true or false, never a binding and never required, between ``feed``
  and ``width`` (the order the browser's catalogue holds, ``frontend/lib/a2ui/apis.ts``);
* a dashboard whose bar chart sets it passes core's check and A2UI's own library; a Chart without it passes as
  before (absent is off); a value that is not true or false, or a binding, is refused;
* the contract file names it, and the guide's components part says it in the Chart's line, in one short sentence
  that says it is honoured on a bar chart with one series and ignored on other kinds; no other component takes it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.tools.discovery.dashboard_guide_parts import part_lines
from services.a2ui_pages.catalogue import (
    BAR_KIND, COLOUR_EACH_BAR, DASHBOARD, catalog_document, component_named, describe_catalogue,
)
from services.a2ui_pages.document import checked_page
from services.a2ui_pages.errors import PageRefused
from services.a2ui_pages.library import check_with_library
from tests import helpers_prd300_a2ui as h

CONTRACT = Path(__file__).resolve().parents[1] / "contracts" / "a2ui-pages-catalogue.json"
CHART_ID = "by_day"


def _with_colour(value):
    document = h.dashboard()
    h.component(document, CHART_ID)[COLOUR_EACH_BAR] = value
    return document


def _chart_entry():
    return next(entry for entry in describe_catalogue()["components"] if entry["name"] == "Chart")


def test_a_chart_takes_an_optional_flag_that_never_binds_between_feed_and_width():
    names = [prop["name"] for prop in _chart_entry()["properties"]]
    prop = component_named("Chart").prop(COLOUR_EACH_BAR)

    assert COLOUR_EACH_BAR == "colourEachBar" and BAR_KIND == "bar"
    assert names == ["label", "kind", "series", "format", "feed", COLOUR_EACH_BAR, "width"]
    assert prop.required is False and prop.binds is False
    schema = catalog_document()["components"]["Chart"]
    assert schema["properties"][COLOUR_EACH_BAR]["type"] == "boolean" and COLOUR_EACH_BAR not in schema["required"]
    others = [entry["name"] for entry in describe_catalogue()["components"] if entry["name"] != "Chart"
              and any(prop["name"] == COLOUR_EACH_BAR for prop in entry["properties"])]
    assert others == []


@pytest.mark.parametrize("value", [True, False])
def test_a_bar_chart_that_sets_it_passes_cores_check_and_the_library(value):
    page = checked_page(_with_colour(value), kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)

    assert h.component(page.document, CHART_ID)[COLOUR_EACH_BAR] is value
    check_with_library(_with_colour(value))


def test_a_chart_without_it_passes_as_before():
    assert COLOUR_EACH_BAR not in h.component(h.dashboard(), CHART_ID)
    checked_page(h.dashboard(), kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)


@pytest.mark.parametrize("value", ["yes", 1, None, {"@path": "/feeds/orders_by_day/data/colour"}])
def test_anything_but_true_or_false_is_refused(value):
    with pytest.raises(PageRefused) as refused:
        checked_page(_with_colour(value), kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)

    assert CHART_ID in refused.value.message


def test_the_contract_file_names_it_where_the_catalogue_does():
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    chart = next(component for component in contract["components"] if component["name"] == "Chart")

    assert {"name": COLOUR_EACH_BAR, "required": False, "binds": False} in chart["properties"]


def test_the_components_part_says_it_in_the_charts_line_in_one_short_sentence():
    what = component_named("Chart").prop(COLOUR_EACH_BAR).what
    (line,) = [line for line in part_lines("components") if line.startswith("Chart: ")]

    assert f"{COLOUR_EACH_BAR} (optional): {what}" in line
    assert f"on a {BAR_KIND} chart with one series" in what and "ignored on other kinds" in what
    assert len(what) <= 200
