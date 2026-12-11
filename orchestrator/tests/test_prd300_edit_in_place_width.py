"""PRD-300, editing in place (D23, D26, the owner's answers of 11 Dec 2026): a part's ``width`` and the two date
formats, through the one page check.

Pure, no database. Pinned:

* each of the nine components that can sit under the root or a Section takes each of the five widths, on a dashboard
  and on a module's page (where it is ignored when drawn);
* a width off the closed list, a binding for a width, and a width on a ``Stack`` or a record component are refused
  with a sentence that names the component;
* a dashboard saved before widths (no width anywhere) still passes, and a page's widths are kept as written;
* ``date`` and ``datetime`` are format styles a figure, a chart or a table column may take; a currency with either is
  refused as with any style that is not currency.
"""
from __future__ import annotations

import copy
from typing import Any, Dict

import pytest

from services.a2ui_pages.catalogue import DASHBOARD, MODULE_PAGE, PART_WIDTHS, WIDTH_SPANS
from services.a2ui_pages.document import PageRefused, checked_page
from tests import helpers_prd300_a2ui as h

# One component of each kind that takes a width, in the good dashboard of the helpers.
TAKE_A_WIDTH = {"Columns": "figures", "Heading": "title", "Text": "intro", "Section": "sending", "Stat": "orders",
                "Chart": "by_day", "Table": "best", "List": "queue", "Progress": "goal"}


def _checked(document: Dict[str, Any], kind: str = DASHBOARD):
    return checked_page(document, kind=kind, surface_id=h.SURFACE_ID, where=h.WHERE)


def _refused(document: Dict[str, Any], kind: str = DASHBOARD) -> PageRefused:
    with pytest.raises(PageRefused) as refused:
        _checked(document, kind)
    return refused.value


def _with_width(document: Dict[str, Any], component_id: str, width: Any) -> Dict[str, Any]:
    changed = copy.deepcopy(document)
    h.component(changed, component_id)["width"] = width
    return changed


def test_the_five_widths_span_three_four_six_eight_and_twelve_of_twelve_columns():
    assert PART_WIDTHS == ("quarter", "third", "half", "two-thirds", "full")
    assert dict(WIDTH_SPANS) == {"quarter": 3, "third": 4, "half": 6, "two-thirds": 8, "full": 12}


@pytest.mark.parametrize("name", sorted(TAKE_A_WIDTH))
@pytest.mark.parametrize("width", PART_WIDTHS)
def test_each_part_that_sits_under_the_root_or_a_section_takes_each_width(name, width):
    document = _with_width(h.dashboard(), TAKE_A_WIDTH[name], width)

    page = _checked(document)

    assert h.component(page.document, TAKE_A_WIDTH[name])["width"] == width


def test_a_module_page_takes_a_width_too():
    document = _with_width(h.module_page(), "figure", "half")

    page = checked_page(document, kind=MODULE_PAGE, surface_id="module_incidents", where=h.WHERE)

    assert h.component(page.document, "figure")["width"] == "half"


def test_a_dashboard_saved_before_widths_still_passes():
    document = h.dashboard()
    assert all("width" not in item for item in h.create(document)["components"])
    assert _checked(document).document == document


@pytest.mark.parametrize("width", ["wide", "Half", "", 6, {"@path": "/feeds/orders_week/data/width"}, None])
def test_a_width_off_the_list_or_bound_is_refused_naming_the_component(width):
    refused = _refused(_with_width(h.dashboard(), "orders", width))

    assert refused.code == "shape"
    assert 'width of the component "orders"' in refused.message
    assert "quarter, third, half, two-thirds, full" in refused.message


@pytest.mark.parametrize("component_id, kind, name", [("root", DASHBOARD, "Stack"), ("counts", MODULE_PAGE, "Tiles"),
                                                       ("act", MODULE_PAGE, "Button")])
def test_a_width_on_a_stack_or_a_record_component_is_refused(component_id, kind, name):
    document = h.dashboard() if kind == DASHBOARD else h.module_page()

    refused = _refused(_with_width(document, component_id, "half"), kind)

    assert refused.code == "shape"
    assert f'"{component_id}"' in refused.message and '"width"' in refused.message
    assert f"a {name} does not take" in refused.message


@pytest.mark.parametrize("style", ["date", "datetime"])
def test_a_date_and_a_datetime_are_format_styles(style):
    document = h.dashboard()
    best = h.component(document, "best")
    best["columns"] = [*best["columns"], {"key": "made", "label": "Made", "format": {"style": style}}]
    h.component(document, "orders")["format"] = {"style": style}

    page = _checked(document)

    assert h.component(page.document, "best")["columns"][-1]["format"] == {"style": style}


@pytest.mark.parametrize("style", ["date", "datetime"])
def test_a_currency_with_a_date_style_is_refused(style):
    document = h.dashboard()
    h.component(document, "orders")["format"] = {"style": style, "currency": "EUR"}

    refused = _refused(document)

    assert refused.code == "shape" and "only the style currency takes one" in refused.message
