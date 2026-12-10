"""PRD-300 W1 (US-103, §5.12): a page in ``automatos-page/v1`` written as the A2UI 1.0 message of §5.1.

Pure, no database. The converted page is the one core's check accepts as a module's page; component ids lose their
hyphens, a page's id keeps them, each Button form becomes its A2UI event, ``locked`` moves to the page's extension,
and the v1 page given is left as it was.
"""
from __future__ import annotations

import pytest

from services.a2ui_pages.catalogue import MODULE_PAGE
from services.a2ui_pages.convert import from_page_v1
from services.a2ui_pages.document import checked_page, components_of, locked_of
from tests import helpers_prd288_w3_pages as v1
from tests import helpers_prd300_a2ui as h

SURFACE = "module_incidents"
V1_IDS = ("root", "page_head", "two_cols", "intro_text", "side_text", "counts", "check_list", "one", "the_form",
          "times", "close_it", "go_back", "the_room", "the_ticket")


def _converted():
    return from_page_v1(h.v1_page(), surface_id=SURFACE)


def _action(document, component_id):
    return h.component(document, component_id)["action"]


def test_a_v1_page_converts_to_one_create_surface_on_core_s_catalogue():
    document = _converted()
    assert set(document) == {"version", "createSurface"} and document["version"] == "1.0"
    create = h.create(document)
    assert create["surfaceId"] == SURFACE
    assert create["catalogId"] == h.CATALOG_ID
    assert len(create["components"]) == len(h.v1_page()["components"])


def test_the_converted_page_passes_the_check_as_a_module_page():
    page = checked_page(_converted(), kind=MODULE_PAGE, surface_id=SURFACE, where=h.WHERE)
    assert page.locked is False
    assert page.feeds == {}
    assert [item["id"] for item in components_of(page.document)] == list(V1_IDS)


def test_ids_and_children_lose_their_hyphens():
    document = _converted()
    assert [item["id"] for item in components_of(document)] == list(V1_IDS)
    assert h.component(document, "root")["children"] == list(V1_IDS[1:3]) + list(V1_IDS[5:])
    assert h.component(document, "two_cols")["children"] == ["intro_text", "side_text"]


def test_a_page_s_id_keeps_its_hyphens():
    document = _converted()
    assert h.component(document, "check_list")["create"] == "new-incident"
    assert h.component(document, "check_list")["open"] == "incident"
    assert h.component(document, "the_form")["then"] == "incident"


def test_each_button_form_becomes_its_event():
    document = _converted()
    assert _action(document, "close_it") == {"event": {"name": "record_action", "context": {"action": "close"}}}
    assert _action(document, "go_back") == {"event": {"name": "open_page", "context": {"page": "incidents"}}}
    assert _action(document, "the_room") == {"event": {"name": "open_room", "context": {"field": "room"}}}
    assert _action(document, "the_ticket") == {"event": {"name": "open_ticket", "context": {"field": "ticket"}}}
    for component_id in ("close_it", "go_back", "the_room", "the_ticket"):
        assert "open" not in h.component(document, component_id)
        assert h.component(document, component_id)["label"]


def test_every_other_property_keeps_its_name_and_value():
    document = _converted()
    before = {item["id"]: item for item in h.v1_page()["components"]}
    assert h.component(document, "counts") == before["counts"]
    assert h.component(document, "times") == before["times"]
    listed = dict(h.component(document, "check_list"), id="check-list")
    assert listed == before["check-list"]


@pytest.mark.parametrize("locked", [True, False])
def test_locked_moves_to_the_page_extension(locked):
    page = dict(h.v1_page(), locked=locked)
    document = from_page_v1(page, surface_id=SURFACE)
    assert h.create(document)["metadata"] == {"extensions": {"app_automatos_page": {"locked": locked}}}
    assert locked_of(document) is locked
    assert checked_page(document, kind=MODULE_PAGE, surface_id=SURFACE).locked is locked


def test_a_page_that_says_nothing_of_locked_has_no_metadata():
    page = h.v1_page()
    del page["locked"]
    document = from_page_v1(page, surface_id=SURFACE)
    assert "metadata" not in h.create(document)
    assert checked_page(document, kind=MODULE_PAGE, surface_id=SURFACE).locked is None


def test_the_v1_page_given_is_left_as_it_was():
    page = h.v1_page()
    before = h.copied(page)
    document = from_page_v1(page, surface_id=SURFACE)
    assert page == before
    h.component(document, "root")["children"].append("x")
    h.component(document, "counts")["tiles"][0]["where"]["status"] = "closed"
    assert page == before


@pytest.mark.parametrize("make", [v1.example_page, v1.every_component])
def test_the_v1_pages_of_prd_288_convert_and_pass(make):
    page = make()
    before = h.copied(page)
    document = from_page_v1(page, surface_id=SURFACE)
    checked = checked_page(document, kind=MODULE_PAGE, surface_id=SURFACE, where=h.WHERE)
    assert len(components_of(checked.document)) == len(page["components"])
    assert page == before
