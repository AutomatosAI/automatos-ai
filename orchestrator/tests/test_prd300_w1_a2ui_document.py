"""PRD-300 W1 (US-102, §5.1, §5.3): a page document in A2UI 1.0 that passes, and the helpers its callers share.

Pure, no database. Pinned:

* a dashboard with every dashboard component and every optional property, and a module's page with every
  component, each pass ``checked_page`` and each pass ``check_with_library`` on its own: what core accepts is
  A2UI 1.0;
* the answer is new plain data with core's ``surfaceId`` (the caller's is replaced, or set when missing), its feeds
  as written and its ``locked``; the argument is left as it was;
* ``digest_of``, ``dashboard_surface_id``, ``components_of``, ``feeds_of``, ``with_data_model`` and
  ``data_model_update`` (its keys are those of ``updateDataModel`` in ``agent_to_renderer.json``).
"""
from __future__ import annotations

import hashlib
import json
import uuid

import pytest

from services.a2ui_pages.catalogue import DASHBOARD, MODULE_PAGE
from services.a2ui_pages.document import (
    checked_page, components_of, dashboard_surface_id, data_model_update, digest_of, feeds_of, with_data_model,
)
from services.a2ui_pages.library import check_with_library
from tests import helpers_prd300_a2ui as h

UPDATE_DATA_MODEL_KEYS = {"surfaceId", "path", "value"}


def test_a_dashboard_with_every_dashboard_component_and_property_passes_as_new_data():
    value = h.dashboard()
    before = h.copied(value)

    page = checked_page(value, kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)

    assert value == before
    assert page.document == before
    assert page.document is not value and page.document["createSurface"] is not value["createSurface"]
    assert page.document["createSurface"]["components"][0] is not value["createSurface"]["components"][0]
    assert page.feeds == h.feeds() and page.locked is None
    assert page.feeds is not value["createSurface"]["metadata"]["extensions"]["app_automatos_feeds"]
    used = {item["component"] for item in page.document["createSurface"]["components"]}
    assert used == {"Stack", "Columns", "Heading", "Text", "Section", "Stat", "Chart", "Table", "List", "Progress"}


def test_a_module_page_with_every_component_passes_with_its_lock():
    value = h.module_page()

    page = checked_page(value, kind=MODULE_PAGE, surface_id="module_incidents", where=h.WHERE)

    assert page.document == h.module_page() and value == h.module_page()
    assert page.feeds == {} and page.locked is True
    assert len({item["component"] for item in page.document["createSurface"]["components"]}) == 16


def test_a_module_page_that_says_nothing_of_its_lock_has_none():
    value = h.module_page()
    del h.create(value)["metadata"]
    assert checked_page(value, kind=MODULE_PAGE, surface_id="module_incidents").locked is None


def test_each_passes_the_a2ui_library_on_its_own():
    check_with_library(h.dashboard())
    check_with_library(h.module_page())
    # a new processor each time: the same surface twice is no error
    check_with_library(h.dashboard())


def test_the_surface_id_a_caller_sends_is_replaced():
    value = h.dashboard()
    h.create(value)["surfaceId"] = "someone_elses_page"

    page = checked_page(value, kind=DASHBOARD, surface_id=h.SURFACE_ID)

    assert page.document["createSurface"]["surfaceId"] == h.SURFACE_ID
    assert list(page.document["createSurface"])[0] == "surfaceId"
    assert h.create(value)["surfaceId"] == "someone_elses_page"

    del h.create(value)["surfaceId"]
    assert checked_page(value, kind=DASHBOARD, surface_id=h.SURFACE_ID).document == h.dashboard()


def test_a_dashboard_without_feeds_has_none():
    value = h.message([{"id": "root", "component": "Heading", "text": "Nothing yet"}], {})
    page = checked_page(value, kind=DASHBOARD, surface_id=h.SURFACE_ID)
    assert page.feeds == {} and page.locked is None


def test_a_kind_that_is_not_a_page_kind_is_a_callers_mistake():
    with pytest.raises(ValueError):
        checked_page(h.dashboard(), kind="report", surface_id=h.SURFACE_ID)


def _reversed(value):
    if isinstance(value, dict):
        return {key: _reversed(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reversed(item) for item in value]
    return value


def test_the_digest_is_the_sha256_of_the_canonical_json_whatever_the_key_order():
    document = h.dashboard()
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    assert digest_of(document) == hashlib.sha256(canonical).hexdigest()
    assert digest_of(_reversed(document)) == digest_of(document)
    changed = h.dashboard()
    h.component(changed, "title")["text"] = "Shop this month"
    assert digest_of(changed) != digest_of(document)


def test_a_dashboards_surface_id_is_its_id_in_hex():
    dashboard_id = uuid.UUID(h.DASHBOARD_ID)
    assert dashboard_surface_id(dashboard_id) == h.SURFACE_ID
    assert dashboard_surface_id(h.DASHBOARD_ID) == h.SURFACE_ID
    with pytest.raises(ValueError):
        dashboard_surface_id("not-an-id")


def test_components_and_feeds_of_a_stored_document_are_new_data():
    document = h.dashboard()

    components, feeds = components_of(document), feeds_of(document)

    assert components == h.create(h.dashboard())["components"] and feeds == h.feeds()
    components[0]["children"].clear()
    feeds.clear()
    assert document == h.dashboard()
    assert components_of({}) == [] and feeds_of(h.module_page()) == {}


def test_with_data_model_adds_the_data_to_a_new_message():
    document = h.dashboard()
    data = {"feeds": {"board": {"status": "ok", "data": {"value": 12}}}}

    served = with_data_model(document, data)

    assert served["createSurface"]["dataModel"] == data
    assert served["createSurface"]["dataModel"] is not data
    assert "dataModel" not in document["createSurface"] and document == h.dashboard()
    assert {key: item for key, item in served["createSurface"].items() if key != "dataModel"} == h.create(document)


def test_a_data_model_update_is_one_a2ui_1_0_update_data_model_message():
    value = {"status": "ok", "data": {"value": 186}}

    message = data_model_update(h.SURFACE_ID, "/feeds/orders_week", value)

    assert message == {"version": "1.0", "updateDataModel": {
        "surfaceId": h.SURFACE_ID, "path": "/feeds/orders_week", "value": value}}
    assert set(message["updateDataModel"]) == UPDATE_DATA_MODEL_KEYS
    assert message["updateDataModel"]["value"] is not value
