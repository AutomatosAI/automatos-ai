"""PRD-288 W3 (§11.6) — what changed between two versions of a page.

Pure, no database. Pinned: the four outcomes (nothing, added, removed, changed with the sorted names of the
properties that differ, a property one side lacks among them), the fixed order (the page's own entry first, then by
component id), a different ``locked`` reported as the change of ``"(page)"`` with props ``["locked"]`` (true,
false and nothing are three different things), children put in another order as a change of ``children`` (and,
since PRD-300 D23, the part that left the order the others kept as a change of its ``place``), and neither document
changed. Since PRD-300 Wave 2 a module's page is an A2UI message and its versions are compared with
``a2ui_pages.compare``; the lock is the ``app_automatos_page`` extension.
"""
from __future__ import annotations

from services.a2ui_pages.compare import changes_between
from tests import helpers_prd300_w2_module_pages as h


def test_the_same_document_has_no_change():
    assert changes_between(h.example_page(), h.example_page()) == []
    assert changes_between(h.every_component(), h.every_component()) == []


def test_added_removed_and_changed_by_component_id_in_a_fixed_order():
    left, right = h.example_page(), h.example_page()
    h.create(right)["components"].append({"id": "note", "component": "Text", "text": "Ask the desk."})
    listed = h.component(right, "open")
    listed["columns"] = ["summary", "status"]
    listed["sort"] = {"by": "opened_on", "order": "asc"}
    del listed["filters"]
    listed["where"] = {"status": "open"}
    h.create(right)["components"] = [item for item in h.create(right)["components"] if item["id"] != "counts"]
    h.component(right, "root")["children"] = ["open", "note"]
    before_left, before_right = h.copied(left), h.copied(right)

    changes = changes_between(left, right)

    assert changes == [
        {"component": "counts", "change": "removed", "props": []},
        {"component": "note", "change": "added", "props": []},
        {"component": "open", "change": "changed", "props": ["columns", "filters", "sort", "where"]},
        {"component": "root", "change": "changed", "props": ["children"]},
    ]
    assert left == before_left and right == before_right
    assert [entry["change"] for entry in changes_between(right, left)] == ["added", "removed", "changed", "changed"]


def test_children_in_another_order_is_a_change_of_children_and_of_the_place_of_the_part_that_moved():
    left, right = h.example_page(), h.example_page()
    h.component(right, "root")["children"] = ["open", "counts"]
    assert changes_between(left, right) == [{"component": "counts", "change": "changed", "props": ["place"]},
                                            {"component": "root", "change": "changed", "props": ["children"]}]


def test_a_component_of_another_kind_under_the_same_id_is_changed():
    left, right = h.every_component(), h.every_component()
    heading = h.component(right, "head")
    heading["component"] = "Text"
    assert changes_between(left, right) == [{"component": "head", "change": "changed", "props": ["component"]}]


def test_a_different_locked_is_the_pages_own_change_listed_first():
    left = h.example_page()
    for left_locked, right_locked in ((None, True), (None, False), (True, False), (False, None)):
        before, after = h.locked_page(left, left_locked), h.locked_page(left, right_locked)
        assert changes_between(before, after) == [{"component": "(page)", "change": "changed", "props": ["locked"]}]

    after = h.locked_page(left, True)
    h.create(after)["components"].append({"id": "aaa", "component": "Text", "text": "First by id."})
    assert [entry["component"] for entry in changes_between(left, after)] == ["(page)", "aaa"]
    assert changes_between(h.locked_page(left, True), h.locked_page(h.example_page(), True)) == []
