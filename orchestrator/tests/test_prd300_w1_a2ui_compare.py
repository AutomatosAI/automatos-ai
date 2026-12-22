"""PRD-300 W1 (US-108's compare, built in US-102's package): what changed between two versions of a page in A2UI 1.0.

Pure, no database. By component id: added, removed, changed with the properties that differ; the page's own entry
``(page)`` first when its feeds or its lock differ; the same two documents always give the same list, and neither
is changed.

Editing in place (D23): a changed ``width`` is a changed property, and a part that moved says ``place``: one that
went into another container, or one of the fewest parts taken out of the order the others kept, so a part dragged
past three others is the one named, not the three.
"""
from __future__ import annotations

from services.a2ui_pages.catalogue import DASHBOARD, MODULE_PAGE
from services.a2ui_pages.compare import changes_between
from services.a2ui_pages.document import checked_page
from tests import helpers_prd300_a2ui as h

NOTE_FEED = {"source": {"kind": "automatos", "read": "board.stats"}, "shape": {"kind": "value", "field": "/done"}}


def _entry(component_id, change, props=()):
    return {"component": component_id, "change": change, "props": list(props)}


def _edited():
    """The dashboard with a feed added, the title changed, a Text added under root and the spare Text removed."""
    document = h.dashboard()
    h.create(document)["metadata"]["extensions"]["app_automatos_feeds"]["notes"] = dict(NOTE_FEED)
    h.component(document, "title")["text"] = "Shop this month"
    create = h.create(document)
    create["components"] = [item for item in create["components"] if item["id"] != "spare"]
    create["components"].append({"id": "note", "component": "Text", "text": {"@path": "/feeds/notes/data/value"}})
    h.component(document, "figures")["children"] = ["orders", "tasks", "revenue"]
    h.component(document, "root")["children"].append("note")
    return document


def test_the_same_page_has_no_changes():
    assert changes_between(h.dashboard(), h.dashboard(), DASHBOARD) == []
    assert changes_between(h.module_page(), h.module_page()) == []


def test_added_removed_and_changed_by_id_after_the_page_entry():
    assert changes_between(h.dashboard(), _edited(), DASHBOARD) == [
        _entry("(page)", "changed", ["feeds"]),
        _entry("figures", "changed", ["children"]),
        _entry("note", "added"),
        _entry("root", "changed", ["children"]),
        _entry("spare", "removed"),
        _entry("title", "changed", ["text"]),
    ]


def test_the_edited_page_is_one_the_check_accepts():
    page = checked_page(_edited(), kind=DASHBOARD, surface_id=h.SURFACE_ID)
    assert "notes" in page.feeds


def test_the_other_way_round_swaps_added_and_removed():
    changes = changes_between(_edited(), h.dashboard(), DASHBOARD)
    assert _entry("note", "removed") in changes and _entry("spare", "added") in changes


def test_children_in_another_order_and_a_property_taken_out_are_changes():
    right = h.dashboard()
    h.component(right, "root")["children"].reverse()
    del h.component(right, "orders")["format"]
    # Reversed, only the last part keeps its order: each of the other five moved.
    assert changes_between(h.dashboard(), right, DASHBOARD) == [
        _entry("best", "changed", ["place"]),
        _entry("by_day", "changed", ["place"]),
        _entry("figures", "changed", ["place"]),
        _entry("intro", "changed", ["place"]),
        _entry("orders", "changed", ["format"]),
        _entry("root", "changed", ["children"]),
        _entry("title", "changed", ["place"]),
    ]


def test_a_part_dragged_past_others_is_the_one_said_to_have_moved():
    right = h.dashboard()
    h.component(right, "root")["children"] = ["sending", "title", "intro", "figures", "by_day", "best"]
    assert changes_between(h.dashboard(), right, DASHBOARD) == [
        _entry("root", "changed", ["children"]),
        _entry("sending", "changed", ["place"]),
    ]


def test_a_part_moved_into_another_container_and_a_width_changed_are_said():
    right = h.dashboard()
    h.component(right, "figures")["children"] = ["orders", "tasks", "revenue"]
    h.component(right, "root")["children"] = ["title", "intro", "spare", "figures", "by_day", "best", "sending"]
    h.component(right, "spare")["width"] = "half"
    h.component(right, "best")["width"] = "third"
    assert changes_between(h.dashboard(), right, DASHBOARD) == [
        _entry("best", "changed", ["width"]),
        _entry("figures", "changed", ["children"]),
        _entry("root", "changed", ["children"]),
        _entry("spare", "changed", ["place", "width"]),
    ]


def test_parts_added_and_removed_around_the_others_move_nothing():
    right = h.dashboard()
    h.create(right)["components"].append({"id": "note", "component": "Text", "text": "New."})
    h.component(right, "root")["children"] = ["note", "title", "figures", "by_day", "best", "sending", "intro"]
    assert [entry for entry in changes_between(h.dashboard(), right, DASHBOARD) if "place" in entry["props"]] == [
        _entry("intro", "changed", ["place"])]


def test_full_and_no_width_are_the_same_on_a_dashboard():
    full, bare = h.dashboard(), h.dashboard()
    h.component(full, "title")["width"] = "full"
    assert changes_between(bare, full, DASHBOARD) == []
    assert changes_between(full, bare, DASHBOARD) == []
    h.component(full, "title")["width"] = "half"
    assert changes_between(bare, full, DASHBOARD) == [_entry("title", "changed", ["width"])]


def test_a_module_pages_comparison_never_says_place_and_keeps_its_old_reading():
    right = h.module_page()
    children = h.component(right, "root")["children"]
    children.reverse()
    assert changes_between(h.module_page(), right, MODULE_PAGE) == [_entry("root", "changed", ["children"])]


def test_a_lock_that_changes_is_on_the_page_entry():
    right = h.module_page()
    h.create(right)["metadata"]["extensions"]["app_automatos_page"]["locked"] = False
    assert changes_between(h.module_page(), right) == [_entry("(page)", "changed", ["locked"])]
    del h.create(right)["metadata"]
    assert changes_between(h.module_page(), right) == [_entry("(page)", "changed", ["locked"])]


def test_feeds_and_lock_both_changed_are_named_sorted():
    right = h.dashboard()
    extensions = h.create(right)["metadata"]["extensions"]
    extensions["app_automatos_feeds"]["notes"] = dict(NOTE_FEED)
    extensions["app_automatos_page"] = {"locked": True}
    assert changes_between(h.dashboard(), right, DASHBOARD) == [_entry("(page)", "changed", ["feeds", "locked"])]


def test_a_new_surface_id_is_not_a_change():
    right = h.dashboard()
    h.create(right)["surfaceId"] = "dashboard_other"
    assert changes_between(h.dashboard(), right, DASHBOARD) == []


def test_neither_page_is_changed():
    left, right = h.dashboard(), _edited()
    before_left, before_right = h.copied(left), h.copied(right)
    changes_between(left, right, DASHBOARD)
    assert left == before_left and right == before_right
