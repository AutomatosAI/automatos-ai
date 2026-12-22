"""PRD-300 Wave 2b (US-230 to US-232, G14, D21, D22): ``List``, ``Progress`` and ``Section`` in core's catalogue.

Pure, no database. Pinned:

* each of the three is accepted on a dashboard in its smallest form and in its fullest, and a dashboard that holds
  all three passes the A2UI library on its own and the feeds' own check: a ``table`` shape keyed ``title``,
  ``second``, ``status`` and ``time`` feeds a ``List``, a ``value`` shape a ``Progress``'s ``value`` and another
  feed's value its ``of``;
* each cap refuses with its sentence: more than 50 items, an item with no title or with a key it does not take (a
  tone, D22), a cell over a table cell's length, a limit off 1 to 50, a title over 60 or a binding, a unit over 16,
  a ``Section`` with no child or more than 20;
* a ``Progress``'s ``of`` is a number or a binding (D21), and is required;
* a ``List`` bound to a declared feed passes; to an undeclared one, or outside ``/feeds/``, is refused;
* a ``Section`` inside a ``Section`` is refused, directly and through a ``Stack`` or a ``Columns``, after the tree's
  other rules; a ``Section`` holds each kind a ``Stack`` may hold on a dashboard;
* on a module's page the three hold their values themselves: accepted through the module's own check, and a binding
  or a feed is refused as for a ``Stat``;
* a ``List``'s ``tones`` (D22, the owner's decision of 11 Dec 2026): up to 12 ``{status, tone}``, a tone one of good,
  warn or bad, accepted on a dashboard and on a module's page; never a binding, neither the list nor a field of an
  entry; each status word once, compared trimmed and without regard to case, the refusal naming the word. An item
  still takes no tone of its own.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

import pytest

from services.a2ui_pages import tree
from services.a2ui_pages.catalogue import DASHBOARD, MODULE_PAGE, STATUS_TONES, catalog_document, describe_catalogue
from services.a2ui_pages.document import PageRefused, checked_page, components_of
from services.a2ui_pages.kinds import folded_word
from services.a2ui_pages.library import check_with_library
from services.dashboards.feeds.definition import KIND_AUTOMATOS, KIND_TOOL, checked_feeds
from tests import helpers_prd300_a2ui as h
from tests import helpers_prd300_w2_module_pages as w2

WHERE = h.WHERE
QUEUE = 'of the component "queue"'
GOAL = 'of the component "goal"'
GROUP = 'of the component "group"'
QUEUE_FEED = {"source": {"kind": "tool", "app": "SHOP", "action": "SHOP_LIST_ORDERS",
                         "params": {"created_at_min": {"time": "start_of_week"}}},
              "shape": {"kind": "table", "rows": "/orders", "limit": 20,
                        "columns": [{"key": "title", "field": "/name"}, {"key": "second", "field": "/customer"},
                                    {"key": "status", "field": "/status"}, {"key": "time", "field": "/created_at"}],
                        "sort": {"by": "time", "order": "asc"}}}
DONE_FEED = {"source": {"kind": "automatos", "read": "board.stats", "params": {"period": "7d"}},
             "shape": {"kind": "value", "field": "/completed_tasks"}}
PLAN_FEED = {"source": {"kind": "automatos", "read": "board.stats", "params": {"period": "7d"}},
             "shape": {"kind": "value", "field": "/total_tasks"}}
FEEDS = {"queue_feed": QUEUE_FEED, "done": DONE_FEED, "plan": PLAN_FEED}

SMALLEST: Dict[str, Dict[str, Any]] = {
    "List": {"id": "queue", "component": "List", "label": "Waiting", "items": []},
    "Progress": {"id": "goal", "component": "Progress", "label": "Done", "value": 0, "of": 0},
    "Section": {"id": "group", "component": "Section", "title": "W", "children": ["note"]},
}
TONES = [{"status": "Sent", "tone": "good"}, {"status": "Waiting a week", "tone": "warn"},
         {"status": "Failed", "tone": "bad"}]
FULLEST: Dict[str, Dict[str, Any]] = {
    "List": {"id": "queue", "component": "List", "label": "Orders not yet sent",
             "items": {"@path": "/feeds/queue_feed/data/rows"}, "limit": 50, "tones": TONES, "feed": "queue_feed"},
    "Progress": {"id": "goal", "component": "Progress", "label": "Tasks done this week",
                 "value": {"@path": "/feeds/done/data/value"}, "of": {"@path": "/feeds/plan/data/value"},
                 "unit": "u" * 16, "format": {"style": "number", "digits": 0, "compact": True}, "feed": "done"},
    "Section": {"id": "group", "component": "Section", "title": "T" * 60,
                "children": ["note"] + [f"more_{n}" for n in range(19)]},
}
LITERAL_ITEMS = [
    {"title": "Order 2291", "second": "Two bags", "status": "Not sent", "time": "2 days ago"},
    {"title": 2296, "second": 6.5, "status": False, "time": 1765411200},
    {"title": ""},
]


def _text(component_id: str) -> Dict[str, Any]:
    return {"id": component_id, "component": "Text", "text": "A note."}


def _page(*components: Dict[str, Any], feeds: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A dashboard whose root Stack holds ``components`` (and a Text for each child named and not given), with
    ``feeds`` declared (``FEEDS`` when none are given; ``{}`` declares none)."""
    declared = FEEDS if feeds is None else feeds
    items = [copy.deepcopy(item) for item in components]
    named = {child for item in items for child in item.get("children", ())}
    present = {item["id"] for item in items}
    texts = [_text(child) for child in sorted(named - present)]
    top = [item["id"] for item in items if item["id"] not in named]
    root = {"id": "root", "component": "Stack", "children": top}
    return h.message([root, *items, *texts], {"app_automatos_feeds": copy.deepcopy(declared)} if declared else {})


def _checked(document: Dict[str, Any], kind: str = DASHBOARD):
    return checked_page(document, kind=kind, surface_id=h.SURFACE_ID, where=WHERE)


def _refused(document: Dict[str, Any], kind: str = DASHBOARD) -> PageRefused:
    before = copy.deepcopy(document)
    with pytest.raises(PageRefused) as caught:
        _checked(document, kind)
    assert document == before
    assert caught.value.message.startswith(f"{WHERE}: ") and caught.value.message.endswith(".")
    assert "—" not in caught.value.message
    return caught.value


def _with(name: str, **changes: Any) -> Dict[str, Any]:
    return {**copy.deepcopy(FULLEST[name]), **copy.deepcopy(changes)}


# --------------------------------------------------------------------------- accepted on a dashboard


@pytest.mark.parametrize("name", sorted(SMALLEST))
def test_each_is_accepted_in_its_smallest_form_on_a_dashboard(name):
    document = _page(SMALLEST[name], feeds={})

    page = _checked(document)

    assert h.component(page.document, SMALLEST[name]["id"]) == SMALLEST[name]
    assert page.feeds == {}


@pytest.mark.parametrize("name", sorted(FULLEST))
def test_each_is_accepted_in_its_fullest_form_on_a_dashboard(name):
    document = _page(FULLEST[name])

    page = _checked(document)

    assert h.component(page.document, FULLEST[name]["id"]) == FULLEST[name]
    assert page.feeds == FEEDS


def test_a_list_holds_its_items_itself_each_a_scalar_and_only_a_title_required():
    document = _page(_with("List", items=LITERAL_ITEMS, limit=1))
    assert h.component(_checked(document).document, "queue")["items"] == LITERAL_ITEMS


def test_a_dashboard_with_all_three_passes_the_library_and_its_feeds_their_own_check():
    document = _page(FULLEST["Section"] | {"children": ["queue", "goal"]}, FULLEST["List"], FULLEST["Progress"])

    check_with_library(document)
    page = _checked(document)
    feeds = checked_feeds(page.feeds)

    assert sorted(feed.kind for feed in feeds) == sorted([KIND_TOOL, KIND_AUTOMATOS, KIND_AUTOMATOS])
    placed = {component["component"] for component in components_of(page.document)}
    assert {"List", "Progress", "Section"} <= placed


# --------------------------------------------------------------------------- each cap and its sentence


CAP_REFUSALS: Dict[str, Tuple[Dict[str, Any], str]] = {
    "51 items": (_with("List", items=[{"title": "x"}] * 51), f"items {QUEUE} has more than 50 entries."),
    "an item with no title": (_with("List", items=[{"second": "x"}]), f"items[0].title {QUEUE} is missing."),
    "an item with a tone": (_with("List", items=[{"title": "x", "tone": "warning"}]),
                            f'items[0] {QUEUE} has the key "tone", which it does not take: it takes title, second, '
                            "status, time."),
    "an item's title over a cell's length": (_with("List", items=[{"title": "x" * 501}]),
                                             f"items[0].title {QUEUE} is longer than 500 characters."),
    "an item's time an object": (_with("List", items=[{"title": "x", "time": {"at": 1}}]),
                                 f"items[0].time {QUEUE} has the wrong type: it is text, a number, true or false."),
    "items that are not a list": (_with("List", items="all"), f"items {QUEUE} has the wrong type: it is a list."),
    "a list with no label": ({k: v for k, v in FULLEST["List"].items() if k != "label"},
                             f"label {QUEUE} is missing."),
    "a list limit over 50": (_with("List", limit=51), f"limit {QUEUE} is over 50."),
    "a list limit of 0": (_with("List", limit=0), f"limit {QUEUE} is under 1."),
    "a unit over 16": (_with("Progress", unit="u" * 17), f"unit {GOAL} is longer than 16 characters."),
    "an empty unit": (_with("Progress", unit=""), f"unit {GOAL} is empty."),
    "a target in words": (_with("Progress", of="twenty"), f"of {GOAL} has the wrong type: it is a number."),
    "no target": ({k: v for k, v in FULLEST["Progress"].items() if k != "of"}, f"of {GOAL} is missing."),
    "13 tones": (_with("List", tones=[{"status": f"Word {n}", "tone": "good"} for n in range(13)]),
                 f"tones {QUEUE} has more than 12 entries."),
    "a tone with an empty word": (_with("List", tones=[{"status": "", "tone": "good"}]),
                                  f"tones[0].status {QUEUE} is empty."),
    "a tone with a word of spaces": (_with("List", tones=[{"status": "   ", "tone": "good"}]),
                                     f"tones[0].status {QUEUE} is empty or shows nothing"),
    "a tone with a word over 60": (_with("List", tones=[{"status": "w" * 61, "tone": "good"}]),
                                   f"tones[0].status {QUEUE} is longer than 60 characters."),
    "a tone that is not one of the three": (_with("List", tones=[{"status": "Late", "tone": "warning"}]),
                                            f"tones[0].tone {QUEUE} is not one of good, warn, bad."),
    "a tone with no tone": (_with("List", tones=[{"status": "Late"}]), f"tones[0].tone {QUEUE} is missing."),
    "a tone with an extra key": (_with("List", tones=[{"status": "Late", "tone": "bad", "colour": "red"}]),
                                 f'tones[0] {QUEUE} has the key "colour", which it does not take: it takes status, '
                                 "tone."),
    "tones that bind": (_with("List", tones={"@path": "/feeds/queue_feed/data/rows"}),
                        f"tones {QUEUE} has the wrong type: it is a list."),
    "a tone's word that binds": (_with("List", tones=[{"status": {"@path": "/feeds/queue_feed/data/total"},
                                                       "tone": "bad"}]),
                                 f"tones[0].status {QUEUE} has the wrong type: it is text."),
    "a tone's tone that binds": (_with("List", tones=[{"status": "Late", "tone": {"@path": "/feeds/done/data/value"}}]),
                                 f"tones[0].tone {QUEUE} is not one of good, warn, bad."),
    "the same word twice in another case": (_with("List", tones=[{"status": "Paid", "tone": "good"},
                                                                 {"status": " PAID ", "tone": "bad"}]),
                                            f'tones {QUEUE} lists the status word " PAID " twice: each status word is '
                                            "listed once, whatever its capitals or the spaces around it."),
    "a progress with a tone": (_with("Progress", tone="good"),
                               f'{WHERE}: the component "goal" has the key "tone", which a Progress does not take: '
                               "it takes id, component, label, value, of, unit, ring, format, feed, width."),
    "a title over 60": (_with("Section", title="T" * 61), f"title {GROUP} is longer than 60 characters."),
    "a title that binds": (_with("Section", title={"@path": "/feeds/done/data/value"}),
                           f"title {GROUP} has the wrong type: it is text."),
    "a title of spaces": (_with("Section", title="   "), f"title {GROUP} is empty or shows nothing"),
    "a section with no child": (_with("Section", children=[]), f"children {GROUP} needs at least 1 entries."),
    "a section with 21 children": (_with("Section", children=[f"more_{n}" for n in range(21)]),
                                   f"children {GROUP} has more than 20 entries."),
}


@pytest.mark.parametrize("case", sorted(CAP_REFUSALS))
def test_each_cap_refuses_with_its_sentence(case):
    component, sentence = CAP_REFUSALS[case]

    refused = _refused(_page(component))

    assert refused.code == "shape"
    assert sentence in refused.message, refused.message


# --------------------------------------------------------------------------- a Progress's target (D21)


def test_a_target_is_a_number_or_a_binding_to_a_declared_feed():
    as_number = _checked(_page(_with("Progress", of=1200.5)))
    as_binding = _checked(_page(_with("Progress", of={"@path": "/feeds/plan/data/value"})))

    assert h.component(as_number.document, "goal")["of"] == 1200.5
    assert h.component(as_binding.document, "goal")["of"] == {"@path": "/feeds/plan/data/value"}


def test_a_target_bound_to_an_undeclared_feed_is_refused():
    refused = _refused(_page(_with("Progress", of={"@path": "/feeds/budget/data/value"})))

    assert refused.code == "name"
    assert f'of {GOAL} binds to the feed "budget", which the dashboard does not declare' in refused.message


# --------------------------------------------------------------------------- a List's binding


def test_a_list_bound_to_a_declared_feed_passes():
    page = _checked(_page(FULLEST["List"]))
    assert h.component(page.document, "queue")["items"] == {"@path": "/feeds/queue_feed/data/rows"}


def test_a_list_bound_to_an_undeclared_feed_is_refused():
    refused = _refused(_page(_with("List", items={"@path": "/feeds/orders/data/rows"})))

    assert refused.code == "name"
    assert refused.message == (f'{WHERE}: items {QUEUE} binds to the feed "orders", which the dashboard does not '
                               'declare: it declares "queue_feed", "done", "plan".')


def test_a_list_bound_outside_feeds_is_refused():
    refused = _refused(_page(_with("List", items={"@path": "/orders/rows"})))

    assert refused.code == "name"
    assert f'items {QUEUE} binds to "/orders/rows", which is not under /feeds/' in refused.message


# --------------------------------------------------------------------------- a Section inside a Section


def _nested(*between: Dict[str, Any]) -> Dict[str, Any]:
    """A Section "outer" holding ``between`` (each holding the next), the last holding the Section "inner"."""
    chain = [copy.deepcopy(item) for item in between]
    inner = {"id": "inner", "component": "Section", "title": "Inner", "children": ["note"]}
    for item, below in zip(chain, chain[1:] + [inner]):
        item["children"] = [below["id"], *item["children"]]
    first = chain[0]["id"] if chain else "inner"
    outer = {"id": "outer", "component": "Section", "title": "Outer", "children": [first]}
    return _page(outer, *chain, inner, feeds={})


NESTINGS: Dict[str, Tuple[Dict[str, Any], ...]] = {
    "directly": (),
    "through a Stack": ({"id": "pile", "component": "Stack", "children": []},),
    "through a Columns": ({"id": "row", "component": "Columns", "children": ["side"]},),
    "through a Columns and a Stack": ({"id": "row", "component": "Columns", "children": ["side"]},
                                      {"id": "pile", "component": "Stack", "children": []}),
}


@pytest.mark.parametrize("case", sorted(NESTINGS))
def test_a_section_inside_a_section_is_refused_at_any_depth(case):
    refused = _refused(_nested(*NESTINGS[case]))

    assert refused.code == "tree"
    assert refused.message == tree.SECTION_IN_SECTION.format(where=WHERE, inner='"inner"', outer='"outer"')
    assert refused.message == (f'{WHERE}: the component "inner" is a Section inside the Section "outer": a Section '
                               "never holds another Section, at any depth.")


def test_a_section_inside_a_section_is_checked_after_the_other_rules_of_the_tree():
    document = _nested()
    h.create(document)["components"].append(_text("lost"))

    refused = _refused(document)

    assert refused.message == tree.LEFT_OVER.format(where=WHERE, child='"lost"')


def test_two_sections_side_by_side_pass():
    first = {"id": "first", "component": "Section", "title": "First", "children": ["one"]}
    second = {"id": "second", "component": "Section", "title": "Second", "children": ["two"]}
    row = {"id": "row", "component": "Columns", "children": ["first", "second"]}

    page = _checked(_page(row, first, second, feeds={}))

    assert [item["id"] for item in components_of(page.document) if item["component"] == "Section"] == [
        "first", "second"]


def test_a_section_holds_each_kind_a_stack_may_hold_on_a_dashboard():
    held = [
        {"id": "pile", "component": "Stack", "children": ["pile_note"]},
        {"id": "row", "component": "Columns", "children": ["left", "right"]},
        {"id": "head", "component": "Heading", "text": "Orders"},
        _text("note"),
        {"id": "count", "component": "Stat", "label": "Done", "value": {"@path": "/feeds/done/data/value"},
         "feed": "done"},
        {"id": "by_day", "component": "Chart", "label": "By day", "kind": "bar",
         "series": [{"label": "Done", "points": [{"x": "Mon", "y": 1}]}]},
        {"id": "latest", "component": "Table", "label": "Latest", "columns": [{"key": "title", "label": "Order"}],
         "rows": {"@path": "/feeds/queue_feed/data/rows"}, "feed": "queue_feed"},
        FULLEST["List"],
        FULLEST["Progress"],
    ]
    group = {"id": "group", "component": "Section", "title": "Everything", "children": [item["id"] for item in held]}

    page = _checked(_page(group, *held))

    kinds = [item["component"] for item in components_of(page.document)
             if item["id"] in h.component(page.document, "group")["children"]]
    assert kinds == ["Stack", "Columns", "Heading", "Text", "Stat", "Chart", "Table", "List", "Progress"]


# --------------------------------------------------------------------------- on a module's page


def _module_page(*components: Dict[str, Any]) -> Dict[str, Any]:
    root = {"id": "root", "component": "Stack", "children": ["group"]}
    group = {"id": "group", "component": "Section", "title": "This week",
             "children": [item["id"] for item in components]}
    return w2.page_of([root, group, *components])


MODULE_LIST = {"id": "queue", "component": "List", "label": "Waiting", "items": LITERAL_ITEMS, "limit": 2,
               "tones": [{"status": "Not sent", "tone": "warn"}]}
MODULE_PROGRESS = {"id": "goal", "component": "Progress", "label": "Checks done", "value": 12, "of": 20,
                   "unit": "checks", "format": {"style": "percent", "digits": 1}}
MODULE_RECORD = {"id": "one", "component": "Record", "type": "incident", "fields": ["summary"]}


def test_the_three_hold_their_values_on_a_module_s_page_beside_a_record_component():
    document = _module_page(MODULE_LIST, MODULE_PROGRESS, MODULE_RECORD)

    page = w2.checked(document)

    assert [item["component"] for item in components_of(page.document)] == [
        "Stack", "Section", "List", "Progress", "Record"]
    assert h.component(page.document, "queue")["items"] == LITERAL_ITEMS
    assert h.component(page.document, "queue")["tones"] == [{"status": "Not sent", "tone": "warn"}]
    assert page.feeds == {}


MODULE_REFUSALS: Dict[str, Tuple[Dict[str, Any], str]] = {
    "a List's items bound": ({**MODULE_LIST, "items": {"@path": "/feeds/queue_feed/data/rows"}},
                             f'items {QUEUE} binds to "/feeds/queue_feed/data/rows": a module\'s page binds nothing, '
                             "so it gives the value itself."),
    "a Progress's target bound": ({**MODULE_PROGRESS, "of": {"@path": "/feeds/plan/data/value"}},
                                  f'of {GOAL} binds to "/feeds/plan/data/value": a module\'s page binds nothing'),
    "a List with a feed": ({**MODULE_LIST, "feed": "queue_feed"},
                           'the feed of the component "queue" is "queue_feed", which the module\'s page does not '
                           "declare: a module's page declares no feed."),
    "a Progress with a feed": ({**MODULE_PROGRESS, "feed": "done"},
                               'the feed of the component "goal" is "done", which the module\'s page does not '
                               "declare"),
}


@pytest.mark.parametrize("case", sorted(MODULE_REFUSALS))
def test_a_binding_or_a_feed_on_a_module_s_page_is_refused(case):
    component, sentence = MODULE_REFUSALS[case]

    refused = _refused(_module_page(component), MODULE_PAGE)

    assert refused.code == "name"
    assert sentence in refused.message, refused.message


def test_a_section_inside_a_section_is_refused_on_a_module_s_page_too():
    inner = {"id": "inner", "component": "Section", "title": "Inner", "children": ["note"]}
    document = _module_page(inner)
    h.create(document)["components"].append(_text("note"))

    refused = w2.refused(document)

    assert refused.code == "tree"
    assert refused.message == tree.SECTION_IN_SECTION.format(where=WHERE, inner='"inner"', outer='"group"')


# --------------------------------------------------------------------------- a List's tones (D22)


def test_a_list_s_tones_are_kept_on_a_dashboard_with_items_written_out():
    tones = [{"status": " Not sent ", "tone": "warn"}, {"status": "Sent", "tone": "good"}]

    page = _checked(_page(_with("List", items=LITERAL_ITEMS, tones=tones)))

    assert h.component(page.document, "queue")["tones"] == tones


def test_no_tones_and_twelve_tones_are_both_accepted():
    twelve = [{"status": f"Word {n}", "tone": STATUS_TONES[n % 3]} for n in range(12)]

    assert h.component(_checked(_page(_with("List", tones=[]))).document, "queue")["tones"] == []
    assert h.component(_checked(_page(_with("List", tones=twelve))).document, "queue")["tones"] == twelve


def test_two_different_words_with_the_same_tone_pass():
    tones = [{"status": "Paid", "tone": "good"}, {"status": "Paid in full", "tone": "good"}]
    assert h.component(_checked(_page(_with("List", tones=tones))).document, "queue")["tones"] == tones


def test_a_word_is_folded_as_the_browser_trims_it():
    # The browser's trim takes a byte order mark from the ends of a word, beside the spaces; nothing from its middle.
    assert folded_word("\ufeff Paid \ufeff") == "paid"
    assert folded_word(" \ufeff\ufeff PAID") == folded_word("Paid")
    assert folded_word("Pa\ufeffid") != folded_word("Paid")


def test_a_word_that_differs_by_a_byte_order_mark_at_its_end_is_listed_twice():
    tones = [{"status": "Paid", "tone": "good"}, {"status": "\ufeffPaid", "tone": "bad"}]

    refused = _refused(_page(_with("List", tones=tones)))

    assert refused.code == "shape"
    assert "twice: each status word is listed once" in refused.message, refused.message


def test_the_tones_are_named_once_and_never_bind_in_the_catalogue():
    assert STATUS_TONES == ("good", "warn", "bad")
    (entry,) = [item for item in describe_catalogue()["components"] if item["name"] == "List"]
    assert [prop["name"] for prop in entry["properties"]] == ["label", "items", "limit", "tones", "feed", "width"]
    (tones,) = [prop for prop in entry["properties"] if prop["name"] == "tones"]
    assert (tones["required"], tones["binds"]) == (False, False)

    schema = catalog_document()["components"]["List"]["properties"]["tones"]
    assert (schema["type"], schema["minItems"], schema["maxItems"]) == ("array", 0, 12)
    entry_schema = schema["items"]
    assert entry_schema["required"] == ["status", "tone"] and entry_schema["additionalProperties"] is False
    assert entry_schema["properties"]["tone"]["enum"] == list(STATUS_TONES)
    assert entry_schema["properties"]["status"]["maxLength"] == 60
