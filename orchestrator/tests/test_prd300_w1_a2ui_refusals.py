"""PRD-300 W1 (US-102, §5.3): each rule of the check refuses with its code and a sentence that names the thing.

Pure, no database. Each case changes one thing in a good page (``helpers_prd300_a2ui``) and expects the first
problem the check meets: the envelope and core's own rules (code 'shape'), the tree (code 'tree'), and what a
dashboard or a module's page may name (code 'name'). Every sentence starts with where the document is, ends with a
full stop, and names what broke; the argument is left as it was.
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Tuple

import pytest

from services.a2ui_pages import envelope
from services.a2ui_pages.catalogue import DASHBOARD, MODULE_PAGE
from services.a2ui_pages.document import PAGE_REFUSAL_CODES, PageRefused, checked_page
from tests import helpers_prd300_a2ui as h

Edit = Callable[[Dict[str, Any]], None]
BASIC_CATALOG = "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json"
RECORD_ACTION = {"event": {"name": "record_action", "context": {"action": "close"}}}


def _set(component_id: str, key: str, value: Any) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        h.component(document, component_id)[key] = copy.deepcopy(value)
    return edit


def _top(key: str, value: Any) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        document[key] = copy.deepcopy(value)
    return edit


def _create(key: str, value: Any) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        h.create(document)[key] = copy.deepcopy(value)
    return edit


def _extensions(value: Any) -> Edit:
    return _create("metadata", {"extensions": value})


def _feeds(value: Any) -> Edit:
    return _extensions({"app_automatos_feeds": value})


def _add(*components: Dict[str, Any], under: str = "") -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        h.create(document)["components"].extend(copy.deepcopy(list(components)))
        if under:
            h.component(document, under)["children"].extend(item["id"] for item in components)
    return edit


def _text(component_id: str) -> Dict[str, Any]:
    return {"id": component_id, "component": "Text", "text": component_id.title()}


def _many_feeds(count: int) -> Dict[str, Any]:
    return {f"feed_{n}": {"source": {"kind": "automatos", "read": "board.stats"}} for n in range(count)}


ORDERS = 'of the component "orders"'
SHAPE_REFUSALS: Dict[str, Tuple[Edit, Tuple[str, ...]]] = {
    # the envelope
    "a wrong version": (_top("version", "0.9"), ('the version is "0.9"', '"1.0"')),
    "a foreign catalogue": (_create("catalogId", BASIC_CATALOG), ("not core's catalogue", "catalogId")),
    "no catalogue": (lambda document: h.create(document).pop("catalogId"), ("names no catalogId",)),
    "a dataModel": (_create("dataModel", {"feeds": {}}), ("dataModel", "never data")),
    "a theme": (_create("theme", {"primaryColor": "#000000"}), ("theme", "A2UI 1.0 has none")),
    "a sendDataModel": (_create("sendDataModel", True), ("sendDataModel",)),
    "an unknown envelope key": (_top("updateComponents", {}), ('"updateComponents"', "one message")),
    "an unknown key in createSurface": (_create("styles", {}), ('"styles"', "surfaceId, catalogId, components")),
    "no createSurface": (lambda document: document.pop("createSurface"), ("no createSurface",)),
    "metadata beyond extensions": (_create("metadata", {"owner": "x"}), ('"owner"', "only extensions")),
    "a page's lock on a dashboard": (_extensions({"app_automatos_page": {"locked": True}}),
                                     ('"app_automatos_page"', "a dashboard does not take", "app_automatos_feeds")),
    "feeds that are not an object": (_feeds(["orders"]), ("app_automatos_feeds", "not a JSON object")),
    "a document over 64 KiB": (_feeds({"big": {"note": "x" * (64 * 1024)}}), ("64 KiB",)),
    "a number JSON cannot carry": (_set("revenue", "value", float("nan")), ("JSON cannot carry",)),
    # the components
    "more than 40 components": (_create("components", [{"id": "root", "component": "Stack", "children": ["t0"]}]
                                        + [_text(f"t{n}") for n in range(40)]), ("more than 40 components",)),
    "no components": (_create("components", []), ("at least 1",)),
    "a function call": (_set("title", "text", {"@call": "formatString", "args": {"value": "x"}}),
                        ('text of the component "title"', "function call")),
    "a function call inside a series": (_set("by_day", "series", [{"label": "x", "points": {"@call": "f"}}]),
                                        ('series[0].points of the component "by_day"', "function call")),
    "a template child list": (_set("root", "children", {"componentId": "title", "path": "/feeds/board/data/rows"}),
                              ('children of the component "root"', "template")),
    "an unknown component": (_set("title", "component", "Html"),
                             ('"title"', '"Html"', "not in the catalogue", "Stack, Columns")),
    "an unknown property": (_set("title", "onClick", "run()"), ('"title"', '"onClick"', "a Heading does not take")),
    "an @catalogId": (_set("title", "@catalogId", h.CATALOG_ID), ('"title"', '"@catalogId"')),
    "an @accessibility": (_set("orders", "@accessibility", {"label": "Orders"}), ('"orders"', '"@accessibility"')),
    "an @checks": (_set("orders", "@checks", []), ('"orders"', '"@checks"')),
    "a property of the wrong type": (_set("revenue", "value", "lots"),
                                     ('value of the component "revenue"', "wrong type")),
    "a binding with another key": (_set("orders", "value", {"@path": "/feeds/orders_week/data/value", "x": 1}),
                                   (f"value {ORDERS}", "not a binding")),
    "a binding that is not a JSON Pointer": (_set("orders", "value", {"@path": "feeds/~2"}),
                                             (f"value {ORDERS}", "not a JSON Pointer")),
    "a heading over its cap": (_set("title", "text", "H" * 121), ('text of the component "title"', "longer than 120")),
    "five children in Columns": (_set("figures", "children", ["orders", "tasks", "revenue", "spare", "title"]),
                                 ('children of the component "figures"', "more than 4")),
    "one child in Columns": (_set("figures", "children", ["orders"]),
                             ('children of the component "figures"', "at least 2")),
    "a table limit over 50": (_set("best", "limit", 51), ('limit of the component "best"', "over 50")),
    "six series": (_set("by_day", "series", [{"label": "s", "points": []}] * 6),
                   ('series of the component "by_day"', "more than 5")),
    "a chart kind not in the list": (_set("by_day", "kind", "spiral"), ('kind of the component "by_day"', "bar")),
    "a Stat with no value": (lambda document: h.component(document, "tasks").pop("value"),
                             ('value of the component "tasks"', "is missing")),
    "a currency style with no currency": (_set("revenue", "format", {"style": "currency"}),
                                          ('format of the component "revenue"', "no currency")),
    "a currency with another style": (_set("orders", "format", {"style": "number", "currency": "EUR"}),
                                      (f"format {ORDERS}", "only the style currency")),
    "a currency off its form": (_set("revenue", "format", {"style": "currency", "currency": "eur"}),
                                ('format.currency of the component "revenue"', '"eur"')),
    "seven digits": (_set("orders", "format", {"style": "number", "digits": 7}), (f"format.digits {ORDERS}", "over 6")),
    "a label of spaces": (_set("orders", "label", "   "), (f"label {ORDERS}", "shows nothing")),
    "a label with a control character": (_set("orders", "label", "Orders\x07"),
                                         (f"label {ORDERS}", "control character")),
    "a hyphen in an id": (_set("spare", "id", "spare-text"), ('"spare-text"', "no hyphen")),
    "an id upper-case": (_set("spare", "id", "Spare"), ('"Spare"', "lower-case")),
    "a component that is not an object": (_create("components", ["root"]), ("at place 1", "not a JSON object")),
    "an id twice": (_set("spare", "id", "intro"), ('the id "intro" is on two components',)),
}

TREE_REFUSALS: Dict[str, Tuple[Edit, Tuple[str, ...]]] = {
    "no root": (_set("root", "id", "top"), ('no component has the id "root"',)),
    "a child that is not there": (_set("root", "children", ["title", "intro", "figures", "by_day", "best", "ghost"]),
                                  ('the component "root" names "ghost" as a child', "no component with that id")),
    "a component with two parents": (_set("root", "children", ["title", "intro", "figures", "by_day", "best", "spare"]),
                                     ('"figures" names "spare" as a child', '"root" already does')),
    "root as a child": (_set("figures", "children", ["orders", "tasks", "revenue", "root"]),
                        ('"figures" names "root" as a child',)),
    "a loop": (_add({"id": "loop_a", "component": "Stack", "children": ["loop_b"]},
                    {"id": "loop_b", "component": "Stack", "children": ["loop_a"]}),
               ('"loop_a" is in a loop',)),
    "an orphan": (_add(_text("lost")), ('"lost" is the child of no container',)),
}

NAME_REFUSALS: Dict[str, Tuple[Edit, Tuple[str, ...]]] = {
    "a record component on a dashboard": (
        _add({"id": "act", "component": "Button", "label": "Close", "action": RECORD_ACTION}, under="root"),
        ('"act"', "Button", "only a module's page uses")),
    "a binding outside /feeds/": (_set("orders", "value", {"@path": "/user/name"}),
                                  (f"value {ORDERS}", '"/user/name"', "not under /feeds/")),
    "a binding to an undeclared feed": (_set("orders", "value", {"@path": "/feeds/sales/data/value"}),
                                        (f"value {ORDERS}", '"sales"', "does not declare", '"orders_week"')),
    "a binding to a whole feed": (_set("orders", "value", {"@path": "/feeds/orders_week"}),
                                  (f"value {ORDERS}", "names no value inside the feed")),
    "a binding with an empty segment": (_set("orders", "value", {"@path": "/feeds/orders_week/"}),
                                        (f"value {ORDERS}", "names no value inside the feed")),
    "a binding inside a series": (_set("by_day", "series", [{"label": "x", "points": {"@path": "/points"}}]),
                                  ('series[0].points of the component "by_day"', "not under /feeds/")),
    "a feed naming an undeclared feed": (_set("orders", "feed", "sales"),
                                         ('the feed of the component "orders" is "sales"', "does not declare")),
    "a thirteenth feed": (_feeds(_many_feeds(13)), ("13 feeds", "at most 12")),
    "a feed key off its pattern": (_feeds({**h.feeds(), "Orders-Week": {}}), ('"Orders-Week"', "lower-case letter")),
}

MODULE_REFUSALS: Dict[str, Tuple[Edit, str, Tuple[str, ...]]] = {
    "a binding on a module's page": (_set("figure", "value", {"@path": "/feeds/board/data/value"}), "name",
                                     ('value of the component "figure"', "a module's page binds nothing")),
    "a feed on a module's page": (_set("figure", "feed", "board"), "name",
                                  ('the feed of the component "figure" is "board"', "declares no feed")),
    "feeds on a module's page": (_extensions({"app_automatos_feeds": {}}), "shape",
                                 ('"app_automatos_feeds"', "a module's page does not take")),
    "a lock that is not true or false": (_extensions({"app_automatos_page": {"locked": "yes"}}), "shape",
                                         ("app_automatos_page", '"locked": true')),
    "a Button event not in the list": (_set("act", "action", {"event": {"name": "delete_record", "context": {}}}),
                                       "shape", ('action.event.name of the component "act"', '"delete_record"')),
    "a Button running a function": (_set("act", "action", {"functionCall": {"@call": "openUrl", "args": {}}}), "shape",
                                    ('action of the component "act"', "function call")),
    "a Button event with a user message": (
        _set("act", "action", {"event": {"name": "record_action", "context": {"action": "close"},
                                         "userMessage": "Closed"}}),
        "shape", ('action.event of the component "act"', '"userMessage"')),
    "a Button context with another name": (
        _set("go", "action", {"event": {"name": "open_page", "context": {"page": "incidents", "record": "x"}}}),
        "shape", ('action.event.context of the component "go"', '"record"')),
    "a Button context with a binding": (
        _set("go", "action", {"event": {"name": "open_page", "context": {"page": {"@path": "/page"}}}}),
        "shape", ('action.event.context.page of the component "go"', "wrong type")),
}


def _refused(document: Any, kind: str) -> PageRefused:
    with pytest.raises(PageRefused) as refused:
        checked_page(document, kind=kind, surface_id=h.SURFACE_ID, where=h.WHERE)
    return refused.value


def _assert_refused(document: Any, kind: str, code: str, named: Tuple[str, ...]) -> None:
    before = copy.deepcopy(document)
    refused = _refused(document, kind)
    assert refused.code == code and refused.code in PAGE_REFUSAL_CODES, refused.message
    assert refused.message.startswith(f"{h.WHERE}: ") and refused.message.endswith("."), refused.message
    assert str(refused) == refused.message
    assert "—" not in refused.message
    for text in named:
        assert text in refused.message, refused.message
    assert document == before


@pytest.mark.parametrize("case", sorted(SHAPE_REFUSALS))
def test_each_shape_rule_refuses_naming_the_thing(case):
    edit, named = SHAPE_REFUSALS[case]
    document = h.dashboard()
    edit(document)
    _assert_refused(document, DASHBOARD, "shape", named)


@pytest.mark.parametrize("case", sorted(TREE_REFUSALS))
def test_each_tree_rule_refuses_naming_the_component(case):
    edit, named = TREE_REFUSALS[case]
    document = h.dashboard()
    edit(document)
    _assert_refused(document, DASHBOARD, "tree", named)


@pytest.mark.parametrize("case", sorted(NAME_REFUSALS))
def test_each_dashboard_rule_refuses_naming_the_component_and_the_feed(case):
    edit, named = NAME_REFUSALS[case]
    document = h.dashboard()
    edit(document)
    _assert_refused(document, DASHBOARD, "name", named)


@pytest.mark.parametrize("case", sorted(MODULE_REFUSALS))
def test_each_module_page_rule_refuses(case):
    edit, code, named = MODULE_REFUSALS[case]
    document = h.module_page()
    edit(document)
    _assert_refused(document, MODULE_PAGE, code, named)


def test_a_document_that_is_not_an_object_is_refused():
    _assert_refused([h.dashboard()], DASHBOARD, "shape", ("one A2UI message",))
    _assert_refused("a page", DASHBOARD, "shape", ("one A2UI message",))


def test_a_shape_problem_comes_before_a_tree_problem():
    document = h.dashboard()
    _set("root", "id", "top")(document)
    _set("title", "onClick", "run()")(document)
    assert _refused(document, DASHBOARD).code == "shape"


def test_html_in_a_text_is_kept_as_the_same_characters():
    html = '<script>alert(1)</script><b onclick="x()">bold</b>'
    document = h.dashboard()
    h.component(document, "spare")["text"] = html
    page = checked_page(document, kind=DASHBOARD, surface_id=h.SURFACE_ID)
    assert h.component(page.document, "spare")["text"] == html


def test_a_document_nested_hundreds_deep_is_a_refusal_not_a_fault():
    deep: Any = "x"
    for _ in range(600):
        deep = {"a": deep}
    document = h.dashboard()
    h.create(document)["metadata"]["extensions"]["app_automatos_feeds"]["orders_week"]["source"]["params"] = {"p": deep}

    with pytest.raises(PageRefused) as refused:
        checked_page(document, kind=DASHBOARD, surface_id=h.SURFACE_ID)

    assert refused.value.code == "shape"
    assert refused.value.message == envelope.TOO_DEEP.format(where="the document")
