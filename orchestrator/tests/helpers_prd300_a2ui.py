"""Shared helpers for the PRD-300 Wave 1 tests of page documents in A2UI 1.0 (``services.a2ui_pages``).

* ``dashboard()`` uses every dashboard component (the five layout ones, ``Section`` among them, and ``Stat``,
  ``Chart``, ``Table``, ``List``, ``Progress``) with every optional property, binds to each kind of bindable
  property, and declares its feeds;
* ``module_page()`` uses all sixteen components, with every property a module's page may give, each Button form;
* ``v1_page()`` is an ``automatos-page/v1`` page with the ten v1 components, hyphenated ids, the four Button forms
  and ``locked``;
* ``component``, ``create`` and ``copied`` reach into a document for a test to change it.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping

CATALOG_ID = "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json"
SURFACE_ID = "dashboard_6f1c0d2ab4e84c57a0d39b2f5e7a1c44"
DASHBOARD_ID = "6f1c0d2a-b4e8-4c57-a0d3-9b2f5e7a1c44"
WHERE = "the document"
RECORD_ID = "0b8f5a8e-6d2a-4c3e-9f1a-2b7c4d5e6f70"


def feeds() -> Dict[str, Any]:
    """Five feed definitions, of §5.1's example, a table and a table a List reads; their insides are the feeds' own
    check, not this one."""
    week = {"time": "start_of_week", "offset_days": -7}
    return {
        "orders_week": {"source": {"kind": "tool", "app": "SHOPIFY", "action": "SHOPIFY_LIST_ORDERS",
                                   "params": {"created_at_min": week}},
                        "every": 3600,
                        "shape": {"kind": "count", "rows": "/orders",
                                  "compare": {"field": "/created_at", "bucket": "week"}}},
        "orders_by_day": {"source": {"kind": "tool", "app": "SHOPIFY", "action": "SHOPIFY_LIST_ORDERS",
                                     "params": {"created_at_min": {"time": "start_of_day", "offset_days": -13}}},
                          "every": 3600,
                          "shape": {"kind": "series", "rows": "/orders",
                                    "x": {"field": "/created_at", "bucket": "day"}, "y": {"agg": "count"}}},
        "board": {"source": {"kind": "automatos", "read": "board.stats", "params": {"period": "7d"}},
                  "shape": {"kind": "value", "field": "/total_tasks"}},
        "top_products": {"source": {"kind": "module", "module": "acme.shop", "type": "product"},
                         "shape": {"kind": "table", "rows": "/rows", "limit": 10,
                                   "columns": [{"key": "name", "field": "/name"}, {"key": "sold", "field": "/sold"}]}},
        "open_orders": {"source": {"kind": "tool", "app": "SHOPIFY", "action": "SHOPIFY_LIST_ORDERS"},
                        "shape": {"kind": "table", "rows": "/orders", "limit": 20,
                                  "columns": [{"key": "title", "field": "/name"}, {"key": "second", "field": "/note"},
                                              {"key": "status", "field": "/fulfillment_status"},
                                              {"key": "time", "field": "/created_at"}]}},
    }


def message(components: List[Dict[str, Any]], extensions: Mapping[str, Any], surface_id: str = SURFACE_ID
            ) -> Dict[str, Any]:
    """One createSurface message of ``components``, with ``extensions`` when there are any."""
    create: Dict[str, Any] = {"surfaceId": surface_id, "catalogId": CATALOG_ID, "components": components}
    if extensions:
        create["metadata"] = {"extensions": copy.deepcopy(dict(extensions))}
    return {"version": "1.0", "createSurface": create}


def _feed_components() -> List[Dict[str, Any]]:
    return [
        {"id": "orders", "component": "Stat", "label": "Orders this week",
         "value": {"@path": "/feeds/orders_week/data/value"}, "change": {"@path": "/feeds/orders_week/data/change"},
         "changeLabel": "on last week", "good": "up", "format": {"style": "number", "digits": 0, "compact": True},
         "feed": "orders_week"},
        {"id": "tasks", "component": "Stat", "label": "Tasks on the board",
         "value": {"@path": "/feeds/board/data/value"}, "good": "none", "feed": "board"},
        {"id": "revenue", "component": "Stat", "label": "Revenue", "value": 1250.5, "change": -12,
         "format": {"style": "currency", "currency": "EUR", "digits": 2, "compact": False}, "good": "down"},
        {"id": "by_day", "component": "Chart", "label": "Orders by day", "kind": "bar",
         "series": [{"label": "Orders", "points": {"@path": "/feeds/orders_by_day/data/points"}},
                    {"label": "Target", "points": [{"x": "2026-12-01", "y": 5}, {"x": 2, "y": 6.5}]}],
         "format": {"style": "percent", "digits": 1}, "feed": "orders_by_day"},
        {"id": "best", "component": "Table", "label": "Best sellers",
         "columns": [{"key": "name", "label": "Product"},
                     {"key": "sold", "label": "Sold", "format": {"style": "number", "compact": True}}],
         "rows": {"@path": "/feeds/top_products/data/rows"}, "limit": 10, "feed": "top_products"},
        {"id": "queue", "component": "List", "label": "Orders not yet sent",
         "items": {"@path": "/feeds/open_orders/data/rows"}, "limit": 5,
         "tones": [{"status": "Sent", "tone": "good"}, {"status": "Late", "tone": "bad"}], "feed": "open_orders"},
        {"id": "goal", "component": "Progress", "label": "Orders against the plan",
         "value": {"@path": "/feeds/orders_week/data/value"}, "of": {"@path": "/feeds/board/data/value"},
         "unit": "orders", "format": {"style": "number", "digits": 0}, "feed": "orders_week"},
    ]


def dashboard() -> Dict[str, Any]:
    """A dashboard with every dashboard component and every optional property; it passes ``checked_page``."""
    components = [
        {"id": "root", "component": "Stack", "children": ["title", "intro", "figures", "by_day", "best", "sending"]},
        {"id": "title", "component": "Heading", "text": "Shop this week"},
        {"id": "intro", "component": "Text", "text": {"@path": "/feeds/board/data/note"}},
        {"id": "figures", "component": "Columns", "children": ["orders", "tasks", "revenue", "spare"]},
        {"id": "spare", "component": "Text", "text": "Figures refresh every hour."},
        {"id": "sending", "component": "Section", "title": "Orders to send", "children": ["queue", "goal"]},
        *_feed_components(),
    ]
    return message(components, {"app_automatos_feeds": feeds()})


def module_page() -> Dict[str, Any]:
    """A module's page with all sixteen components (literal values only, no feed) and each Button form."""
    components = [
        {"id": "root", "component": "Stack",
         "children": ["head", "cols", "counts", "list", "one", "form", "times", "figure", "chart", "table",
                      "act", "go", "room", "ticket", "group"]},
        {"id": "head", "component": "Heading", "text": "Incidents"},
        {"id": "cols", "component": "Columns", "children": ["intro", "side"]},
        {"id": "intro", "component": "Text", "text": "What is open now."},
        {"id": "side", "component": "Text", "text": "Ask the desk for help."},
        {"id": "counts", "component": "Tiles", "tiles": [
            {"label": "Open", "type": "incident", "where": {"status": "open"}},
            {"label": "Checks", "type": "check"}]},
        {"id": "list", "component": "RecordList", "type": "check", "columns": ["name", "done", "score"],
         "filters": ["done", "level"], "where": {"done": False, "level": "high", "name": "Fire door",
                                                 "incident": RECORD_ID},
         "of": "incident", "sort": {"by": "due", "order": "asc"}, "open": "incident", "create": "new-incident"},
        {"id": "one", "component": "Record", "type": "incident", "fields": ["summary", "severity"]},
        {"id": "form", "component": "RecordForm", "type": "incident", "fields": ["summary"], "then": "incident"},
        {"id": "times", "component": "Timeline", "type": "check", "at": "due", "title": "name", "body": "notes",
         "of": "incident"},
        {"id": "figure", "component": "Stat", "label": "Open now", "value": 4, "change": 1, "changeLabel": "today",
         "good": "down", "format": {"style": "number"}},
        {"id": "chart", "component": "Chart", "label": "By week", "kind": "line",
         "series": [{"label": "Opened", "points": [{"x": "w1", "y": 3}, {"x": "w2", "y": 4}]}]},
        {"id": "table", "component": "Table", "label": "Latest", "columns": [{"key": "name", "label": "Name"}],
         "rows": [{"name": "Fire door"}, {"name": "Lift"}], "limit": 5},
        {"id": "group", "component": "Section", "title": "This week", "children": ["queue", "goal"]},
        {"id": "queue", "component": "List", "label": "Waiting",
         "items": [{"title": "Fire door", "second": "Floor 2", "status": "Open", "time": "today"}, {"title": 3}],
         "limit": 5, "tones": [{"status": "Open", "tone": "warn"}]},
        {"id": "goal", "component": "Progress", "label": "Checks done", "value": 12, "of": 20, "unit": "checks",
         "format": {"style": "number"}},
        {"id": "act", "component": "Button", "label": "Close",
         "action": {"event": {"name": "record_action", "context": {"action": "close"}}}},
        {"id": "go", "component": "Button", "label": "All incidents",
         "action": {"event": {"name": "open_page", "context": {"page": "incidents"}}}},
        {"id": "room", "component": "Button", "label": "Open the room",
         "action": {"event": {"name": "open_room", "context": {"field": "room"}}}},
        {"id": "ticket", "component": "Button", "label": "Open the ticket",
         "action": {"event": {"name": "open_ticket", "context": {"field": "ticket"}}}},
    ]
    return message(components, {"app_automatos_page": {"locked": True}}, surface_id="module_incidents")


def v1_page() -> Dict[str, Any]:
    """An automatos-page/v1 page: the ten v1 components, hyphenated ids, the four Button forms, ``locked``."""
    return {
        "format": "automatos-page/v1",
        "locked": False,
        "components": [
            {"id": "root", "component": "Stack",
             "children": ["page-head", "two-cols", "counts", "check-list", "one", "the-form", "times", "close-it",
                          "go-back", "the-room", "the-ticket"]},
            {"id": "page-head", "component": "Heading", "text": "Incidents"},
            {"id": "two-cols", "component": "Columns", "children": ["intro-text", "side-text"]},
            {"id": "intro-text", "component": "Text", "text": "What is open now."},
            {"id": "side-text", "component": "Text", "text": "Ask the desk for help."},
            {"id": "counts", "component": "Tiles", "tiles": [
                {"label": "Open", "type": "incident", "where": {"status": "open"}},
                {"label": "Checks", "type": "check"}]},
            {"id": "check-list", "component": "RecordList", "type": "check", "columns": ["name", "done"],
             "filters": ["done"], "where": {"done": False, "incident": RECORD_ID}, "of": "incident",
             "sort": {"by": "due", "order": "desc"}, "open": "incident", "create": "new-incident"},
            {"id": "one", "component": "Record", "type": "incident", "fields": ["summary", "severity"]},
            {"id": "the-form", "component": "RecordForm", "type": "incident", "fields": ["summary"],
             "then": "incident"},
            {"id": "times", "component": "Timeline", "type": "check", "at": "due", "title": "name", "body": "notes",
             "of": "incident"},
            {"id": "close-it", "component": "Button", "label": "Close", "action": "close"},
            {"id": "go-back", "component": "Button", "label": "All incidents", "open": "incidents"},
            {"id": "the-room", "component": "Button", "label": "Open the room", "open": {"room": {"field": "room"}}},
            {"id": "the-ticket", "component": "Button", "label": "Open the ticket",
             "open": {"ticket": {"field": "ticket"}}},
        ],
    }


def create(document: Mapping[str, Any]) -> Dict[str, Any]:
    """The document's createSurface (the object itself, for a test to change)."""
    return document["createSurface"]  # type: ignore[return-value]


def component(document: Mapping[str, Any], component_id: str) -> Dict[str, Any]:
    """The component of ``document`` with ``component_id`` (the object itself, for a test to change)."""
    (found,) = [item for item in create(document)["components"] if item["id"] == component_id]
    return found


def copied(document: Mapping[str, Any]) -> Dict[str, Any]:
    """A deep copy, to check that a function left its argument as it was."""
    return copy.deepcopy(dict(document))
