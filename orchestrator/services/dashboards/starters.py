"""PRD-300 §5.13 (US-203): the starting points a first visit to the dashboards offers. A closed table in code.

``STARTERS`` holds four, in this order: ``agents_week``, ``shop_week``, ``inbox_diary`` and ``support_queue``.
Each has a title and the sentence it is described with, written as a person says it, and the apps it needs.

* ``agents_week`` needs no app: it reads only core's named reads (``feeds/reads.py``), so it carries a document,
  figures and one chart of the agents' work this week, that a manager can save as it is. A test holds the
  document to the page check and the feeds' check.
* The other three name the apps they need and carry no document: the browser hands ``described_as`` to Auto,
  which composes one from the actions the workspace's apps have.

An app is named as the action cache and the connection rows name it (upper case, as ``feeds/connected.py``
compares it); its label is the app cache's display name when the install has one, else the table's.
``list_starters`` answers ``{"starters": [{key, title, described_as, apps: [{app, label, connected}], ready,
document}]}`` for a manager (403 otherwise); ``ready`` is true when every app a starting point needs is connected.
Nothing here writes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, FEEDS_EXTENSION
from services.dashboards.access import check_manager
from services.dashboards.feeds.connected import app_labels, connected_apps
from services.dashboards.feeds.reads import AGENT_PERFORMANCE, BOARD_STATS, PERIOD
from services.module_host.module_pages import PageCaller

WEEK = "7d"
DRAFT_SURFACE = "starter"
AGENTS_WEEK, SHOP_WEEK, INBOX_DIARY, SUPPORT_QUEUE = "agents_week", "shop_week", "inbox_diary", "support_queue"


@dataclass(frozen=True)
class StarterApp:
    """An app a starting point needs: its name as the action cache has it, and its label when the cache has none."""

    app: str
    label: str


@dataclass(frozen=True)
class Starter:
    """One starting point: its key, title, the sentence it is described with, the apps it needs, and how its
    document is built (None: Auto composes one)."""

    key: str
    title: str
    described_as: str
    apps: Tuple[StarterApp, ...]
    document: Optional[Callable[[], Dict[str, Any]]] = None


def _performance(shape: Dict[str, Any]) -> Dict[str, Any]:
    """A feed of each agent's work in the last seven days (``agent.performance``), shaped by ``shape``."""
    return {"source": {"kind": "automatos", "read": AGENT_PERFORMANCE, "params": {PERIOD: WEEK}}, "shape": shape}


def agents_week_feeds() -> Dict[str, Any]:
    """The feeds of ``agents_week``: tasks done, agents at work, tasks on the board, and tasks done by agent."""
    return {
        "tasks_done": _performance({"kind": "sum", "rows": "/agents", "field": "/tasks_completed"}),
        "agents_working": _performance({"kind": "count", "rows": "/agents"}),
        "board_tasks": {"source": {"kind": "automatos", "read": BOARD_STATS, "params": {PERIOD: WEEK}},
                        "shape": {"kind": "value", "field": "/total_tasks"}},
        "done_by_agent": _performance({"kind": "series", "rows": "/agents", "x": {"field": "/name"},
                                       "y": {"agg": "sum", "field": "/tasks_completed"}}),
    }


def _stat(component_id: str, label: str, feed: str) -> Dict[str, Any]:
    return {"id": component_id, "component": "Stat", "label": label,
            "value": {"@path": f"/feeds/{feed}/data/value"}, "feed": feed}


def agents_week_document() -> Dict[str, Any]:
    """The document of ``agents_week``: a heading, three figures side by side and a bar chart. A new dict."""
    components = [
        {"id": "root", "component": "Stack", "children": ["title", "figures", "by_agent"]},
        {"id": "title", "component": "Heading", "text": "Your agents this week"},
        {"id": "figures", "component": "Columns", "children": ["done", "agents", "board"]},
        _stat("done", "Tasks done", "tasks_done"),
        _stat("agents", "Agents at work", "agents_working"),
        _stat("board", "Tasks on the board", "board_tasks"),
        {"id": "by_agent", "component": "Chart", "label": "Tasks done by each agent", "kind": "bar",
         "series": [{"label": "Tasks done", "points": {"@path": "/feeds/done_by_agent/data/points"}}],
         "feed": "done_by_agent"},
    ]
    return {"version": A2UI_VERSION, "createSurface": {
        "surfaceId": DRAFT_SURFACE, "catalogId": CATALOG_ID, "components": components,
        "metadata": {"extensions": {FEEDS_EXTENSION: agents_week_feeds()}}}}


STARTERS: Tuple[Starter, ...] = (
    Starter(AGENTS_WEEK, "Your agents this week",
            "What my agents got done in the last seven days, and which of them did the most.", (),
            agents_week_document),
    Starter(SHOP_WEEK, "Your shop this week", "Orders and refunds this week, and what sold best.",
            (StarterApp("SHOPIFY", "Shopify"),)),
    Starter(INBOX_DIARY, "Your inbox and your diary",
            "How many emails are waiting for me, and what is in my calendar today and tomorrow.",
            (StarterApp("GMAIL", "Gmail"), StarterApp("GOOGLECALENDAR", "Google Calendar"))),
    Starter(SUPPORT_QUEUE, "Your support queue",
            "How many support tickets are open, how many came in this week, and the oldest ones still waiting.",
            (StarterApp("ZENDESK", "Zendesk"),)),
)


def _label(labels: Dict[str, str], app: StarterApp) -> str:
    """The app cache's display name, or the table's label when the cache has none."""
    found = labels.get(app.app)
    return found if found and found != app.app else app.label


def starter_answer(starter: Starter, labels: Dict[str, str], connected: Tuple[str, ...]) -> Dict[str, Any]:
    """One starting point as the route answers it."""
    apps = [{"app": app.app, "label": _label(labels, app), "connected": app.app in connected}
            for app in starter.apps]
    return {"key": starter.key, "title": starter.title, "described_as": starter.described_as, "apps": apps,
            "ready": all(app["connected"] for app in apps),
            "document": starter.document() if starter.document is not None else None}


def list_starters(db: Session, caller: PageCaller) -> Dict[str, Any]:
    """``{"starters": [...]}`` for a manager of the caller's workspace (module docstring); 403 otherwise."""
    check_manager(caller)
    connected = connected_apps(db, caller.workspace_id)
    labels = app_labels(db, {app.app for starter in STARTERS for app in starter.apps})
    listed: List[Dict[str, Any]] = [starter_answer(starter, labels, connected) for starter in STARTERS]
    return {"starters": listed}


__all__ = ["AGENTS_WEEK", "INBOX_DIARY", "SHOP_WEEK", "STARTERS", "SUPPORT_QUEUE", "Starter", "StarterApp",
           "agents_week_document", "agents_week_feeds", "list_starters", "starter_answer"]
