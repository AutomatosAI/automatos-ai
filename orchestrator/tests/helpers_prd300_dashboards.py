"""Shared helpers for the PRD-300 Wave 1 tests of dashboards (§5.4, §5.10; US-106, US-107, US-108).

* ``document`` builds a dashboard document in A2UI 1.0 that ``checked_page`` accepts: a Stack holding a heading and
  one Stat for each feed it is given (or one literal Stat when it has none). ``board_feed`` is a feed of core's
  board numbers (no database needed to allow it), ``tool_feed`` a feed of a connected app's read action.
* ``with_feeds`` gives the feed definitions a stored document declares.
* ``client_factory`` is a small app with the dashboard routes, ``ctx`` standing in for the request context.
* ``url`` builds a dashboard route's address; ``audit_rows`` reads the dashboard audit rows of a workspace;
  ``make_one`` makes a dashboard through the route.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import dashboards as dashboards_api
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db

CATALOG_ID = "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json"
DASHBOARDS = "/api/dashboards"
TITLE = "Shop this week"
NO_SUCH_ID = "00000000-0000-0000-0000-000000000000"


def board_feed(period: str = "7d") -> Dict[str, Any]:
    """A feed of core's board numbers: how many tasks the board holds."""
    return {"source": {"kind": "automatos", "read": "board.stats", "params": {"period": period}},
            "shape": {"kind": "value", "field": "/total_tasks"}}


def tool_feed(app: str, action: str, every: Optional[int] = None) -> Dict[str, Any]:
    """A feed of a connected app's read action: how many orders it lists."""
    definition: Dict[str, Any] = {"source": {"kind": "tool", "app": app, "action": action},
                                  "shape": {"kind": "count", "rows": "/orders"}}
    if every is not None:
        definition["every"] = every
    return definition


def _stat(key: str) -> Dict[str, Any]:
    return {"id": f"tile_{key}", "component": "Stat", "label": f"Figure {key}",
            "value": {"@path": f"/feeds/{key}/data/value"}, "feed": key}


def document(feeds: Optional[Mapping[str, Any]] = None, heading: str = TITLE) -> Dict[str, Any]:
    """A dashboard document: a heading and a Stat bound to each of ``feeds`` (a literal Stat when none)."""
    feeds = dict(feeds or {})
    tiles: List[Dict[str, Any]] = [_stat(key) for key in feeds] or [
        {"id": "tile_fixed", "component": "Stat", "label": "Fixed", "value": 3}]
    components = [{"id": "root", "component": "Stack", "children": ["title", *[tile["id"] for tile in tiles]]},
                  {"id": "title", "component": "Heading", "text": heading}, *tiles]
    create: Dict[str, Any] = {"surfaceId": "whatever_a_caller_says", "catalogId": CATALOG_ID,
                              "components": components}
    if feeds:
        create["metadata"] = {"extensions": {"app_automatos_feeds": feeds}}
    return {"version": "1.0", "createSurface": create}


def with_feeds(stored: Mapping[str, Any]) -> Dict[str, Any]:
    """The feed definitions a stored document declares (``{}`` when none)."""
    metadata = stored["createSurface"].get("metadata") or {}
    return dict((metadata.get("extensions") or {}).get("app_automatos_feeds") or {})


def url(dashboard_id: Any = None, tail: str = "") -> str:
    """A dashboard route's address: the list, or one dashboard with ``tail`` (``/version``, ``/compare``, …)."""
    return DASHBOARDS if dashboard_id is None else f"{DASHBOARDS}/{dashboard_id}{tail}"


def audit_rows(db, ws) -> List[tuple]:
    """``(action, resource_id, resource_name, details)`` of the workspace's dashboard audit rows, oldest first."""
    db.expire_all()
    return [tuple(row) for row in db.execute(text(
        "SELECT action, resource_id, resource_name, details FROM audit_logs "
        "WHERE workspace_id = CAST(:ws AS uuid) AND resource_type = 'dashboard' ORDER BY id"), {"ws": str(ws)})]


def client_factory(db) -> Callable[[Any], TestClient]:
    """``make(ctx)``: a client on the dashboard routes, ``ctx`` standing in for the request context."""

    def make(ctx) -> TestClient:
        app = FastAPI()
        app.include_router(dashboards_api.router)
        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        return TestClient(app)

    return make


def make_one(client: TestClient, **body: Any) -> Dict[str, Any]:
    """POST a new dashboard (a title and a document without feeds unless given); its answer, which must be 201."""
    payload = {"title": TITLE, "document": document(), **body}
    answer = client.post(DASHBOARDS, json=payload)
    assert answer.status_code == 201, answer.text
    return answer.json()
