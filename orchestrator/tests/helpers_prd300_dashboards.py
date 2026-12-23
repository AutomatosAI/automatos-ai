"""Shared helpers for the PRD-300 Wave 1 tests of dashboards (§5.4, §5.10; US-106, US-107, US-108).

* ``document`` builds a dashboard document in A2UI 1.0 that ``checked_page`` accepts: a Stack holding a heading and
  one Stat for each feed it is given (or one literal Stat when it has none). ``board_feed`` is a feed of core's
  board numbers (no database needed to allow it), ``tool_feed`` a feed of a connected app's read action.
* ``with_feeds`` gives the feed definitions a stored document declares.
* ``client_factory`` is a small app with the dashboard routes, ``ctx`` standing in for the request context.
  ``stand_in_gates`` does the same for the routes a server key may call too (15 Dec 2026), whose gate reads the
  request itself: a person meets the real workspace permission, a key the scopes it is given.
* ``url`` builds a dashboard route's address; ``audit_rows`` reads the dashboard audit rows of a workspace;
  ``make_one`` makes a dashboard through the route.
* ``key_made_by`` is a real server key of a workspace that a person made (23 Dec 2026: the person answerable for
  what it saves), as the context the gate binds for it.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import dashboards as dashboards_api
from api import dashboards_common as common
from core.auth.hybrid import get_request_context_hybrid
from core.auth.server_key_gate import KEY_SCOPE_MARKER_ATTR, is_server_key
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR, require_workspace_permission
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


def _stand_in(gate: Callable, ctx: Any, key_scopes: Tuple[str, ...]) -> Callable:
    """``gate`` with ``ctx`` as the caller it would sign in: the real member gate for a person, the scope for a key."""
    member_gate, scope = require_workspace_permission(getattr(gate, PERMISSION_MARKER_ATTR)), getattr(
        gate, KEY_SCOPE_MARKER_ATTR)

    def allowed(request: Request, db: Any = Depends(get_db)) -> Any:
        if not is_server_key(ctx):
            return member_gate(request, ctx=ctx, db=db)
        if scope not in key_scopes:
            raise HTTPException(status_code=403, detail=f"The key does not hold {scope}")
        return ctx

    return allowed


def stand_in_gates(app: FastAPI, ctx: Any, key_scopes: Tuple[str, ...] = ()) -> None:
    """Let ``ctx`` stand in for the caller on the routes a member or a server key may call."""
    for gate in (common.READS, common.MANAGER_READS, common.WRITES):
        app.dependency_overrides[gate] = _stand_in(gate, ctx, key_scopes)


def client_factory(db) -> Callable[..., TestClient]:
    """``make(ctx, key_scopes=())``: a client on the dashboard routes, ``ctx`` standing in for the request context."""

    def make(ctx, key_scopes: Tuple[str, ...] = ()) -> TestClient:
        app = FastAPI()
        app.include_router(dashboards_api.router)
        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        stand_in_gates(app, ctx, key_scopes)
        return TestClient(app)

    return make


def make_one(client: TestClient, **body: Any) -> Dict[str, Any]:
    """POST a new dashboard (a title and a document without feeds unless given); its answer, which must be 201."""
    payload = {"title": TITLE, "document": document(), **body}
    answer = client.post(DASHBOARDS, json=payload)
    assert answer.status_code == 201, answer.text
    return answer.json()


KEY_NAME = "Reports key"


def key_made_by(db: Any, ws: Any, person: Optional[int], scopes: Tuple[str, ...] = ("dashboards:read",
                                                                                   "dashboards:write")) -> Any:
    """A real server key of ``ws`` named ``KEY_NAME`` that ``person`` (a ``users.id``) made, holding ``scopes``."""
    from core.auth.dependencies import RequestContext, UserContext
    from core.services.api_key_service import ApiKeyService

    made = ApiKeyService.create_api_key(db, ws, KEY_NAME, key_type="server", permissions=list(scopes),
                                        minted_by_user_id=person)
    return RequestContext(workspace_id=ws, user=UserContext(id=f"sdk:{made['id']}", system_role="service"),
                          auth_type="sdk_key", api_key_id=str(made["id"]))
