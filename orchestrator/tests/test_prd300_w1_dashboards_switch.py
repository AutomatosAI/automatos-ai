"""PRD-300 Wave 1 (US-106): the dashboards switch, and the shape of the dashboard routes.

* ``GET /api/workspaces/current`` says ``dashboards``: ``config.DASHBOARDS_ENABLED`` as it is, in every edition.
* With the switch off, every ``/api/dashboards`` route answers 404 before anything else is read: no caller, no
  database, no body is looked at (the database here fails the test if it is touched).
* Every route is a plain ``def`` but the trial run (``POST /feeds/try``) and the draft (``POST /draft``, Wave 2),
  which await a feed and so are ``async def``; its dependencies are, in this order, the switch, then the gate: the
  workspace permission PRD §5.10 names for a member and, since 15 Dec 2026, ``dashboards:read`` or
  ``dashboards:write`` for a server key; the three routes that stay a person's refuse a key first; ``/catalogue``, ``/sources``, ``/feeds/try``,
  ``/draft`` and ``/starters`` are declared before ``/{dashboard_id}``.
* The routes are in the committed route manifest, and the router is in the router manifest.

No database: the switch is the routes' first dependency.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import dashboards as dashboards_api
from api import dashboards_common
from api.workspaces import get_current_workspace
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.server_key_gate import KEY_SCOPE_MARKER_ATTR
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from router_manifest import MANIFEST_ROUTERS, RouterSpec

MEMBER, MANAGE = "members:read", "workspace:manage"
ONE = "/api/dashboards/{dashboard_id}"
TRY = "/api/dashboards/feeds/try"
# PRD-300 W2 (US-202 to US-204): the draft (which awaits its feeds), the starting points, one version and going
# back to it.
DRAFT = "/api/dashboards/draft"
STARTERS = "/api/dashboards/starters"
# The routes that await: the trial and the draft, and the data read, which reads off the event loop and then notes
# on this worker's live hub that a page reads it on its timer (``api.dashboards.get_dashboard_data``).
AWAITING = {("POST", TRY), ("POST", DRAFT), ("GET", "/api/dashboards/{dashboard_id}/data")}
STATIC_PATHS = ("/api/dashboards/catalogue", "/api/dashboards/sources", TRY, DRAFT, STARTERS)
ROUTES = (
    ("GET", "/api/dashboards", MEMBER),
    ("POST", "/api/dashboards", MANAGE),
    ("GET", "/api/dashboards/catalogue", MEMBER),
    ("GET", "/api/dashboards/sources", MANAGE),
    ("POST", TRY, MANAGE),
    ("POST", DRAFT, MANAGE),
    ("GET", STARTERS, MANAGE),
    ("GET", ONE, MEMBER),
    ("GET", ONE + "/data", MEMBER),
    ("POST", ONE + "/refresh", MANAGE),
    ("PATCH", ONE, MANAGE),
    ("DELETE", ONE, MANAGE),
    ("PUT", ONE + "/version", MANAGE),
    ("GET", ONE + "/versions", MANAGE),
    ("GET", ONE + "/compare", MANAGE),
    ("POST", ONE + "/versions/{version_id}/approve", MANAGE),
    ("POST", ONE + "/versions/{version_id}/refuse", MANAGE),
    ("GET", ONE + "/versions/{version_id}", MANAGE),
    ("POST", ONE + "/versions/{version_id}/restore", MANAGE),
)
# What a server key may not do here: delete, and decide a version that waits (the owner's decision of 15 Dec 2026).
A_PERSONS = (("DELETE", ONE), ("POST", ONE + "/versions/{version_id}/approve"),
             ("POST", ONE + "/versions/{version_id}/refuse"))
MANIFEST = Path(__file__).resolve().parents[1] / "reports" / "route-manifest.json"
SOME_ID = "6f1c0d2a-b4e8-4c57-a0d3-9b2f5e7a1c44"


def _payload(monkeypatch: pytest.MonkeyPatch, edition: str) -> dict:
    workspace_id = uuid4()
    workspace = SimpleNamespace(
        id=workspace_id,
        name="Dashboards test",
        slug="dashboards-test",
        plan=None,
        plan_limits={},
        webhook_key="wh_test_key",
        settings={},
        onboarding={"stage": "completed", "stages": {}, "segment": {}},
    )

    class _FakeQuery:
        def get(self, wid):
            return workspace if wid == workspace_id else None

    class _FakeDB:
        def query(self, _model):
            return _FakeQuery()

        def commit(self):
            return None

    ctx = SimpleNamespace(
        workspace_id=workspace_id,
        auth_type="session",
        user=SimpleNamespace(system_role="super_admin"),
    )
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr("api.workspaces.ai_providers_or_none", lambda _db, _wid: None)
    monkeypatch.setattr("modules.voice.live_settings.voice_live_state", lambda _ws: {"available": True, "enabled": False})
    return get_current_workspace(ctx=ctx, db=_FakeDB())


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
def test_dashboards_is_false_while_the_switch_is_off(monkeypatch, edition):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)

    assert _payload(monkeypatch, edition)["dashboards"] is False


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
def test_dashboards_is_true_while_the_switch_is_on(monkeypatch, edition):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)

    assert _payload(monkeypatch, edition)["dashboards"] is True


# --------------------------------------------------------------------------- off: 404 before anything is read


class _Untouchable:
    """A database that fails the test if a route reads it."""

    def __getattr__(self, name):
        raise AssertionError(f"the route touched the database ({name}) while dashboards are off")


def _off_client(monkeypatch) -> TestClient:
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)
    app = FastAPI()
    app.include_router(dashboards_api.router)
    app.dependency_overrides[get_db] = lambda: _Untouchable()
    app.dependency_overrides[get_request_context_hybrid] = lambda: SimpleNamespace(
        workspace_id=uuid4(), auth_type="sdk_key", user=None)
    return TestClient(app)


@pytest.mark.parametrize("method,path,_permission", ROUTES)
def test_every_route_answers_404_while_the_switch_is_off(monkeypatch, method, path, _permission):
    client = _off_client(monkeypatch)
    address = path.replace("{dashboard_id}", SOME_ID).replace("{version_id}", SOME_ID)

    answer = client.request(method, address, json={"unexpected": True})

    assert (answer.status_code, answer.json()["detail"]) == (404, dashboards_common.NOT_FOUND)


# --------------------------------------------------------------------------- the routes' shape


def _route(method, path):
    return next(r for r in dashboards_api.router.routes if r.path == path and method in r.methods)


def test_the_router_has_exactly_these_routes():
    found = sorted((method, route.path) for route in dashboards_api.router.routes for method in route.methods)
    assert found == sorted((method, path) for method, path, _ in ROUTES)


@pytest.mark.parametrize("method,path,permission", ROUTES)
def test_each_route_is_plain_def_with_the_switch_then_its_gate(method, path, permission):
    route = _route(method, path)
    assert inspect.iscoroutinefunction(route.endpoint) == ((method, path) in AWAITING), route.endpoint.__name__
    calls = [dependency.call for dependency in route.dependant.dependencies]
    assert calls[0] is dashboards_common.dashboards_enabled
    assert [m for m in (getattr(call, PERMISSION_MARKER_ATTR, None) for call in calls) if m] == [permission]
    scopes = [s for s in (getattr(call, KEY_SCOPE_MARKER_ATTR, None) for call in calls) if s]
    if (method, path) in A_PERSONS:
        assert scopes == [] and calls.index(dashboards_common.refuse_server_key) < next(
            at for at, call in enumerate(calls) if getattr(call, PERMISSION_MARKER_ATTR, None))
    else:
        assert scopes == ["dashboards:read" if method == "GET" else "dashboards:write"]


@pytest.mark.parametrize("static", STATIC_PATHS)
def test_each_static_path_is_declared_before_a_dashboard_id(static):
    paths = [route.path for route in dashboards_api.router.routes]
    assert paths.index(static) < paths.index(ONE)


def test_the_routes_are_in_the_route_manifest_and_the_router_in_the_router_manifest():
    listed = {(row["method"], row["path"]) for row in json.loads(MANIFEST.read_text(encoding="utf-8"))["routes"]}
    assert {(method, path) for method, path, _ in ROUTES} <= listed
    assert RouterSpec("api.dashboards") in MANIFEST_ROUTERS
