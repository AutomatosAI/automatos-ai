"""PRD-288 US-105 (§9.3, D22): ``GET /api/menu`` over HTTP, and what discovery says about it.

* The route carries ``members:read`` (the marker the authorization sweep reads), is a plain
  ``def``, is mounted by ``RouterSpec`` and listed in the route manifest.
* Every workspace role reads the menu; a caller with no membership and a server key are refused,
  and nothing is built for them. A workspace with no row is a 404.
* Over HTTP too, the caller's own workspace decides what is served.
* Discovery offers ``menu`` on ``GET /api/menu`` and ``modules`` on ``GET /api/modules`` in
  every edition, with nothing about which modules the install has.

Through the router with the blessed fake-db pattern (``tests/test_f451_the_platform_default_needs_agents_read.py``):
the gate's membership lookup and ``db.get(Workspace, id)`` are answered, nothing else.
"""
from __future__ import annotations

import inspect
import json
import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import config as config_module  # noqa: E402
from api import menu  # noqa: E402
from config import config  # noqa: E402
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR  # noqa: E402
from core.database.database import get_db  # noqa: E402
from services.core_menu import document  # noqa: E402
from services.mobile import discovery  # noqa: E402

ORCH = Path(__file__).resolve().parents[1]
URL = "/api/menu"
WS = uuid.uuid4()
OTHER_WS = uuid.uuid4()
TIERS = {
    "basic": {"display_name": "Basic", "families": {"nl2sql": False, "team": False}},
    "business": {"display_name": "Business", "families": {"nl2sql": True, "team": True}},
}


@pytest.fixture(autouse=True)
def hosted(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config_module, "PLAN_TIERS", TIERS)


@pytest.fixture
def built(monkeypatch):
    """Each call of the module lookup, by workspace id: a refused caller makes none."""
    calls = []

    def visible(db, ctx):
        calls.append(ctx.workspace_id)
        return ()

    monkeypatch.setattr(document, "visible_modules", visible)
    return calls


def _db(role=None, plans=None) -> MagicMock:
    """A session that answers the gate's membership lookup with ``role``, and the workspace rows."""
    plans = {WS: "business"} if plans is None else plans

    def execute(stmt, params=None):
        res = MagicMock()
        res.fetchone.return_value = (role,) if role and "SELECT wm.role" in str(stmt) else None
        return res

    def get(model, workspace_id):
        return SimpleNamespace(id=workspace_id, plan=plans[workspace_id]) if workspace_id in plans else None

    db = MagicMock()
    db.execute.side_effect = execute
    db.get.side_effect = get
    return db


def _get(user: UserContext, db: MagicMock, auth_type: str = "clerk", workspace_id: uuid.UUID = WS):
    app = FastAPI()
    app.include_router(menu.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=workspace_id, user=user, auth_type=auth_type)
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app, raise_server_exceptions=False).get(URL)


def _member(name: str) -> UserContext:
    return UserContext(id=f"u-{name}", email=f"{name}@example.test", system_role="user",
                       clerk_user_id=f"clerk_{name}")


def _entry_ids(body: dict) -> list:
    return [entry["id"] for section in body["sections"] for entry in section["entries"]]


# --------------------------------------------------------------------------- the route


def test_the_route_carries_the_members_read_gate():
    [route] = [r for r in menu.router.routes if r.path == URL]
    gates = {getattr(dep.call, PERMISSION_MARKER_ATTR) for dep in route.dependant.dependencies
             if hasattr(dep.call, PERMISSION_MARKER_ATTR)}
    assert gates == {"members:read"}
    assert route.methods == {"GET"}


def test_the_route_is_a_plain_def_registered_and_listed():
    from router_manifest import MANIFEST_ROUTERS, RouterSpec

    assert not inspect.iscoroutinefunction(menu.get_menu)
    assert RouterSpec("api.menu") in MANIFEST_ROUTERS
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text(encoding="utf-8"))
    assert {"method": "GET", "path": URL} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])


@pytest.mark.parametrize("role", ["owner", "admin", "editor", "viewer"])
def test_every_workspace_role_reads_the_menu(built, role):
    resp = _get(_member(role), _db(role=role))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["schema"] == "automatos-menu/v1"
    assert "chat" in _entry_ids(body) and "admin" not in _entry_ids(body)
    assert [entry["id"] for entry in body["footer"]] == ["docs", "settings"]
    assert built == [WS]


def test_a_caller_with_no_membership_is_refused(built):
    resp = _get(_member("stranger"), _db(role=None))
    assert resp.status_code == 403, resp.text
    assert resp.json() == {"detail": "Permission denied: members:read"}
    assert built == []


def test_a_server_key_is_refused(built):
    """A server key (``ak_srv_``) is a ``sdk_key`` context: it never holds a workspace role."""
    key = UserContext(id="sdk:7", system_role="service")
    resp = _get(key, _db(role="owner"), auth_type="sdk_key")
    assert resp.status_code == 403, resp.text
    assert resp.json() == {"detail": "Permission denied: members:read"}
    assert built == []


def test_a_workspace_with_no_row_is_a_404(built):
    resp = _get(_member("viewer"), _db(role="viewer", plans={}))
    assert resp.status_code == 404, resp.text
    assert resp.json() == {"detail": "Workspace not found"}


def test_the_callers_own_workspace_decides_over_http(built):
    db = _db(role="viewer", plans={WS: "basic", OTHER_WS: "business"})

    ours = _get(_member("viewer"), db, workspace_id=WS).json()
    theirs = _get(_member("viewer"), db, workspace_id=OTHER_WS).json()

    assert "team" not in _entry_ids(ours) and "team" in _entry_ids(theirs)
    assert built == [WS, OTHER_WS]


# --------------------------------------------------------------------------- discovery (D22)


def test_discovery_maps_menu_and_modules_to_their_routes():
    assert discovery.CAPABILITY_ROUTES["menu"] == ("GET", URL)
    assert discovery.CAPABILITY_ROUTES["modules"] == ("GET", "/api/modules")
    assert "menu" not in discovery.CONFIGURED_CAPABILITIES
    assert "modules" not in discovery.CONFIGURED_CAPABILITIES


@pytest.mark.parametrize("edition", ["saas", "local", "enterprise"])
def test_discovery_offers_menu_and_modules_in_every_edition(monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    offered = discovery.offered_capabilities()
    assert "menu" in offered and "modules" in offered
