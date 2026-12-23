"""PRD-288 Wave 1 (§9.3, US-101, D24): the four routes, ``api/modules.py`` and ``api/module_packages.py``.

* ``GET /api/modules`` and ``GET /api/modules/{module_id}``: any member (``members:read``) reads the rows
  of their own workspace; a caller with no role and a server key are 403; an unknown module is 404.
* ``PUT`` and ``DELETE /api/modules/{module_id}/package``: a system admin (and the local operator)
  adds, replaces and removes a package; a workspace owner, admin or editor whose system role is
  ``user`` is 403, as is a server key; the gate runs before the fresh sign-in check, which refuses a
  system admin without one in the hosted edition. A path id other than the manifest's, a manifest that
  does not read, and a body of the wrong shape are 422; nothing is stored. Two requests adding the same
  new module at the same moment: the second is a 409 with a sentence, and the first's package stays.
* All four are plain ``def``, mounted from ``router_manifest.py`` and in ``reports/route-manifest.json``.

Real Postgres, in a transaction rolled back at the end; the request context stands in for the caller.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import module_packages as packages_api
from api import modules as modules_api
from config import config
from core.auth import step_up
from core.auth.hybrid import get_request_context_hybrid
from core.auth.super_admin import SYSTEM_ADMIN_ONLY, require_system_admin
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from core.models.module_host import WorkspaceModule
from router_manifest import MANIFEST_ROUTERS, RouterSpec
from services.module_host import entitlement, packages, states
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor, PackageRequest, add_package, package_of
from tests import helpers_prd288_w1_modules as h

ORCH = Path(__file__).resolve().parents[1]
MODULES = "/api/modules"
PACKAGE_PATH = "/api/modules/{module_id}/package"
# The routes that carry the fresh sign-in check; test_prd261_c1_wire.py pins the app-wide set.
PACKAGE_STEP_UP_ROUTES = {("PUT", PACKAGE_PATH), ("DELETE", PACKAGE_PATH)}
# Switching a module on mints its key (test_prd288_w1_switching.py), so it carries the check too.
# Rotating a module's key mints a new service key (test_module_key_rotation.py), so it carries the check too.
# PRD-290 US-103: replacing a copy with its newer default adds what the newer document links, as switching on does.
MODULE_STEP_UP_ROUTES = PACKAGE_STEP_UP_ROUTES | {("POST", "/api/modules/{module_id}/on"),
                                                  ("POST", "/api/modules/{module_id}/key/rotate"),
                                                  ("POST", "/api/modules/{module_id}/defaults/{kind}/{key}/replace")}
FOUR_ROUTES = {("GET", MODULES), ("GET", "/api/modules/{module_id}"), *PACKAGE_STEP_UP_ROUTES}
ROW_KEYS = ["id", "name", "description", "icon", "version", "publisher", "reviewed", "href", "state", "present",
            "allowed", "on", "read_only", "visible", "core_version", "needs", "parts", "permissions", "scopes",
            "key", "install_request", "contact", "brings", "newer_defaults", "packs_waiting_credential"]


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def client_for(db):
    """A client on both routers, with ``ctx`` standing in for the request context."""

    def make(ctx) -> TestClient:
        app = FastAPI()
        app.include_router(modules_api.router)
        app.include_router(packages_api.router)
        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        return TestClient(app)

    return make


def _package_url(mid: str) -> str:
    return f"{MODULES}/{mid}/package"


def _body(raw, files=None, **extra):
    return {"manifest": raw, "files": files or {}, **extra}


def _seed(db, ws, mid=None):
    raw = h.manifest(mid or h.module_id())
    return add_package(db, PackageRequest(module_id=raw["module"]["id"], manifest=raw,
                                          files=h.files_of(raw, h.ALL_TEXTS)), Actor(workspace_id=ws, user_id=None))


def _admin(db, ws, role="owner"):
    return h.member(db, ws, role, system_role="admin")[0]


# --------------------------------------------------------------------------- the routes' shape


def test_the_four_routes_are_plain_def_mounted_and_in_the_manifest():
    for handler in (modules_api.list_modules, modules_api.read_module,
                    packages_api.put_module_package, packages_api.delete_module_package):
        assert not inspect.iscoroutinefunction(handler), handler.__name__
    assert RouterSpec("api.modules") in MANIFEST_ROUTERS
    assert RouterSpec("api.module_packages") in MANIFEST_ROUTERS
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text())
    listed = {(route["method"], route["path"]) for route in manifest["routes"]}
    assert FOUR_ROUTES <= listed
    assert manifest["route_count"] == len(manifest["routes"])


def _route(router, method, path):
    return next(r for r in router.routes if r.path == path and method in r.methods)


def test_the_reads_need_members_read_and_the_package_routes_the_admin_then_a_fresh_sign_in():
    for path in (MODULES, "/api/modules/{module_id}"):
        gate = _route(modules_api.router, "GET", path).dependencies[0].dependency
        assert getattr(gate, PERMISSION_MARKER_ATTR) == "members:read"
    for method in ("PUT", "DELETE"):
        gates = [d.dependency for d in _route(packages_api.router, method, PACKAGE_PATH).dependencies]
        assert gates[0] is require_system_admin
        assert getattr(gates[1], step_up.STEP_UP_MARKER_ATTR) == config.STEP_UP_MAX_AGE_MINUTES
        assert "_require_admin(ctx" in inspect.getsource(_route(packages_api.router, method, PACKAGE_PATH).endpoint)


# --------------------------------------------------------------------------- reading


@pytest.mark.parametrize("role", ["owner", "admin", "editor", "viewer"])
def test_any_member_reads_the_list_and_one_module(db, ws, client_for, role):
    package = _seed(db, ws)
    client = client_for(h.member(db, ws, role)[0])

    listed = client.get(MODULES)
    assert listed.status_code == 200
    rows = {row["id"]: row for row in listed.json()["modules"]}
    assert list(rows[package.module_id]) == ROW_KEYS
    assert rows[package.module_id]["state"] == states.OFF

    one = client.get(f"{MODULES}/{package.module_id}")
    assert one.status_code == 200 and one.json() == rows[package.module_id]


def test_each_workspace_reads_its_own_choice(db, ws, client_for):
    package = _seed(db, ws)
    other = h.workspace(db)
    db.merge(WorkspaceModule(workspace_id=ws, module_id=package.module_id, is_on=True))
    db.commit()

    mine = client_for(h.member(db, ws, "viewer")[0]).get(f"{MODULES}/{package.module_id}").json()
    theirs = client_for(h.member(db, other, "viewer")[0]).get(f"{MODULES}/{package.module_id}").json()
    assert (mine["state"], mine["on"]["value"]) == (states.ON, True)
    assert (theirs["state"], theirs["on"]["value"]) == (states.OFF, False)


@pytest.mark.parametrize("module_id", ["acme.unknown", "not a module id"])
def test_a_module_the_install_does_not_know_is_404(db, ws, client_for, module_id):
    answer = client_for(h.member(db, ws, "viewer")[0]).get(f"{MODULES}/{module_id}")
    assert answer.status_code == 404 and answer.json()["detail"] == modules_api.UNKNOWN_MODULE


def test_a_caller_with_no_role_reads_nothing(db, ws, client_for):
    package = _seed(db, ws)
    client = client_for(h.member(db, ws, None)[0])
    assert client.get(MODULES).status_code == 403
    assert client.get(f"{MODULES}/{package.module_id}").status_code == 403


def test_a_server_key_is_refused_on_all_four_routes(db, ws, client_for):
    package = _seed(db, ws)
    client = client_for(h.server_key(ws))
    raw = h.manifest(h.module_id())
    assert client.get(MODULES).status_code == 403
    assert client.get(f"{MODULES}/{package.module_id}").status_code == 403
    assert client.put(_package_url(raw["module"]["id"]), json=_body(raw)).status_code == 403
    assert client.delete(_package_url(package.module_id)).status_code == 403
    db.expire_all()
    assert package_of(db, raw["module"]["id"]) is None and package_of(db, package.module_id) is not None


# --------------------------------------------------------------------------- the operator's packages


def test_a_system_admin_adds_replaces_and_removes_a_package(db, ws, client_for):
    client = client_for(_admin(db, ws))
    mid = h.module_id()
    raw = h.manifest(mid)

    added = client.put(_package_url(mid), json=_body(raw, h.files_of(raw, h.ALL_TEXTS)))
    assert added.status_code == 200
    assert list(added.json()) == ROW_KEYS and (added.json()["id"], added.json()["state"]) == (mid, states.OFF)

    replaced = client.put(_package_url(mid), json=_body(h.manifest(mid, version="0.2.0")))
    assert replaced.status_code == 200 and replaced.json()["state"] == states.NOT_PRESENT
    db.expire_all()
    assert package_of(db, mid).version == "0.2.0"

    removed = client.delete(_package_url(mid))
    assert removed.status_code == 200 and removed.json() == {"removed": mid}
    db.expire_all()
    assert package_of(db, mid) is None
    assert client.delete(_package_url(mid)).status_code == 404
    assert client.get(f"{MODULES}/{mid}").status_code == 404


def test_the_local_operator_adds_a_manifest_alone_and_the_module_is_known_not_present(db, ws, client_for):
    mid = h.module_id()
    answer = client_for(h.operator(db, ws)).put(_package_url(mid), json=_body(h.manifest(mid)))
    assert answer.status_code == 200 and answer.json()["state"] == states.NOT_PRESENT


@pytest.mark.parametrize("role", ["owner", "admin", "editor"])
def test_a_workspace_role_without_a_system_role_cannot_change_a_package(db, ws, client_for, role):
    kept = _seed(db, ws)
    client = client_for(h.member(db, ws, role)[0])
    mid = h.module_id()

    put = client.put(_package_url(mid), json=_body(h.manifest(mid)))
    removed = client.delete(_package_url(kept.module_id))
    assert (put.status_code, put.json()["detail"]) == (403, SYSTEM_ADMIN_ONLY)
    assert (removed.status_code, removed.json()["detail"]) == (403, SYSTEM_ADMIN_ONLY)
    db.expire_all()
    assert package_of(db, mid) is None and package_of(db, kept.module_id) is not None


def test_in_the_hosted_edition_the_gate_runs_before_the_fresh_sign_in_check(db, ws, client_for, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    mid = h.module_id()

    editor = client_for(h.member(db, ws, "editor")[0]).put(_package_url(mid), json=_body(h.manifest(mid)))
    assert (editor.status_code, editor.json()["detail"]) == (403, SYSTEM_ADMIN_ONLY)

    stale = client_for(_admin(db, ws)).put(_package_url(mid), json=_body(h.manifest(mid)))
    assert stale.status_code == 403 and stale.json()["detail"] != SYSTEM_ADMIN_ONLY
    db.expire_all()
    assert package_of(db, mid) is None


def test_a_path_id_other_than_the_manifest_s_is_422_and_stores_nothing(db, ws, client_for):
    mid, elsewhere = h.module_id(), h.module_id()
    answer = client_for(_admin(db, ws)).put(_package_url(elsewhere), json=_body(h.manifest(mid)))
    assert answer.status_code == 422 and mid in answer.json()["detail"]
    db.expire_all()
    assert package_of(db, mid) is None and package_of(db, elsewhere) is None


def test_a_manifest_that_does_not_read_is_422_with_its_message(db, ws, client_for):
    mid = h.module_id()
    answer = client_for(_admin(db, ws)).put(_package_url(mid), json=_body({"bundle": 1, "type": "module"}))
    assert answer.status_code == 422
    assert isinstance(answer.json()["detail"], str) and answer.json()["detail"]
    db.expire_all()
    assert package_of(db, mid) is None


def test_a_body_without_a_manifest_is_422(db, ws, client_for):
    answer = client_for(_admin(db, ws)).put(_package_url(h.module_id()), json={"files": {}})
    assert answer.status_code == 422


def test_a_second_request_adding_the_same_new_module_at_the_same_moment_is_409(db, ws, client_for, monkeypatch):
    client = client_for(_admin(db, ws))
    mid = h.module_id()
    assert client.put(_package_url(mid), json=_body(h.manifest(mid))).status_code == 200
    db.expunge_all()  # the second request's session never saw the first's row
    monkeypatch.setattr(packages, "locked_package", lambda session, module_id, share: None)  # nor found it

    answer = client.put(_package_url(mid), json=_body(h.manifest(mid, version="0.2.0")))

    assert (answer.status_code, answer.json()["detail"]) == (409, packages.ADDED_AT_ONCE.format(module=mid))
    db.expire_all()
    assert package_of(db, mid).version == "0.1.0"
