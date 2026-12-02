"""PRD-288 Wave 2 (§10.3, D29, D16): the gate on a built-in route, over HTTP.

The throwaway module (``tests/fixtures/throwaway_built_in_module``) is loaded and its routes mounted on a small
app built here; its package (a manifest naming its two pages) is stored and switched on in a workspace.

* A member of a workspace where the module is on reaches the GET; a viewer is refused the POST by the route's
  permission gate (403, naming the key ``acme.throwaway:write``); an editor makes it.
* 404, with the sentence that the module is not on in this workspace: switched off, never switched on (another
  workspace), its package removed from the install, and its code missing from this build (not loaded).
* While read-only (a provider registered through the entitlement registry's test seam, put back after) the GET
  answers and the POST is refused (403) with the reason.
* A server key reaches no built-in route: the real request-context dependency refuses even the module's own
  minted key (401, the route never runs), and a context that says it is a server key is refused by the gate (403).
* A context that spans every workspace (``admin_all_workspaces``) is refused by the gate (403), with the sentence
  that a module's routes work in one workspace, even for an owner where the module is on.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the request context stands in
for the caller except where the server key is sent for real. The global app and registry are left as found.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from config import config
from core.auth import hybrid
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from services.module_host import entitlement, switching
from services.module_host.built_in import gate, loader
from services.module_host.built_in.registry import REGISTRY
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.packages import Actor, PackageRequest, add_package, package_of, remove_package
from tests import helpers_prd288_w1_modules as h
from tests.fixtures import throwaway_built_in_module as throwaway

PACKAGE = "tests.fixtures.throwaway_built_in_module"
MID = throwaway.MODULE_ID
THINGS = "/api/m/acme/throwaway/things"
NOT_ON = gate.NOT_ON.format(module=MID)
ENDED = "The contract for this module has ended."
SCREENS = {"socket": "screens", "form": "built-in", "pages": [
    {"id": "overview", "path": "", "label": "Overview", "menu": True},
    {"id": "incidents", "path": "incidents", "label": "Incidents", "menu": True},
]}


def _registry(answer: Answer) -> ProviderRegistry:
    registry = ProviderRegistry()
    registry.register_provider("contract", lambda session, workspace_id, manifest: answer)
    return registry


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    # Core's default allows only data modules; the contract here allows this one (put back by monkeypatch).
    monkeypatch.setattr(entitlement, "REGISTRY", _registry(Answer(allowed=True)))
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def loaded():
    """The throwaway module loaded into an empty registry; the registry found is put back after."""
    previous = REGISTRY.reset_for_tests()
    loader.load_built_in_modules([PACKAGE])
    yield REGISTRY
    REGISTRY.reset_for_tests(previous)


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def module(db, ws, owner, loaded):
    """The package stored and switched on in ``ws``: ``SimpleNamespace(package, key)``."""
    raw = h.manifest(MID, parts=[SCREENS], permissions=[f"{MID}:read", f"{MID}:write"])
    actor = Actor(workspace_id=ws, user_id=owner[1])
    package = add_package(db, PackageRequest(module_id=MID, manifest=raw, files={}), actor)
    switched = switching.switch_on(db, actor, package, h.SCOPES)
    assert switched.state.present.value and switched.state.on.value
    return SimpleNamespace(package=package, key=switched.key, actor=actor)


@pytest.fixture
def client_for(db, loaded):
    """A client on a small app with the built-in routes mounted, ``ctx`` standing in for the caller."""
    app = FastAPI()
    loader.mount_built_in_routes(app)
    app.dependency_overrides[get_db] = lambda: db

    def make(ctx) -> TestClient:
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        return TestClient(app, raise_server_exceptions=False)

    return make


def _as(db, ws, role, client_for) -> TestClient:
    return client_for(h.member(db, ws, role)[0])


# --------------------------------------------------------------------------- on


def test_a_member_where_the_module_is_on_reaches_the_get(db, ws, module, client_for):
    answer = _as(db, ws, "viewer", client_for).get(THINGS)
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"module": MID, "workspace_id": str(ws), "things": []}


def test_a_viewer_is_refused_the_post_by_its_permission_gate(db, ws, module, client_for):
    answer = _as(db, ws, "viewer", client_for).post(THINGS)
    assert answer.status_code == 403, answer.text
    assert answer.json()["detail"] == gate.PERMISSION_DENIED.format(key=f"{MID}:write")


def test_an_editor_makes_the_post(db, ws, module, client_for):
    answer = _as(db, ws, "editor", client_for).post(THINGS)
    assert answer.status_code == 201, answer.text
    assert answer.json()["made"] is True


def test_a_caller_with_no_role_in_the_workspace_is_refused(db, ws, module, client_for):
    answer = client_for(h.member(db, ws, None)[0]).get(THINGS)
    assert answer.status_code == 403, answer.text
    assert answer.json()["detail"] == gate.PERMISSION_DENIED.format(key=f"{MID}:read")


# --------------------------------------------------------------------------- not on: 404


def test_switched_off_it_is_404(db, ws, module, client_for):
    switching.switch_off(db, module.actor, package_of(db, MID))
    answer = _as(db, ws, "owner", client_for).get(THINGS)
    assert (answer.status_code, answer.json()["detail"]) == (404, NOT_ON)


def test_another_workspace_gets_404(db, module, client_for):
    other = h.workspace(db)
    for method in ("get", "post"):
        answer = getattr(_as(db, other, "owner", client_for), method)(THINGS)
        assert (answer.status_code, answer.json()["detail"]) == (404, NOT_ON)


def test_its_package_removed_from_the_install_it_is_404(db, ws, module, client_for):
    assert remove_package(db, MID, module.actor) is True
    answer = _as(db, ws, "owner", client_for).get(THINGS)
    assert (answer.status_code, answer.json()["detail"]) == (404, NOT_ON)


def test_its_code_missing_from_this_build_it_is_404(db, ws, module, client_for):
    client = _as(db, ws, "owner", client_for)
    REGISTRY.reset_for_tests()  # the routes stay mounted on this app; the build no longer has the module
    answer = client.get(THINGS)
    assert (answer.status_code, answer.json()["detail"]) == (404, NOT_ON)


# --------------------------------------------------------------------------- read-only


def test_while_read_only_reads_answer_and_writes_are_refused_with_the_reason(db, ws, module, client_for,
                                                                             monkeypatch):
    monkeypatch.setattr(entitlement, "REGISTRY", _registry(Answer(allowed=True, read_only=True, reason=ENDED)))
    client = _as(db, ws, "editor", client_for)

    assert client.get(THINGS).status_code == 200
    answer = client.post(THINGS)
    assert answer.status_code == 403, answer.text
    assert answer.json()["detail"] == gate.READ_ONLY.format(module=MID, reason=ENDED)


def test_not_allowed_any_more_it_is_404(db, ws, module, client_for, monkeypatch):
    monkeypatch.setattr(entitlement, "REGISTRY", _registry(Answer(allowed=False, reason=ENDED)))
    answer = _as(db, ws, "owner", client_for).get(THINGS)
    assert (answer.status_code, answer.json()["detail"]) == (404, NOT_ON)


# --------------------------------------------------------------------------- a server key


def test_a_context_that_is_a_server_key_is_refused_by_the_gate(db, ws, module, client_for):
    answer = client_for(h.server_key(ws)).get(THINGS)
    assert (answer.status_code, answer.json()["detail"]) == (403, gate.SERVER_KEY)


def test_a_context_that_spans_every_workspace_is_refused_by_the_gate(db, ws, module, client_for):
    ctx = replace(h.member(db, ws, "owner")[0], admin_all_workspaces=True)
    for method in ("get", "post"):
        answer = getattr(client_for(ctx), method)(THINGS)
        assert (answer.status_code, answer.json()["detail"]) == (403, gate.ALL_WORKSPACES)


class _NoClerk:
    """A Clerk that verifies no token, as Clerk verifies no server key."""

    def verify_token(self, token):
        return None


def test_the_module_s_own_server_key_never_passes_the_request_context(db, ws, module, loaded, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "REQUIRE_AUTH", True)
    monkeypatch.setattr(hybrid, "SessionLocal", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(hybrid, "get_clerk_auth", lambda: _NoClerk())
    app = FastAPI()
    loader.mount_built_in_routes(app)
    app.dependency_overrides[get_db] = lambda: db  # the real request-context dependency: no override for it
    client = TestClient(app, raise_server_exceptions=False)
    headers = {"Authorization": f"Bearer {module.key.secret}", "X-Workspace-ID": str(ws)}

    for method in ("get", "post"):
        answer = getattr(client, method)(THINGS, headers=headers)
        assert answer.status_code == 401, answer.text
        assert "things" not in answer.json() and "made" not in answer.json()
