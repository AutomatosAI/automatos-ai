"""PRD-285 US-203: ``GET /api/models/where-calls-go`` answers only someone who may read the
install's own settings.

The list is the install's own settings: providers, model names, which keys are set and the model
server's host. They are the operator's. On the local edition the person using the app runs the
server, so they are theirs; on any edition a system admin reads them. Every other member who
passes the route's workspace gate gets a 403 with a plain sentence and nothing from the list.
A caller who gets through always sees the host.

The route's workspace gate is stood in for here (each test is about who gets through the
install-settings check, not the workspace gate, which ``test_prd285_w2_where_calls_go.py`` covers).
"""
from __future__ import annotations

import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import models_endpoints
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from tests.helpers_prd285_w2_call_map import an_install

PATH = "/api/models/where-calls-go"
ADDRESS = "http://10.0.0.5:8000/v1"
HOST = "http://10.0.0.5:8000"
WORKSPACE = "ws-1"
REFUSED = {"detail": models_endpoints.WHERE_CALLS_GO_REFUSED}


def _caller(system_role: str) -> types.SimpleNamespace:
    user = types.SimpleNamespace(id=2, system_role=system_role, email="member@example.com")
    return types.SimpleNamespace(workspace_id=WORKSPACE, user=user, auth_type="jwt")


def _client(ctx) -> TestClient:
    app = FastAPI()
    app.include_router(models_endpoints.router)
    (route,) = [r for r in models_endpoints.router.routes if r.path == PATH]
    for dep in route.dependant.dependencies:
        if hasattr(dep.call, PERMISSION_MARKER_ATTR):
            app.dependency_overrides[dep.call] = lambda: None   # the member holds agents:read
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


@pytest.fixture
def server_set(monkeypatch):
    an_install(monkeypatch, {})
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    return monkeypatch


def _own_server(ctx):
    response = _client(ctx).get(PATH)
    assert response.status_code == 200
    return response.json()["own_server"]


def _refused(ctx):
    response = _client(ctx).get(PATH)
    assert response.status_code == 403
    assert response.json() == REFUSED
    assert "callers" not in response.text and HOST not in response.text


def test_on_enterprise_an_ordinary_member_is_refused(server_set):
    server_set.setattr(config, "AUTH_EDITION", "enterprise")
    _refused(_caller("user"))


def test_on_enterprise_a_system_admin_sees_the_host(server_set):
    server_set.setattr(config, "AUTH_EDITION", "enterprise")
    assert _own_server(_caller("admin")) == {"configured": True, "host": HOST}
    assert _own_server(_caller("super_admin")) == {"configured": True, "host": HOST}


def test_on_saas_an_ordinary_member_is_refused(server_set):
    server_set.setattr(config, "AUTH_EDITION", "saas")
    _refused(_caller("user"))


def test_on_local_the_host_is_returned(server_set):
    server_set.setattr(config, "AUTH_EDITION", "local")
    assert _own_server(_caller("user")) == {"configured": True, "host": HOST}


def test_a_caller_with_no_user_is_refused_off_local(server_set):
    server_set.setattr(config, "AUTH_EDITION", "enterprise")
    _refused(types.SimpleNamespace(workspace_id=WORKSPACE, user=None, auth_type="api_key"))


def test_a_refused_caller_reads_no_setting(server_set, monkeypatch):
    server_set.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr("core.llm.call_map.where_calls_go", lambda: pytest.fail("the list was read"))
    _refused(_caller("user"))
