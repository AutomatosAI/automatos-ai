"""PRD-285 US-401, §5.9: with the edition's refusal gone, an install model lock still keeps a workspace's own
model server out.

Waves 1 to 3 refused a workspace's own server on every guarded edition, and a lock only ever runs on
``enterprise``, which is guarded: so under a lock the edition's refusal hid a workspace's own server as
well as the lock did. Wave 4 removes the edition's refusal. These tests run on ``enterprise`` with it gone,
under a lock on Bedrock and under a lock on the install's own model server, and show the lock alone holds:

- saving any model key, your own server's included, is a 422, and so is a saved key's Test;
- the routes for a workspace's own server's models are closed (422 under a lock on your own server; under
  a Bedrock lock the list finds no server, 409, and adding a model is the lock's 422);
- a workspace's saved key and override are never read: ``own_key_row`` and ``byok_endpoint`` answer None,
  a manager built from a workspace's key gets no address of its own, and ``serving_workspace`` is None;
- the key a call resolves is never the workspace's.

In-memory SQLite over the real ORM tables (``helpers_prd285_w1_own_server``). No network.
"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.own_server_models as osm
import core.llm.key_resolver as kr
from api import user_api_keys
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.step_up import STEP_UP_MARKER_ATTR
from core.database.database import get_db
from core.llm import own_server_lock
from core.llm import own_server_models as own
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.models.core import UserApiKey
from tests.helpers_prd285_w1_own_server import (
    OWN,
    add_workspace,
    keys_read_as_stored,
    permitted_context,
    sqlite_sessions,
)

PUBLIC = "https://models.example.com/v1"
INSTALL_ADDRESS = "http://models.internal.example:8000/v1"
CHAT = "gpt-oss-20b"
NOVA = "amazon.nova-lite-v1:0"
MODELS = "/api/marketplace/llm/own-server/models"
LOCKS = {
    "bedrock": (NOVA, "amazon.titan-embed-text-v2:0"),
    OWN: (CHAT, "nomic-embed-text"),
}


@pytest.fixture(params=sorted(LOCKS))
def lock(monkeypatch, request):
    """An ``enterprise`` install locked to ``request.param``, with a workspace's own server saved before."""
    model, embedder = LOCKS[request.param]
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", request.param)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", model)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", embedder)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 768)
    keys_read_as_stored(monkeypatch)
    return request.param


@pytest.fixture
def sessions(monkeypatch, lock):
    made = sqlite_sessions()
    monkeypatch.setattr("core.database.database.SessionLocal", made)
    return made


@pytest.fixture
def saved(sessions):
    """A workspace that saved its own server at a public address, with the override on, before the lock."""
    db = sessions()
    workspace_id = add_workspace(db, own_server=True, address=PUBLIC)
    key_id = db.query(UserApiKey).filter(UserApiKey.workspace_id == workspace_id).one().id
    db.close()
    return workspace_id, key_id


def _client(router, sessions, workspace_id) -> TestClient:
    app = FastAPI()
    app.include_router(router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(workspace_id)
    for route in router.routes:
        for dep in getattr(route, "dependant", SimpleNamespace(dependencies=[])).dependencies:
            if hasattr(dep.call, STEP_UP_MARKER_ATTR):
                app.dependency_overrides[dep.call] = lambda: None
    return TestClient(app)


# ── a key is never saved or tested ──────────────────────────────────────────


def test_saving_your_own_server_is_a_422_under_either_lock(lock, sessions):
    client = _client(user_api_keys.router, sessions, uuid4())
    answer = client.post("/api/keys", json={"provider": OWN, "api_key": "", "base_url": PUBLIC})
    assert answer.status_code == 422
    if lock == OWN:
        assert answer.json()["detail"] == own_server_lock.WORKSPACE_KEY_REFUSED
    else:
        assert "install model policy" in answer.json()["detail"]


def test_a_saved_keys_test_is_a_422_under_either_lock(lock, sessions, saved):
    workspace_id, key_id = saved
    answer = _client(user_api_keys.router, sessions, workspace_id).post(f"/api/keys/{key_id}/test")
    assert answer.status_code == 422


# ── the routes for a workspace's own server's models are closed ─────────────


def test_the_own_server_model_routes_stay_closed(lock, sessions, saved):
    workspace_id = saved[0]
    client = _client(osm.router, sessions, workspace_id)

    listed = client.get(f"{MODELS}/available")
    added = client.post(MODELS, json={"model_id": "qwen3-8b", "context_window": 32_768})

    if lock == OWN:
        assert (listed.status_code, added.status_code) == (422, 422)
        assert listed.json()["detail"] == own_server_lock.MODELS_ROUTES_REFUSED
    else:
        assert (listed.status_code, listed.json()["detail"]) == (409, own.NO_SERVER)
        assert added.status_code == 422 and "install model policy" in added.json()["detail"]


# ── a workspace's key is never read, and never carries a call ───────────────


def test_a_workspaces_saved_key_is_never_read(lock, sessions, saved):
    workspace_id = saved[0]
    db = sessions()
    try:
        assert kr.own_key_row(db, OWN, workspace_id) is None
        assert own.serving_workspace(db, workspace_id) is None
        resolved = kr.resolve_provider_key(db, OWN, workspace_id=workspace_id, agent_name="Auto")
    finally:
        db.close()
    assert kr.byok_endpoint(OWN, workspace_id) is None
    if lock == OWN:   # the install's own server, with the no-key placeholder: never the workspace's key
        assert (resolved.is_byok, resolved.base_url, resolved.source) == (False, None, "env")
    else:
        assert resolved is None


def test_a_manager_built_from_a_workspaces_key_gets_no_address_of_its_own(lock, sessions, saved):
    # Even a caller that says the key is the workspace's finds no saved address under a lock.
    manager = LLMManager(config=LLMConfig(provider=LLMProvider.OWN_SERVER, model=CHAT, api_key="example-key"),
                         workspace_id=saved[0], is_byok=True)
    assert (manager.config.base_url, manager.config.endpoint_from_key) == (None, False)
