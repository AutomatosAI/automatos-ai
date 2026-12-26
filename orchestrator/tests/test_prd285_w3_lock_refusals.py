"""PRD-285 US-301 (§5.9): what a lock on the install's own model server refuses, and the key it uses.

Under ``ENTERPRISE_LLM_PROVIDER=own_server``:

- saving any model key answers 422: a key for another provider is the lock's refusal (PRD-284), and
  a workspace's own server key (``own_server_lock.WORKSPACE_KEY_REFUSED``) would move its calls off
  the install's server. The platform key route and a stored key's Test answer the same;
- the routes for a workspace's own server's models answer 422 (``MODELS_ROUTES_REFUSED``) before
  anything else: the install's list is the only list;
- the key resolves to ``OWN_MODEL_API_KEY``, or the no-key placeholder when the install names its
  server and no key; a workspace's own key, the operator workspace's and the credential store's are
  never read;
- a model the lock does not list is refused when the client is built and when it is saved on an
  agent or a tier; a listed one runs.

Settings are set on ``config`` for each test; the routes run through a test client over the
in-memory database of ``helpers_prd285_w1_own_server``. No network.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import api.own_server_models as osm
from api import user_api_keys
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.step_up import STEP_UP_MARKER_ATTR
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from core.llm import key_resolver, own_server_lock
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.model_policy import check_model_for_agent
from core.llm.model_policy_install import (
    DisallowedModelError,
    check_install_chat_model,
    check_system_setting_write,
    current_install_policy,
)
from core.llm.providers import NO_KEY_PLACEHOLDER
from tests.helpers_prd285_w1_own_server import (
    add_workspace,
    add_workspace_model,
    keys_read_as_stored,
    permitted_context,
    sqlite_sessions,
)

OWN = "own_server"
CHAT = "gpt-oss-20b"
SECOND = "qwen3-32b"
UNLISTED = "llama-3.3-70b"
EMBEDDER = "nomic-embed-text"
ADDRESS = "http://models.internal.example:8000/v1"
INSTALL_KEY = "install-" + "example"
MODELS = "/api/marketplace/llm/own-server/models"


@pytest.fixture
def own_lock(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", f"{CHAT},{SECOND}")
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", CHAT)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", SECOND)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", EMBEDDER)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 768)
    return monkeypatch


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
            if hasattr(dep.call, PERMISSION_MARKER_ATTR) or hasattr(dep.call, STEP_UP_MARKER_ATTR):
                app.dependency_overrides[dep.call] = lambda: None
    return TestClient(app)


# ── saving a model key ──────────────────────────────────────────────────────


def test_a_workspace_key_for_your_own_server_is_refused_with_its_sentence(own_lock):
    client = _client(user_api_keys.router, sqlite_sessions(), uuid4())
    response = client.post("/api/keys", json={"provider": OWN, "api_key": "", "base_url": "http://10.0.0.5:8000/v1"})
    assert response.status_code == 422
    assert response.json()["detail"] == own_server_lock.WORKSPACE_KEY_REFUSED


@pytest.mark.parametrize("provider", ["openai", "anthropic", "bedrock"])
def test_a_key_for_any_other_provider_is_the_locks_refusal(own_lock, provider):
    client = _client(user_api_keys.router, sqlite_sessions(), uuid4())
    response = client.post("/api/keys", json={"provider": provider, "api_key": "example-key-value"})
    assert response.status_code == 422
    assert "install model policy" in response.json()["detail"]
    assert "locked to 'own_server'" in response.json()["detail"]


def test_the_platform_key_route_refuses_your_own_server_with_422(own_lock):
    client = _client(user_api_keys.router, sqlite_sessions(), uuid4())
    response = client.put("/api/keys/platform", json={"provider": OWN, "api_key": "example-key-value"})
    assert response.status_code == 422
    assert response.json()["detail"] == own_server_lock.WORKSPACE_KEY_REFUSED


def test_every_provider_is_refused_at_the_shared_check(own_lock):
    for provider in (OWN, "openai", "openrouter", "bedrock"):
        with pytest.raises(HTTPException) as refused:
            user_api_keys._enforce_install_provider(provider)
        assert refused.value.status_code == 422


# ── the routes for a workspace's own server's models ────────────────────────


def _model_route_answers(client, row_id):
    return [
        client.get(f"{MODELS}/available"),
        client.post(MODELS, json={"model_id": CHAT, "context_window": 32_768}),
        client.patch(f"{MODELS}/{row_id}", json={"display_name": "Renamed"}),
        client.delete(f"{MODELS}/{row_id}"),
    ]


def test_the_own_server_model_routes_refuse_under_the_lock(own_lock):
    keys_read_as_stored(own_lock)
    sessions = sqlite_sessions()
    db = sessions()
    workspace_id = add_workspace(db, own_server=True)
    row = add_workspace_model(db, workspace_id, CHAT)
    row_id = row.id
    db.close()

    answers = _model_route_answers(_client(osm.router, sessions, workspace_id), row_id)

    assert [answer.status_code for answer in answers] == [422, 422, 422, 422]
    assert all(answer.json()["detail"] == own_server_lock.MODELS_ROUTES_REFUSED for answer in answers)


def test_the_model_routes_refusal_is_this_locks_alone(own_lock):
    assert own_server_lock.models_routes_refusal() == own_server_lock.MODELS_ROUTES_REFUSED
    own_lock.setattr(config, "ENTERPRISE_LLM_PROVIDER", "bedrock")
    assert own_server_lock.models_routes_refusal() is None
    own_lock.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    assert own_server_lock.models_routes_refusal() is None


# ── the key a call uses ─────────────────────────────────────────────────────


@pytest.fixture
def no_other_key(monkeypatch):
    for name in ("_own_key", "_platform_key", "_role_key", "own_key_row", "byok_endpoint"):
        monkeypatch.setattr(key_resolver, name, lambda *a, **k: pytest.fail("a key the lock does not allow was read"))


def test_the_installs_key_is_used(own_lock, no_other_key):
    own_lock.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)
    resolved = key_resolver.resolve_provider_key(MagicMock(), OWN, workspace_id=uuid4(), agent_name="Auto")
    assert (resolved.api_key, resolved.source, resolved.is_byok, resolved.provider) == (INSTALL_KEY, "env", False, OWN)


def test_no_key_on_a_named_server_is_the_placeholder(own_lock, no_other_key):
    resolved = key_resolver.resolve_provider_key(MagicMock(), OWN, workspace_id=uuid4(), agent_name="Auto")
    assert (resolved.api_key, resolved.source, resolved.is_byok) == (NO_KEY_PLACEHOLDER, "env", False)


def test_no_address_and_no_key_resolves_to_nothing(own_lock, no_other_key):
    own_lock.setattr(config, "OWN_MODEL_BASE_URL", "")
    assert key_resolver.resolve_provider_key(MagicMock(), OWN, workspace_id=uuid4(), agent_name="Auto") is None


@pytest.mark.parametrize("provider", ["openai", "anthropic", "openrouter", "bedrock"])
def test_any_other_provider_resolves_to_no_key(own_lock, no_other_key, provider):
    own_lock.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)
    assert key_resolver.resolve_provider_key(MagicMock(), provider, workspace_id=uuid4(), agent_name="Auto") is None


# ── a model the lock does not list ──────────────────────────────────────────


def test_an_unlisted_model_is_refused_when_the_client_is_built(own_lock):
    with pytest.raises(DisallowedModelError):
        LLMManager._create_provider(LLMConfig(provider=LLMProvider.OWN_SERVER, model=UNLISTED, api_key="k",
                                              base_url=ADDRESS))
    with pytest.raises(DisallowedModelError):
        LLMManager._create_provider(LLMConfig(provider=LLMProvider.OPENAI, model=CHAT, api_key="k"))


def test_a_listed_model_runs(own_lock):
    built = object()
    with patch("core.llm.manager.OpenAICompatibleProvider", return_value=built) as client:
        provider = LLMManager._create_provider(LLMConfig(provider=LLMProvider.OWN_SERVER, model=CHAT, api_key="k",
                                                         base_url=ADDRESS))
    assert provider is built
    client.assert_called_once()
    assert check_install_chat_model(OWN, SECOND) == (True, "allowed")


def test_an_unlisted_model_is_refused_on_an_agent(own_lock):
    db = MagicMock()
    db.query.side_effect = AssertionError("the lock decides before any lookup")
    for seat in (True, False):
        allowed, reason = check_model_for_agent(db, uuid4(), UNLISTED, orchestrator_seat=seat, provider=OWN)
        assert allowed is False and UNLISTED in reason and "install model policy" in reason

    from api.agent_model_config import _refuse_a_model_the_policy_bars  # the model-config save's check

    agent = SimpleNamespace(is_system_agent=False, slug="analyst-1")
    model_row = SimpleNamespace(provider=OWN, serving_provider=OWN)
    with pytest.raises(HTTPException) as refused:
        _refuse_a_model_the_policy_bars(db, uuid4(), agent, model_row, UNLISTED)
    assert refused.value.status_code == 422


@pytest.mark.parametrize("category,key,value,allowed", [
    ("orchestrator_llm", "provider", OWN, True),
    ("orchestrator_llm", "model", CHAT, True),
    ("orchestrator_llm", "model", UNLISTED, False),
    ("orchestrator_llm", "provider", "openrouter", False),
    ("system_llm", "model", SECOND, True),
    ("system_llm", "provider", "bedrock", False),
    ("decision_engine", "provider", OWN, True),
    ("decision_engine", "provider", "bedrock", False),
    ("memory", "distill_model", UNLISTED, False),
    ("memory", "distill_provider", OWN, True),
    ("content_creation", "blog_cover_provider", "openrouter", False),
    ("embeddings", "provider", OWN, True),
    ("embeddings", "model", EMBEDDER, True),
    ("embeddings", "model", "text-embedding-3-small", False),
    ("embeddings", "dimensions", "768", True),
    ("embeddings", "dimensions", "1024", False),
])
def test_a_tier_or_caller_setting_is_held_to_the_list(own_lock, category, key, value, allowed):
    assert check_system_setting_write(category, key, value)[0] is allowed


def test_the_locks_embedding_size_is_the_declared_one(own_lock):
    assert current_install_policy().expected_embedding_dimension() == 768
    own_lock.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 0)
    assert current_install_policy().expected_embedding_dimension() is None
