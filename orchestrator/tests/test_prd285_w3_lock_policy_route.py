"""PRD-285 US-301 (§5.9): ``GET /api/models/policy`` under a lock on the install's own model server, and
what stays as it was under a Bedrock lock and on an unlocked install.

Under ``ENTERPRISE_LLM_PROVIDER=own_server`` the route answers PRD-284's shape with the provider
``own_server``, plus ``provider_label`` and ``host``: the server's scheme, host and port for a caller
who may read the install's settings (the local edition, or a system admin:
``models_endpoints.may_see_install_host``), null for everyone else. A Bedrock lock answers exactly
PRD-284's shape, and so does an unlocked install.

The Bedrock checks pin the code this story touched (the key refusal sentence, the key resolver, the
decision engine's route, the start-up dispatch, the policy answer) to their PRD-284 behaviour.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api import models_endpoints
from api.user_api_keys import _enforce_install_provider
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.llm import key_resolver, own_server_lock
from core.llm.decisions import engine as decisions
from core.llm.decisions.engine import Dials
from core.llm.model_policy_install import current_install_policy
from core.llm.model_policy_locks import LOCK_FACT_KEYS

PATH = "/api/models/policy"
OWN = "own_server"
CHAT = "gpt-oss-20b"
SECOND = "qwen3-32b"
EMBEDDER = "nomic-embed-text"
NOVA = "amazon.nova-lite-v1:0"
TITAN = "amazon.titan-embed-text-v2:0"
ADDRESS = "https://models.internal.example:8443/openai/v1"
HOST = "https://models.internal.example:8443"
STATIC_BEDROCK_REFUSED = (
    "Static Bedrock API keys are not allowed under an active Bedrock install lock: "
    "this install authenticates to AWS Bedrock exclusively via workload identity."
)


def _caller(system_role: str) -> SimpleNamespace:
    user = SimpleNamespace(id=2, system_role=system_role, email="member@example.com")
    return SimpleNamespace(workspace_id="ws-1", user=user, auth_type="jwt")


def _answer(ctx) -> dict:
    app = FastAPI()
    app.include_router(models_endpoints.router)
    (route,) = [r for r in models_endpoints.router.routes if r.path == PATH]
    for dep in route.dependant.dependencies:
        if hasattr(dep.call, PERMISSION_MARKER_ATTR):
            app.dependency_overrides[dep.call] = lambda: None  # the caller holds agents:read
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    response = TestClient(app).get(PATH)
    assert response.status_code == 200
    body = response.json()
    # The lock facts of PRD-293 US-216 ride beside this shape (test_prd293_us216_lock_reasons.py).
    assert set(LOCK_FACT_KEYS) <= set(body)
    return {key: value for key, value in body.items() if key not in LOCK_FACT_KEYS}


@pytest.fixture
def own_lock(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", f"{CHAT},{SECOND}")
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", CHAT)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", SECOND)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", EMBEDDER)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    return monkeypatch


@pytest.fixture
def bedrock_lock(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "bedrock")
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", NOVA)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", NOVA)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", NOVA)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", TITAN)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    return monkeypatch


def _own_answer(host):
    return {
        "locked": True,
        "provider": OWN,
        "allowed_models": [CHAT, SECOND],
        "default_model": CHAT,
        "system_model": SECOND,
        "embedding_model": EMBEDDER,
        "provider_label": "Your own model server",
        "host": host,
    }


# ── a lock on your own model server ─────────────────────────────────────────


@pytest.mark.parametrize("role", ["admin", "super_admin"])
def test_a_system_admin_sees_the_host(own_lock, role):
    assert _answer(_caller(role)) == _own_answer(HOST)


def test_a_member_gets_the_same_answer_without_the_host(own_lock):
    answer = _answer(_caller("user"))
    assert answer == _own_answer(None)
    assert "models.internal.example" not in str(answer)


def test_on_the_local_edition_the_person_using_the_app_sees_the_host(own_lock):
    own_lock.setattr(config, "AUTH_EDITION", "local")
    assert _answer(_caller("user"))["host"] == HOST


def test_no_address_shows_no_host(own_lock):
    own_lock.setattr(config, "OWN_MODEL_BASE_URL", "")
    assert _answer(_caller("admin"))["host"] is None


def test_the_answer_never_carries_the_key_or_the_path(own_lock):
    own_lock.setattr(config, "OWN_MODEL_API_KEY", "install-" + "example")
    text = str(_answer(_caller("admin")))
    assert "install-example" not in text and "/openai/v1" not in text


# ── a Bedrock lock is as it was ─────────────────────────────────────────────


def test_a_bedrock_lock_answers_prd_284s_shape_for_everyone(bedrock_lock):
    expected = {"locked": True, "provider": "bedrock", "allowed_models": [NOVA], "default_model": NOVA,
                "system_model": NOVA, "embedding_model": TITAN}
    assert _answer(_caller("admin")) == expected
    assert _answer(_caller("user")) == expected
    assert own_server_lock.policy_extras(current_install_policy(), lambda: True) == {}


def test_a_bedrock_lock_keeps_its_key_refusal_its_role_key_and_its_routes(bedrock_lock):
    with pytest.raises(HTTPException) as refused:
        _enforce_install_provider("bedrock")
    assert (refused.value.status_code, refused.value.detail) == (422, STATIC_BEDROCK_REFUSED)

    role_key = SimpleNamespace(api_key=None, source="workload_identity")
    bedrock_lock.setattr(key_resolver, "_role_key", lambda provider, agent, own_key_lookup_failed: role_key)
    bedrock_lock.setattr(key_resolver, "_own_key", lambda *a, **k: pytest.fail("a workspace key was read"))
    assert key_resolver.resolve_provider_key(MagicMock(), "bedrock", workspace_id=uuid4(), agent_name="Auto") \
        is role_key
    assert key_resolver.resolve_provider_key(MagicMock(), OWN, workspace_id=uuid4(), agent_name="Auto") is None

    policy = current_install_policy()
    assert decisions.route_kind(Dials(provider="bedrock", model=NOVA), policy) == decisions.ROUTE_MANAGER
    assert decisions.route_kind(Dials(provider=OWN, model=NOVA), policy) == decisions.ROUTE_REFUSED
    assert decisions.route_kind(Dials(provider="llm"), policy) == decisions.ROUTE_SYSTEM_LLM
    assert policy.expected_embedding_dimension() == 1024
    assert own_server_lock.models_routes_refusal() is None
    assert own_server_lock.locks_to_own_server(policy) is False


# ── an unlocked install is as it was ────────────────────────────────────────


def test_an_unlocked_install_answers_and_resolves_as_before(monkeypatch):
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    assert _answer(_caller("admin")) == {"locked": False, "provider": None, "allowed_models": [],
                                         "default_model": None, "system_model": None, "embedding_model": None}
    for provider in (OWN, "bedrock", "openai"):
        _enforce_install_provider(provider)  # no lock: nothing refused here
    assert own_server_lock.models_routes_refusal() is None
    assert own_server_lock.locks_to_own_server(current_install_policy()) is False

    own_key = key_resolver.ResolvedKey(api_key="workspace-" + "example", source="byok", is_byok=True, provider="openai")
    monkeypatch.setattr(key_resolver, "_own_key", lambda *a, **k: own_key)
    assert key_resolver.resolve_provider_key(MagicMock(), "openai", workspace_id=uuid4(), agent_name="Auto") \
        is own_key
    assert decisions.route_kind(Dials(provider="bedrock", model=NOVA)) == decisions.ROUTE_MANAGER
