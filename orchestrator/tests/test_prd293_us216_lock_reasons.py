"""PRD-293 US-216: ``GET /api/models/policy`` says why a control on Settings → Models is locked.

For each control the operator's model policy can lock, the answer carries ``{locked, reason}``, and it
carries one plain fact, ``workspace_keys_allowed``. Each control is held here to the server check that
refuses its write, in every state (no lock, a Bedrock lock, a lock on the install's own model server,
keys kept to the install, and both), so the screen and the server cannot disagree. Where two rules
refuse the same write, the reason is the one the server gives first. Reading the facts changes nothing
the policy enforces.

Through the real router (a FastAPI app with the request context and the permission overridden); no
database, no network.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Dict, Optional

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api import models_endpoints
from api.user_api_keys import _enforce_install_provider, key_save_refusal
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.llm import model_policy_locks as locks
from core.llm.model_policy_install import (
    byok_override_refusal,
    check_system_setting_write,
    current_install_policy,
    unlocked_policy_dict,
)
from core.llm.providers import WORKSPACE_KEYS_REFUSED

PATH = "/api/models/policy"
NOVA = "amazon.nova-lite-v1:0"
TITAN = "amazon.titan-embed-text-v2:0"
OWN_CHAT = "gpt-oss-20b"
OWN_EMBEDDER = "nomic-embed-text"
OWN_ADDRESS = "https://models.internal.example:8443/openai/v1"
# A provider and models no lock here allows.
OTHER_PROVIDER = "openai"
OTHER_MODEL = "gpt-4o"
OTHER_EMBEDDER = "text-embedding-3-small"
BEDROCK_NAME = "AWS Bedrock"
OWN_SERVER_NAME = "Your own model server"
CALLER_EMAIL = "member@example.com"

# (lock provider, keys allowed) for each state.
STATES = {
    "unlocked": ("", True),
    "bedrock": ("bedrock", True),
    "own_server": ("own_server", True),
    "keys_kept": ("", False),
    "keys_kept_and_bedrock": ("bedrock", False),
}


def _set_state(monkeypatch, state: str) -> None:
    provider, keys_allowed = STATES[state]
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", keys_allowed)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", OWN_ADDRESS)
    if provider == "bedrock":
        monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
        monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", NOVA)
        monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", NOVA)
        monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", NOVA)
        monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", TITAN)
    elif provider == "own_server":
        monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
        monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", OWN_CHAT)
        monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", OWN_CHAT)
        monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", OWN_CHAT)
        monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", OWN_EMBEDDER)


def _answer(system_role: str = "user") -> dict:
    app = FastAPI()
    app.include_router(models_endpoints.router)
    (route,) = [r for r in models_endpoints.router.routes if r.path == PATH]
    for dep in route.dependant.dependencies:
        if hasattr(dep.call, PERMISSION_MARKER_ATTR):
            app.dependency_overrides[dep.call] = lambda: None  # the caller holds agents:read
    user = SimpleNamespace(id=2, system_role=system_role, email=CALLER_EMAIL)
    app.dependency_overrides[get_request_context_hybrid] = lambda: SimpleNamespace(
        workspace_id="ws-1", user=user, auth_type="jwt"
    )
    response = TestClient(app).get(PATH)
    assert response.status_code == 200
    return response.json()


# ── the server's own refusal of each control's write ──────────────────────────


def _setting_refusal(category: str, key: str, value: str) -> Optional[str]:
    allowed, reason = check_system_setting_write(category, key, value)
    return None if allowed else reason


def _install_key_refusal() -> Optional[str]:
    """``PUT /api/keys/platform``'s policy check for a provider key."""
    try:
        _enforce_install_provider(OTHER_PROVIDER)
    except HTTPException as refused:
        return str(refused.detail)
    return None


SERVER_REFUSALS: Dict[str, Callable[[], Optional[str]]] = {
    locks.CONTROL_PROVIDER: lambda: _setting_refusal("orchestrator_llm", "provider", OTHER_PROVIDER),
    locks.CONTROL_MODEL: lambda: _setting_refusal("orchestrator_llm", "model", OTHER_MODEL),
    locks.CONTROL_EMBEDDINGS: lambda: _setting_refusal("embeddings", "model", OTHER_EMBEDDER),
    locks.CONTROL_INSTALL_KEYS: _install_key_refusal,
    locks.CONTROL_WORKSPACE_KEYS: lambda: key_save_refusal(OTHER_PROVIDER),
    locks.CONTROL_USE_OWN_KEY: lambda: byok_override_refusal(OTHER_PROVIDER, True, current_install_policy()),
}


def _server_refusals() -> Dict[str, Optional[str]]:
    return {control: refusal() for control, refusal in SERVER_REFUSALS.items()}


def _locked_by_lock(name: str) -> Dict[str, str]:
    return {
        locks.CONTROL_PROVIDER: locks.LOCKED_PROVIDER.format(provider=name),
        locks.CONTROL_MODEL: locks.LOCKED_MODEL,
        locks.CONTROL_EMBEDDINGS: locks.LOCKED_EMBEDDINGS,
        locks.CONTROL_INSTALL_KEYS: locks.LOCKED_INSTALL_KEYS.format(provider=name),
        locks.CONTROL_WORKSPACE_KEYS: locks.LOCKED_WORKSPACE_KEYS.format(provider=name),
        locks.CONTROL_USE_OWN_KEY: locks.LOCKED_USE_OWN_KEY.format(provider=name),
    }


KEPT = {locks.CONTROL_WORKSPACE_KEYS: locks.KEPT_WORKSPACE_KEYS, locks.CONTROL_USE_OWN_KEY: locks.KEPT_USE_OWN_KEY}
EXPECTED_REASONS = {
    "unlocked": {},
    "bedrock": _locked_by_lock(BEDROCK_NAME),
    "own_server": _locked_by_lock(OWN_SERVER_NAME),
    "keys_kept": KEPT,
    "keys_kept_and_bedrock": {**_locked_by_lock(BEDROCK_NAME), **KEPT},
}


# ── the facts ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("state", sorted(STATES))
def test_each_control_says_whether_it_is_locked_and_why(monkeypatch, state):
    _set_state(monkeypatch, state)
    controls = _answer()["controls"]
    assert set(controls) == set(locks.CONTROLS)
    for control in locks.CONTROLS:
        reason = EXPECTED_REASONS[state].get(control)
        assert controls[control] == {"locked": reason is not None, "reason": reason}, control


@pytest.mark.parametrize("state", sorted(STATES))
def test_the_screen_and_the_server_agree_on_every_control(monkeypatch, state):
    _set_state(monkeypatch, state)
    controls = _answer()["controls"]
    refusals = _server_refusals()
    for control in locks.CONTROLS:
        assert controls[control]["locked"] is (refusals[control] is not None), control


@pytest.mark.parametrize("control", locks.CONTROLS)
def test_each_write_is_refused_with_the_policy_on_and_runs_with_it_off(monkeypatch, control):
    _set_state(monkeypatch, "bedrock")
    assert SERVER_REFUSALS[control]() is not None
    _set_state(monkeypatch, "unlocked")
    assert SERVER_REFUSALS[control]() is None


@pytest.mark.parametrize("control", [locks.CONTROL_WORKSPACE_KEYS, locks.CONTROL_USE_OWN_KEY])
def test_keys_kept_to_the_install_refuses_its_two_writes_first(monkeypatch, control):
    _set_state(monkeypatch, "keys_kept")
    assert SERVER_REFUSALS[control]() == WORKSPACE_KEYS_REFUSED
    _set_state(monkeypatch, "keys_kept_and_bedrock")
    assert SERVER_REFUSALS[control]() == WORKSPACE_KEYS_REFUSED  # the server's first refusal, so the reason's
    assert _answer()["controls"][control]["reason"] == KEPT[control]


def test_the_keys_fact_in_both_states(monkeypatch):
    _set_state(monkeypatch, "unlocked")
    assert _answer()["workspace_keys_allowed"] is True
    _set_state(monkeypatch, "keys_kept")
    assert _answer()["workspace_keys_allowed"] is False


@pytest.mark.parametrize("state", ["bedrock", "own_server", "keys_kept_and_bedrock"])
def test_every_reason_names_the_operator_and_no_person(monkeypatch, state):
    _set_state(monkeypatch, state)
    for fact in _answer("admin")["controls"].values():
        assert fact["reason"].startswith("The operator ")
        assert CALLER_EMAIL not in fact["reason"] and "member" not in fact["reason"]


@pytest.mark.parametrize("role", ["user", "admin"])
def test_every_caller_who_may_read_the_policy_gets_the_same_facts(monkeypatch, role):
    _set_state(monkeypatch, "keys_kept_and_bedrock")
    answer = _answer(role)
    assert answer["controls"] == _answer("super_admin")["controls"]
    assert answer["workspace_keys_allowed"] is False


# ── nothing the policy enforces changes ───────────────────────────────────────


@pytest.mark.parametrize("state", sorted(STATES))
def test_reading_the_facts_changes_nothing_the_policy_enforces(monkeypatch, state):
    _set_state(monkeypatch, state)
    before = _server_refusals()
    answer = _answer()
    assert _server_refusals() == before
    policy = current_install_policy()
    shape = {key: value for key, value in answer.items() if key not in locks.LOCK_FACT_KEYS}
    expected = unlocked_policy_dict() if policy is None else policy.to_public_dict()
    assert {key: shape[key] for key in expected} == expected
