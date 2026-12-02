"""PRD-287 US-106 (§4.1 "Keys kept to the install", D14) — ``WORKSPACE_KEYS_ALLOWED``.

On, which is the default, nothing changes. Off:

- ``POST /api/keys`` and ``POST /api/keys/{id}/test`` answer 422 with the reason, and save nothing;
- switching a "use my key" switch on is refused through ``PUT /api/workspaces/current/byok-preferences``
  and through Auto's ``platform_update_workspace_settings`` (the one rule both ask); switching one off is
  allowed;
- ``own_key_row`` answers None, so ``resolve_provider_key`` never uses a workspace's own key and the
  callable rule never offers it; a key saved earlier is kept, not deleted;
- ``GET /api/keys/providers`` says so (``workspace_keys``), for the screens to hide "Add a key".

In-memory SQLite over the real ORM tables (``helpers_prd285_w1_own_server``); the key's encryption is faked.
No network: no key is ever checked against a provider here.
"""
from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import core.llm.key_resolver as kr
from api import user_api_keys
from api.workspace_keys_gate import refuse_when_keys_kept_to_install
from api.workspaces import save_byok_preferences
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import providers as registry
from core.llm.model_policy_install import byok_override_refusal
from core.models.core import UserApiKey
from core.models.workspaces import Workspace
from modules.tools.discovery.handlers_workspace import update_workspace_settings
from services import provider_access
from tests.helpers_prd285_w1_own_server import add_workspace, keys_read_as_stored, permitted_context, sqlite_sessions

SAVED_KEY = "sk-saved-before-0001"


@pytest.fixture
def install(monkeypatch):
    """A local install, no lock, no install key: only a workspace's own key could answer."""
    for spec in registry.REGISTRY.values():
        if spec.env_key:
            monkeypatch.setattr(config, spec.env_key, "", raising=False)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))
    monkeypatch.setitem(sys.modules, "core.credentials.resolver", types.SimpleNamespace(
        get_credential_resolver=lambda: SimpleNamespace(get_credential_field=lambda *a, **k: None)))
    monkeypatch.setattr(provider_access, "operator_workspace_slugs", lambda _db: [])
    monkeypatch.setattr(provider_access, "credential_store_slugs", lambda _db, _slugs: [])
    keys_read_as_stored(monkeypatch)
    return monkeypatch


def _allowed(monkeypatch, on: bool) -> None:
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", on)


@pytest.fixture
def saved(install):
    """A workspace that saved an OpenAI key and switched it on, before the install kept keys to itself."""
    sessions = sqlite_sessions()
    db = sessions()
    workspace_id = add_workspace(db)
    db.get(Workspace, workspace_id).settings = {"byok_overrides": {"openai": True}}
    row = UserApiKey(workspace_id=workspace_id, provider="openai", encrypted_key=SAVED_KEY,
                     display_name="My OpenAI Key", is_active=True)
    db.add(row)
    db.commit()
    key_id = row.id
    db.close()
    return SimpleNamespace(sessions=sessions, workspace_id=workspace_id, key_id=key_id)


def _client(sessions, workspace_id) -> TestClient:
    app = FastAPI()
    app.include_router(user_api_keys.router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(workspace_id)
    return TestClient(app)


def _rows(saved) -> list:
    db = saved.sessions()
    try:
        return [(row.provider, row.is_active) for row in db.query(UserApiKey).all()]
    finally:
        db.close()


class _OneWorkspace:
    """A session holding one workspace (``test_prd285_w3_fix_workspace_overrides.py``'s)."""

    def __init__(self, settings: dict):
        self.workspace = SimpleNamespace(id=uuid4(), settings=settings)
        self.commits = 0

    def query(self, _model):
        return self

    def filter(self, *_conditions):
        return self

    def first(self):
        return self.workspace

    def get(self, _workspace_id):
        return self.workspace

    def commit(self):
        self.commits += 1

    def rollback(self):
        return None


def _save_switches(db: _OneWorkspace, overrides: dict) -> dict:
    return save_byok_preferences(payload={"byok_overrides": overrides},
                                 ctx=SimpleNamespace(workspace_id=db.workspace.id), db=db)


# ── on, the default: nothing changes ────────────────────────────────────────


def test_the_setting_is_on_unless_set():
    assert type(config).WORKSPACE_KEYS_ALLOWED is True  # no such variable in the test environment


def test_on_nothing_is_refused_and_the_workspaces_own_key_is_used(saved, install):
    _allowed(install, True)
    install.setattr("sqlalchemy.orm.attributes.flag_modified", lambda *_a, **_k: None)

    refuse_when_keys_kept_to_install()
    assert byok_override_refusal("openai", True, None) is None
    assert _save_switches(_OneWorkspace({}), {"openai": True}) == {"status": "saved", "byok_overrides": {"openai": True}}
    assert registry.public_registry()["workspace_keys"] is True
    db = saved.sessions()
    try:
        resolved = kr.resolve_provider_key(db, "openai", workspace_id=saved.workspace_id, agent_name="Auto")
        assert (resolved.api_key, resolved.is_byok) == (SAVED_KEY, True)
        access = provider_access.workspace_provider_access(db, saved.workspace_id)["openai"]
        assert (access.is_callable, access.lane) == (True, provider_access.LANE_OWN_KEY)
    finally:
        db.close()


# ── off ─────────────────────────────────────────────────────────────────────


def test_off_saving_a_key_is_refused_with_the_reason_and_saves_nothing(saved, install):
    _allowed(install, False)
    before = _rows(saved)

    answer = _client(saved.sessions, saved.workspace_id).post(
        "/api/keys", json={"provider": "anthropic", "api_key": "sk-ant-example-0001"})

    assert answer.status_code == 422
    assert answer.json()["detail"] == registry.WORKSPACE_KEYS_REFUSED
    assert _rows(saved) == before


def test_off_testing_a_saved_key_is_refused_and_the_key_is_kept(saved, install):
    _allowed(install, False)

    answer = _client(saved.sessions, saved.workspace_id).post(f"/api/keys/{saved.key_id}/test")

    assert answer.status_code == 422
    assert answer.json()["detail"] == registry.WORKSPACE_KEYS_REFUSED
    assert _rows(saved) == [("openai", True)]


def test_off_switching_a_switch_on_is_refused_and_switching_one_off_is_allowed(install):
    _allowed(install, False)
    install.setattr("sqlalchemy.orm.attributes.flag_modified", lambda *_a, **_k: None)
    db = _OneWorkspace({"byok_overrides": {"openai": True}})

    with pytest.raises(HTTPException) as refused:
        _save_switches(db, {"anthropic": True})
    assert (refused.value.status_code, refused.value.detail) == (422, registry.WORKSPACE_KEYS_REFUSED)
    assert db.commits == 0

    assert _save_switches(db, {"openai": False}) == {"status": "saved", "byok_overrides": {"openai": False}}


def test_off_auto_cannot_switch_a_switch_on_either(install):
    _allowed(install, False)
    db = _OneWorkspace({"byok_overrides": {}})

    out = asyncio.run(update_workspace_settings(db, db.workspace.id,
                                                {"key": "byok_overrides", "value": {"openai": True}}))

    assert out == {"success": False, "error": registry.WORKSPACE_KEYS_REFUSED}
    assert db.workspace.settings == {"byok_overrides": {}} and db.commits == 0


def test_off_a_call_never_uses_the_workspaces_own_key(saved, install):
    _allowed(install, False)
    db = saved.sessions()
    try:
        assert kr.own_key_row(db, "openai", saved.workspace_id) is None
        assert kr.resolve_provider_key(db, "openai", workspace_id=saved.workspace_id, agent_name="Auto") is None
        install.setattr(config, "OPENAI_API_KEY", "install-openai-key")
        resolved = kr.resolve_provider_key(db, "openai", workspace_id=saved.workspace_id, agent_name="Auto")
        assert (resolved.api_key, resolved.is_byok) == ("install-openai-key", False)
        access = provider_access.workspace_provider_access(db, saved.workspace_id)["openai"]
        assert (access.lane, access.pays) == (provider_access.LANE_ENV, provider_access.PAYS_INSTALL_KEY)
    finally:
        db.close()
    assert _rows(saved) == [("openai", True)]


def test_off_the_registry_tells_the_screens(install):
    _allowed(install, False)

    assert registry.public_registry()["workspace_keys"] is False
    with pytest.raises(HTTPException) as refused:
        refuse_when_keys_kept_to_install()
    assert refused.value.status_code == 422
