"""PRD-284 US-302, PRD-285 §5.9: a workspace's own key and its own-key override count for nothing under
an install lock.

- ``own_server_models.serving_workspace`` read a workspace's saved ``own_server`` key and its override.
  Under any install lock it now answers None (the install's server) with no lookup, so a key or an
  override saved before the lock picks none of that workspace's rows. Since Wave 4 (§5.12) no edition
  hides a workspace's own server any more, so the lock alone keeps it out: these tests run on the
  unguarded ``local`` edition and on ``enterprise``, where the lock lives, to show it.
- Auto's ``platform_update_workspace_settings`` (the ``byok_overrides`` branch) switched an override on
  with no check, beside the route's ``_enforce_byok_install_lock``. Both now ask one rule,
  ``model_policy_install.byok_override_refusal``: under any lock, switching on is refused with the
  route's sentence; switching off is allowed; an unlocked install is unchanged.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from config import config
from core.llm import own_server_models as own
from core.llm.model_policy_install import BYOK_OVERRIDE_REFUSED, byok_override_refusal
from modules.tools.discovery.handlers_workspace import update_workspace_settings
from tests.helpers_prd285_w1_own_server import add_workspace, sqlite_sessions

LOCKS = {
    "bedrock": ("amazon.nova-lite-v1:0", "amazon.titan-embed-text-v2:0"),
    "own_server": ("gpt-oss-20b", "nomic-embed-text"),
    "": ("", ""),
}


def _lock(monkeypatch, provider: str) -> None:
    model, embedder = LOCKS[provider]
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", model)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", embedder)


# ── which server serves a workspace ─────────────────────────────────────────


@pytest.fixture(params=["local", "enterprise"])
def db(monkeypatch, request):
    monkeypatch.setattr(config, "AUTH_EDITION", request.param)   # unguarded, and guarded: neither hides the key
    session = sqlite_sessions()()
    try:
        yield session
    finally:
        session.close()


def test_unlocked_a_workspace_with_its_own_server_is_served_by_it(db, monkeypatch):
    _lock(monkeypatch, "")
    workspace = add_workspace(db, own_server=True)
    assert own.serving_workspace(db, workspace) == workspace


@pytest.mark.parametrize("provider", ["bedrock", "own_server"])
def test_under_any_lock_a_workspaces_own_server_counts_for_nothing(db, monkeypatch, provider):
    _lock(monkeypatch, provider)
    workspace = add_workspace(db, own_server=True)
    monkeypatch.setattr("core.llm.key_resolver.own_key_row",
                        lambda *_a, **_k: pytest.fail("the workspace's key was read under a lock"))

    assert own.serving_workspace(db, workspace) is None


# ── the own-key override: one rule, two doors ───────────────────────────────


class _OneWorkspace:
    """A session holding one workspace."""

    def __init__(self, settings: dict):
        self.workspace = SimpleNamespace(id=uuid4(), settings=settings)
        self.commits = 0

    def query(self, _model):
        return self

    def filter(self, *_conditions):
        return self

    def first(self):
        return self.workspace

    def commit(self):
        self.commits += 1

    def rollback(self):
        return None


def _tool(db: _OneWorkspace, overrides: dict) -> dict:
    return asyncio.run(update_workspace_settings(db, db.workspace.id, {"key": "byok_overrides", "value": overrides}))


@pytest.mark.parametrize("provider", ["bedrock", "own_server"])
@pytest.mark.parametrize("override", ["openrouter", "bedrock", "own_server"])
def test_auto_cannot_switch_an_override_on_under_either_lock(monkeypatch, provider, override):
    _lock(monkeypatch, provider)
    db = _OneWorkspace({"byok_overrides": {}})

    out = _tool(db, {override: True})

    assert out == {"success": False, "error": BYOK_OVERRIDE_REFUSED.format(provider=override, locked=provider)}
    assert db.workspace.settings == {"byok_overrides": {}} and db.commits == 0


@pytest.mark.parametrize("provider", ["bedrock", "own_server"])
def test_auto_can_switch_a_stale_override_off_under_either_lock(monkeypatch, provider):
    _lock(monkeypatch, provider)
    db = _OneWorkspace({"byok_overrides": {"openrouter": True, provider: True}})

    out = _tool(db, {provider: False, "not_a_provider": True})

    assert out["success"] is True and out["ignored"] == ["not_a_provider"]
    assert db.workspace.settings["byok_overrides"] == {"openrouter": True, provider: False}
    assert db.commits == 1


def test_unlocked_auto_switches_overrides_on_as_before(monkeypatch):
    _lock(monkeypatch, "")
    db = _OneWorkspace({})

    out = _tool(db, {"openrouter": True, "own_server": True})

    assert out["success"] is True
    assert db.workspace.settings["byok_overrides"] == {"openrouter": True, "own_server": True}


@pytest.mark.parametrize("provider", ["bedrock", "own_server"])
def test_the_route_and_the_tool_give_the_same_sentence(monkeypatch, provider):
    from fastapi import HTTPException

    from api.workspaces import _enforce_byok_install_lock

    _lock(monkeypatch, provider)
    with pytest.raises(HTTPException) as refused:
        _enforce_byok_install_lock("openrouter", True)
    assert refused.value.status_code == 422
    assert refused.value.detail == _tool(_OneWorkspace({}), {"openrouter": True})["error"]


def test_the_rule_refuses_only_switching_on_under_a_lock():
    lock = SimpleNamespace(provider="own_server")
    assert byok_override_refusal("openrouter", True, lock) == \
        "BYOK override for provider 'openrouter' cannot be enabled while this install's model policy is locked " \
        "to 'own_server'."
    assert byok_override_refusal("openrouter", False, lock) is None
    assert byok_override_refusal("openrouter", True, None) is None
