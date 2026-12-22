"""PRD-285 Wave 1: a fix around your own model server (the route gate is pinned in
``test_prd285_w1_own_server_models_routes.py``).

- **A workspace's own key that cannot be read never falls back to the install's server.** For a
  provider whose calls are never sent elsewhere (``never_rerouted``), when the workspace's own key
  lookup failed, no platform tier answers: the call fails with the no-key sentence instead of going
  to the install's server with the install's key. Every other provider still falls back, as before.

(Its second fix, a workspace created after start-up given the install's own models as
``workspace_models`` rows, is gone with that seeding, PRD-287 US-404: a workspace uses them with no
row, ``test_prd287_w4_no_model_rows``.)

Pure tests: the key tiers are faked.
"""
from __future__ import annotations

import sys
import types

import pytest

import core.llm.key_resolver as kr
from config import config
from core.llm.providers import NO_KEY_PLACEHOLDER
from tests.helpers_prd285_w1_own_server import INSTALL_ADDRESS

OWN = "own_server"
INSTALL_KEY = "install-" + "only-example"
OPENROUTER_KEY = "openrouter-" + "example"


# ── a workspace's unreadable key never falls back to the install's server ──


@pytest.fixture
def install(monkeypatch):
    """The install's own server with its key, an OpenRouter env key, and no other key tier."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", OPENROUTER_KEY, raising=False)
    monkeypatch.setattr("core.llm.install_credentials.install_credential_data", lambda _name: {})
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))


def _own_key_lookup(monkeypatch, *, fails: bool) -> None:
    """The workspace's own key: unreadable (``OwnKeyLookupFailed``) or simply not saved."""
    monkeypatch.setattr(kr, "_byok_key", lambda _db, name, _ws: kr.OwnKeyLookupFailed(provider=name) if fails else None)


def test_an_unreadable_own_key_never_answers_with_the_installs_server(monkeypatch, install):
    _own_key_lookup(monkeypatch, fails=True)

    resolved = kr.resolve_provider_key(None, OWN, workspace_id="ws-1", agent_name="Ledger")

    assert resolved is None and not kr.carries_calls(resolved)


def test_with_no_own_key_saved_the_installs_server_still_answers(monkeypatch, install):
    _own_key_lookup(monkeypatch, fails=False)
    resolved = kr.resolve_provider_key(None, OWN, workspace_id="ws-1", agent_name="Ledger")
    assert (resolved.api_key, resolved.source, resolved.is_byok) == (INSTALL_KEY, "env", False)


def test_with_no_install_key_an_unreadable_own_key_is_not_answered_with_the_placeholder(monkeypatch, install):
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    _own_key_lookup(monkeypatch, fails=True)
    assert kr.resolve_provider_key(None, OWN, workspace_id="ws-1", agent_name="Ledger") is None
    _own_key_lookup(monkeypatch, fails=False)
    assert kr.resolve_provider_key(None, OWN, workspace_id="ws-1").api_key == NO_KEY_PLACEHOLDER


def test_any_other_provider_still_falls_back_after_an_unreadable_own_key(monkeypatch, install):
    _own_key_lookup(monkeypatch, fails=True)
    resolved = kr.resolve_provider_key(None, "openrouter", workspace_id="ws-1", agent_name="Ledger")
    assert (resolved.api_key, resolved.source) == (OPENROUTER_KEY, "env")
