"""PRD-287 (§4.1, D14) — the readers that count or read a workspace's own key ask the resolver's rule.

``core.llm.key_resolver.own_keys_readable`` is False under an install model lock and with
``WORKSPACE_KEYS_ALLOWED`` off: no call then uses a workspace's own key. These readers agree:

- the Analytics credit card's OpenRouter key (``api.llm_analytics._resolve_openrouter_key``) reads the
  workspace's key through the resolver (``key_resolver.own_key``): not while keys are kept to the
  install, and not with its "use my key" switch off;
- web search's OpenRouter availability (``services.web_search.openrouter_key_available``) and the
  onboarding report's ``llm_key_valid`` (``services.capability_report``) do not count a saved key then;
- ``services.credits.routing.has_own_keys`` answers False then, so ``background_allowed`` treats an
  unfunded workspace with a switch left on as unfunded.

In-memory SQLite over the real ORM tables (``helpers_prd285_w1_own_server``); the key's encryption is
faked. No network.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api import llm_analytics
from config import config
from core.llm import model_policy_install
from core.llm import providers as registry
from core.models.core import UserApiKey
from core.models.workspaces import Workspace
from services import capability_report, web_search
from services.credits import routing
from tests.helpers_prd285_w1_own_server import add_workspace, keys_read_as_stored, sqlite_sessions

SAVED_KEY = "workspace-openrouter-key-for-tests"


@pytest.fixture
def install(monkeypatch):
    """A hosted install with no lock and no install key: only a workspace's own key could answer."""
    for spec in registry.REGISTRY.values():
        if spec.env_key:
            monkeypatch.setattr(config, spec.env_key, "", raising=False)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))
    keys_read_as_stored(monkeypatch)
    return monkeypatch


@pytest.fixture
def saved(install):
    """A workspace with an active OpenRouter key of its own, its switch on."""
    db = sqlite_sessions()()
    workspace_id = add_workspace(db)
    db.get(Workspace, workspace_id).settings = {"byok_overrides": {"openrouter": True}}
    db.add(UserApiKey(workspace_id=workspace_id, provider="openrouter", encrypted_key=SAVED_KEY,
                      display_name="My OpenRouter Key", is_active=True))
    db.commit()
    yield SimpleNamespace(db=db, workspace_id=workspace_id)
    db.close()


def _keys_kept_to_install(monkeypatch) -> None:
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)


def _locked(monkeypatch) -> None:
    """An install model lock that still allows OpenRouter: only the own-key rule can say no."""
    lock = SimpleNamespace(provider="openrouter", allows_provider=lambda _provider: True)
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: lock)


def _card_key(saved) -> str:
    return llm_analytics._resolve_openrouter_key(saved.workspace_id, saved.db, byok_only=True)


# ── the Analytics credit card ───────────────────────────────────────────────


def test_the_card_reads_the_workspaces_own_key_while_a_call_would(saved):
    assert _card_key(saved) == SAVED_KEY


@pytest.mark.parametrize("closed", [_keys_kept_to_install, _locked], ids=["keys-kept-to-install", "install-lock"])
def test_the_card_never_reads_the_workspaces_key_where_no_call_would(saved, monkeypatch, closed):
    closed(monkeypatch)

    with pytest.raises(HTTPException) as refused:
        _card_key(saved)

    assert refused.value.status_code == 404


def test_the_card_never_reads_a_key_whose_switch_is_off(saved):
    saved.db.get(Workspace, saved.workspace_id).settings = {"byok_overrides": {"openrouter": False}}
    saved.db.commit()

    with pytest.raises(HTTPException) as refused:
        _card_key(saved)

    assert refused.value.status_code == 404


# ── web search and the onboarding report ────────────────────────────────────


def test_a_saved_key_counts_for_search_and_onboarding_while_keys_are_read(saved):
    assert web_search.openrouter_key_available(saved.db, saved.workspace_id) is True
    assert capability_report.onboarding_capabilities(saved.db, workspace_id=saved.workspace_id)["llm_key_valid"]


@pytest.mark.parametrize("closed", [_keys_kept_to_install, _locked], ids=["keys-kept-to-install", "install-lock"])
def test_a_saved_key_counts_for_neither_where_no_call_would_use_it(saved, monkeypatch, closed):
    closed(monkeypatch)

    assert web_search.openrouter_key_available(saved.db, saved.workspace_id) is False
    report = capability_report.onboarding_capabilities(saved.db, workspace_id=saved.workspace_id)
    assert report["llm_key_valid"] is False


# ── own keys for credits ────────────────────────────────────────────────────


_SWITCHED_ON = SimpleNamespace(settings={"byok_overrides": {"openrouter": True}})


def test_a_switch_on_counts_as_own_keys_while_keys_are_read(install):
    assert routing.has_own_keys(_SWITCHED_ON) is True


@pytest.mark.parametrize("closed", [_keys_kept_to_install, _locked], ids=["keys-kept-to-install", "install-lock"])
def test_a_switch_left_on_is_no_own_key_where_no_call_would_use_it(install, closed):
    closed(install)

    assert routing.has_own_keys(_SWITCHED_ON) is False


class _OneWorkspace:
    """A session whose ``query(Workspace).get`` answers one workspace."""

    def __init__(self, workspace) -> None:
        self._workspace = workspace

    def query(self, *_a):
        return self

    def get(self, *_a):
        return self._workspace


def test_an_unfunded_workspace_with_a_switch_left_on_runs_no_background_work_while_keys_are_kept(install):
    unfunded = routing.Funding(routing.FUNDED_BY_CREDITS, spendable=0)
    install.setattr(routing, "workspace_funding", lambda *_a, **_k: unfunded)
    db = _OneWorkspace(_SWITCHED_ON)
    assert routing.background_allowed(db, "ws-1") is True

    _keys_kept_to_install(install)

    assert routing.background_allowed(db, "ws-1") is False
