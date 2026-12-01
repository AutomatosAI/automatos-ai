"""PRD-285 Wave 1: two fixes around your own model server (the route gate is pinned in
``test_prd285_w1_own_server_models_routes.py``).

- **A workspace's own key that cannot be read never falls back to the install's server.** For a
  provider whose calls are never sent elsewhere (``never_rerouted``), when the workspace's own key
  lookup failed, no platform tier answers: the call fails with the no-key sentence instead of going
  to the install's server with the install's key. Every other provider still falls back, as before.
- **A workspace created after start-up gets the install's models.** Provisioning installs the
  install's own ``own_server`` rows (active, no workspace) for the new workspace, idempotently,
  never a workspace's own row or an inactive one, and a failure there never breaks the seeding.

Pure tests: the key tiers are faked; the catalogue is an in-memory SQLite database
(``helpers_prd285_w1_own_server``).
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

import core.llm.key_resolver as kr
import services.workspace_model_seeding as seeding
from config import config
from core.llm import own_server_models as own
from core.llm.providers import NO_KEY_PLACEHOLDER
from core.models.core import LLMModel, WorkspaceModel
from tests.helpers_prd285_w1_own_server import (
    INSTALL_ADDRESS,
    add_install_model,
    add_workspace,
    add_workspace_model,
    sqlite_sessions,
)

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
    monkeypatch.setitem(sys.modules, "core.credentials.resolver", types.SimpleNamespace(
        get_credential_resolver=lambda: SimpleNamespace(get_credential_field=lambda *a, **k: None)))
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


# ── a new workspace gets the install's own-server models ───────────────────


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    session = sqlite_sessions()()
    yield session
    session.close()


def _installed(db, workspace_id) -> dict:
    db.expire_all()
    rows = (db.query(LLMModel.model_id, WorkspaceModel.source)
            .join(WorkspaceModel, WorkspaceModel.model_id == LLMModel.id)
            .filter(WorkspaceModel.workspace_id == workspace_id).all())
    return {model_id: source for model_id, source in rows}


def _base_model(db, model_id="openai/gpt-4o-mini") -> LLMModel:
    row = LLMModel(provider="openrouter", serving_provider="openrouter", model_id=model_id, display_name=model_id,
                   context_window=128_000, max_output_tokens=4_096, input_cost_per_1k_tokens=0.001,
                   output_cost_per_1k_tokens=0.001, status=own.ACTIVE, sourcing="aggregator", is_default=True)
    db.add(row)
    db.commit()
    return row


def test_a_new_workspace_gets_the_installs_own_server_models_and_only_those(db):
    _base_model(db)
    add_install_model(db, "gpt-oss-20b")
    add_install_model(db, "qwen3-8b")
    add_install_model(db, "retired-model", status=own.INACTIVE)
    other = add_workspace(db, own_server=True, name="Other")
    add_workspace_model(db, other, "someone-elses-model")
    workspace = add_workspace(db, name="New")

    primary = seeding.seed_workspace_models(db, workspace)
    db.commit()

    assert primary == "openai/gpt-4o-mini"  # the primary is still a base model, never your own server's
    assert _installed(db, workspace) == {"openai/gpt-4o-mini": "default", "gpt-oss-20b": "admin", "qwen3-8b": "admin"}


def test_installing_the_installs_models_again_adds_nothing(db):
    add_install_model(db, "gpt-oss-20b")
    workspace = add_workspace(db, name="New")

    seeding.seed_workspace_models(db, workspace)
    db.commit()
    seeding.seed_workspace_models(db, workspace)
    db.commit()

    assert db.query(WorkspaceModel).filter(WorkspaceModel.workspace_id == workspace).count() == 1


def test_with_only_the_installs_own_models_the_workspace_still_gets_them(db):
    add_install_model(db, "gpt-oss-20b")
    workspace = add_workspace(db, name="New")

    assert seeding.seed_workspace_models(db, workspace) is None  # no base model: no primary
    db.commit()

    assert _installed(db, workspace) == {"gpt-oss-20b": "admin"}


def test_a_failure_installing_the_installs_models_never_breaks_the_seeding(monkeypatch, db):
    _base_model(db)
    add_install_model(db, "gpt-oss-20b")
    workspace = add_workspace(db, name="New")

    def _broken(*_args):
        raise RuntimeError("database hiccup")

    monkeypatch.setattr(own, "rows_for_server", _broken)

    assert seeding.install_own_server_models(db, workspace, set()) == 0
    assert seeding.seed_workspace_models(db, workspace) == "openai/gpt-4o-mini"
    db.commit()
    assert _installed(db, workspace) == {"openai/gpt-4o-mini": "default"}
