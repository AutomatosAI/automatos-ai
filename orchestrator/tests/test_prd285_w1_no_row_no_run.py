"""PRD-285 US-103 (§5.5 rule 1): no row, no run.

A call to your own model server for a model with no active row for the server that receives it is
refused before a client is built, with a sentence that says where to add the model:

- a workspace whose calls go to its own server (``endpoint_from_key``) counts only its own rows,
  so a model only the install's list (``OWN_MODEL_MODELS``) names is refused;
- a call to the install's server counts only the install's rows (no workspace);
- an inactive row is no row; a found row is remembered for a short while, a missing one is not;
- a name alone never selects a workspace's own row, in the catalogue or the registry.

The check reads the database through ``own_server_models._open_session``, pointed here at an
in-memory SQLite database (``helpers_prd285_w1_own_server``).
"""
from __future__ import annotations

import asyncio

import pytest

from config import config
from core.llm import own_server_models as own
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.providers import NO_KEY_PLACEHOLDER
from tests.helpers_prd285_w1_own_server import (
    INSTALL_ADDRESS,
    SAVED,
    add_install_model,
    add_priced_model,
    add_workspace,
    add_workspace_model,
    forget_every_check,
    keys_read_as_stored,
    sqlite_sessions,
)

MODEL = "gpt-oss-20b"
MESSAGES = [{"role": "user", "content": "hi"}]


class _ClientBuilt(Exception):
    """Raised where the client would be built: the check let the call through."""


@pytest.fixture
def sessions(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    factory = sqlite_sessions()
    monkeypatch.setattr(own, "_open_session", factory)
    monkeypatch.setattr("services.credits.gate.before_platform_call", lambda **_kw: None)

    def _no_client(_config):
        raise _ClientBuilt()

    monkeypatch.setattr(LLMManager, "_create_provider", staticmethod(_no_client))
    return factory


@pytest.fixture
def db(sessions):
    session = sessions()
    yield session
    session.close()


def _manager(workspace_id, *, on_workspace_server: bool) -> LLMManager:
    """The manager a call builds: with ``on_workspace_server`` the address came with the workspace's key."""
    llm_config = LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=NO_KEY_PLACEHOLDER,
                           base_url=SAVED if on_workspace_server else None, endpoint_from_key=on_workspace_server)
    return LLMManager(config=llm_config, workspace_id=workspace_id)


def _refused(manager: LLMManager) -> str:
    with pytest.raises(own.ModelNotAdded) as refused:
        manager.generate_response_sync(MESSAGES)
    assert manager.provider is None  # no client was built
    return str(refused.value)


def _ran(manager: LLMManager) -> bool:
    with pytest.raises(_ClientBuilt):
        manager.generate_response_sync(MESSAGES)
    return True


# ── a workspace on its own server ──────────────────────────────────────────


def test_a_model_only_the_installs_list_names_is_refused_on_a_workspaces_own_server(db):
    workspace = add_workspace(db, own_server=True)
    add_install_model(db, MODEL)

    sentence = _refused(_manager(workspace, on_workspace_server=True))

    assert sentence == own.not_added_sentence(MODEL, True)
    assert "Settings → Models → Your own model server → Models" in sentence


def test_a_model_the_workspace_added_runs_on_its_own_server(db):
    workspace = add_workspace(db, own_server=True)
    add_workspace_model(db, workspace, MODEL)
    assert _ran(_manager(workspace, on_workspace_server=True))


def test_another_workspaces_row_does_not_count(db):
    owner = add_workspace(db, own_server=True, name="Owner")
    add_workspace_model(db, owner, MODEL)
    caller = add_workspace(db, own_server=True)
    assert _refused(_manager(caller, on_workspace_server=True)) == own.not_added_sentence(MODEL, True)


def test_the_async_path_is_refused_before_a_client_too(db):
    workspace = add_workspace(db, own_server=True)
    manager = _manager(workspace, on_workspace_server=True)
    with pytest.raises(own.ModelNotAdded):
        asyncio.run(manager.generate_response(MESSAGES))
    assert manager.provider is None


# ── the install's server ───────────────────────────────────────────────────


def test_a_model_with_no_install_row_is_refused_on_the_installs_server(db):
    workspace = add_workspace(db)
    add_workspace_model(db, add_workspace(db, own_server=True, name="Owner"), MODEL)  # a workspace's, not the install's
    add_priced_model(db, MODEL)  # the same name on another route is no row either

    sentence = _refused(_manager(workspace, on_workspace_server=False))

    assert sentence == own.not_added_sentence(MODEL, False) and "OWN_MODEL_MODELS" in sentence


def test_an_install_model_runs_on_the_installs_server(db):
    add_install_model(db, MODEL)
    assert _ran(_manager(add_workspace(db), on_workspace_server=False))
    assert _ran(_manager(None, on_workspace_server=False))  # a call with no workspace: the install's rows


def test_an_inactive_install_row_is_no_row(db):
    add_install_model(db, MODEL, status=own.INACTIVE)
    assert _refused(_manager(add_workspace(db), on_workspace_server=False)) == own.not_added_sentence(MODEL, False)


def test_a_workspace_server_call_with_no_workspace_is_refused():
    llm_config = LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=NO_KEY_PLACEHOLDER,
                           base_url=SAVED, endpoint_from_key=True)
    with pytest.raises(own.ModelNotAdded):
        own.refuse_a_model_not_added(llm_config, None)


# ── other providers, the cache, a failed lookup ────────────────────────────


def test_another_provider_is_never_looked_up(monkeypatch):
    monkeypatch.setattr(own, "_open_session", lambda: pytest.fail("the database was read"))
    own.refuse_a_model_not_added(LLMConfig(provider=LLMProvider.OPENROUTER, model=MODEL), "ws")


def test_a_found_row_is_remembered_and_forgotten_on_change(monkeypatch, sessions, db):
    workspace = add_workspace(db, own_server=True)
    add_workspace_model(db, workspace, MODEL)
    reads = []
    monkeypatch.setattr(own, "_open_session", lambda: reads.append(1) or sessions())
    llm_config = _manager(workspace, on_workspace_server=True).config

    own.refuse_a_model_not_added(llm_config, workspace)
    own.refuse_a_model_not_added(llm_config, workspace)
    assert len(reads) == 1
    own.forget(workspace, MODEL)
    own.refuse_a_model_not_added(llm_config, workspace)
    assert len(reads) == 2


def test_a_missing_row_is_not_remembered(monkeypatch, sessions, db):
    workspace = add_workspace(db, own_server=True)
    llm_config = _manager(workspace, on_workspace_server=True).config
    with pytest.raises(own.ModelNotAdded):
        own.refuse_a_model_not_added(llm_config, workspace)
    add_workspace_model(db, workspace, MODEL)  # added now: the next call runs
    own.refuse_a_model_not_added(llm_config, workspace)


def test_a_failed_lookup_refuses_the_call(monkeypatch):
    def _broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(own, "_open_session", _broken)
    monkeypatch.setattr(own, "_found", {})
    llm_config = LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=NO_KEY_PLACEHOLDER)
    with pytest.raises(own.ModelNotAdded, match="could not be checked"):
        own.refuse_a_model_not_added(llm_config, None)


# ── a name alone never selects a workspace's own row ───────────────────────


def test_a_name_alone_never_selects_a_workspaces_own_row(db):
    from api.llm_marketplace import _find_route, route_for_workspace
    from core.llm.model_registry import ModelRegistry

    owner = add_workspace(db, own_server=True, name="Owner")
    add_workspace_model(db, owner, MODEL)
    caller = add_workspace(db)

    assert _find_route(db, MODEL) is None
    assert _find_route(db, MODEL, "own_server") is None  # no workspace: the install's rows only
    assert route_for_workspace(db, MODEL, "own_server", caller) is None
    assert route_for_workspace(db, MODEL, "own_server", owner).workspace_id == owner
    assert ModelRegistry(db).get_model(MODEL) is None
