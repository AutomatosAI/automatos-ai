"""PRD-285 US-202 (§5.11): the spoken model on your own model server.

``SPOKEN_MODE_PROVIDER=own_server`` sends a spoken turn to your own model server, on
``SPOKEN_MODE_MODEL`` as the server names it. Pinned here:

- the model is a row on the server that serves the turn: the install's server, or the workspace's
  own when it saved one; the turn answers there, on that model and that server's address;
- with no row for that server (none at all, or a row only the other server has) the turn stays on
  the agent's own model, said once at info, and no key is looked up;
- with the default settings (``anthropic``, ``claude-haiku-5-5``) a spoken turn answers as before,
  and no row on your own server is read.

The rows are real (an in-memory SQLite database, ``helpers_prd285_w1_own_server``); the key lookup,
the credit check, the model ceiling and the seat policy are given, as in
``test_spoken_turns_answer_on_the_spoken_model.py``.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime

import pytest

from config import config
from consumers.chatbot import spoken_model as sm
from core.llm import own_server_models as own
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.key_resolver import ResolvedKey
from core.llm.manager import LLMManager
from core.llm.providers import NO_KEY_PLACEHOLDER
from modules.agents.factory.agent_factory import AgentFactory, AgentLifecycle, AgentMetadata, AgentRuntime
from tests.helpers_prd285_w1_own_server import (
    SAVED,
    add_install_model,
    add_workspace,
    add_workspace_model,
    forget_every_check,
    sqlite_sessions,
)

OWN = "own_server"
MODEL = "gpt-oss-20b"
OTHER = "qwen3-8b"
OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"
ANTHROPIC = "anthropic"
AUTO = 337
CEILING = 4_096
SPOKEN_LOGGER = "consumers.chatbot.spoken_model"


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")   # a workspace may save its own server here
    forget_every_check(monkeypatch)
    session = sqlite_sessions()()
    yield session
    session.close()


def _runtime(workspace_id):
    """Auto on claude-opus-5-5, as the factory activates it."""
    manager = LLMManager(config=LLMConfig(provider=LLMProvider.ANTHROPIC, model=OPUS, max_tokens=8000,
                                          api_key="agent-key", temperature=0.7),
                         workspace_id=workspace_id, agent_id=AUTO)
    return AgentRuntime(agent_id=AUTO, metadata=AgentMetadata(name="Auto", agent_type="orchestrator", persona="Auto"),
                        llm_manager=manager, lifecycle_state=AgentLifecycle.ACTIVE, created_at=datetime.now(),
                        tools=[], is_byok=False, resolved_provider=ANTHROPIC)


def _factory(monkeypatch, db, key):
    """An AgentFactory over ``db`` whose key lookup answers ``key`` and records each provider asked."""
    factory = AgentFactory(db_session=db)
    asked = []

    async def _resolve(provider, agent_name="", workspace_id=None, own_keys_only=False):
        asked.append(provider)
        return key

    monkeypatch.setattr(factory, "_platform_unfunded", lambda ws: None)
    monkeypatch.setattr(factory, "_resolve_api_key", _resolve)
    monkeypatch.setattr(factory, "_model_ceiling", lambda model_id, *_route: CEILING)
    monkeypatch.setattr("core.llm.model_policy.check_model_for_agent", lambda *a, **k: (True, "allowed"))
    return factory, asked


def _spoken(factory, runtime, workspace_id):
    return asyncio.run(sm.spoken_turn_runtime(factory, runtime, str(workspace_id)))


@pytest.fixture
def spoken_on_own_server(monkeypatch):
    monkeypatch.setattr(config, "SPOKEN_MODE_PROVIDER", OWN)
    monkeypatch.setattr(config, "SPOKEN_MODE_MODEL", MODEL)


INSTALL_KEY = ResolvedKey(api_key=NO_KEY_PLACEHOLDER, source="env", is_byok=False, provider=OWN)
WORKSPACE_KEY = ResolvedKey(api_key=NO_KEY_PLACEHOLDER, source="byok", is_byok=True, provider=OWN)


# ── on a model the serving server holds ─────────────────────────────────────


def test_a_spoken_turn_answers_on_the_installs_server(spoken_on_own_server, db, monkeypatch):
    workspace = add_workspace(db)
    add_install_model(db, MODEL)
    factory, asked = _factory(monkeypatch, db, INSTALL_KEY)

    spoken = _spoken(factory, _runtime(workspace), workspace)

    config_ = spoken.llm_manager.config
    assert (config_.provider, config_.model) == (LLMProvider.OWN_SERVER, MODEL)
    assert config_.base_url is None and not config_.endpoint_from_key   # the client takes OWN_MODEL_BASE_URL
    assert (spoken.is_byok, spoken.resolved_provider) == (False, OWN)
    assert asked == [OWN]


def test_a_spoken_turn_answers_on_the_workspaces_own_server(spoken_on_own_server, db, monkeypatch):
    workspace = add_workspace(db, own_server=True)
    add_workspace_model(db, workspace, MODEL)
    monkeypatch.setattr("core.llm.key_resolver.byok_endpoint", lambda provider, ws: SAVED)
    factory, _ = _factory(monkeypatch, db, WORKSPACE_KEY)

    spoken = _spoken(factory, _runtime(workspace), workspace)

    config_ = spoken.llm_manager.config
    assert (config_.provider, config_.model) == (LLMProvider.OWN_SERVER, MODEL)
    assert (config_.base_url, config_.endpoint_from_key) == (SAVED, True)
    assert spoken.is_byok is True


# ── no row on the serving server: the agent's own model ─────────────────────


def _stays(caplog):
    return [r for r in caplog.records if r.name == SPOKEN_LOGGER and r.getMessage().startswith("[spoken]")]


def test_with_no_row_the_turn_stays_on_the_agents_model(spoken_on_own_server, db, monkeypatch, caplog):
    workspace = add_workspace(db)
    add_install_model(db, OTHER)   # the server holds another model, not this one
    factory, asked = _factory(monkeypatch, db, INSTALL_KEY)
    runtime = _runtime(workspace)
    caplog.set_level(logging.INFO, logger=SPOKEN_LOGGER)

    assert _spoken(factory, runtime, workspace) is runtime
    assert asked == []                                                   # no key looked up
    (said,) = _stays(caplog)
    assert MODEL in said.getMessage() and OPUS in said.getMessage()
    assert "not on the model server that serves this workspace" in said.getMessage()


def test_a_row_only_the_installs_server_has_does_not_serve_a_workspace_on_its_own(
        spoken_on_own_server, db, monkeypatch):
    workspace = add_workspace(db, own_server=True)
    add_install_model(db, MODEL)   # the install's server has it; the workspace's own server does not
    factory, asked = _factory(monkeypatch, db, WORKSPACE_KEY)
    runtime = _runtime(workspace)

    assert _spoken(factory, runtime, workspace) is runtime
    assert asked == []


def test_an_inactive_row_is_no_row(spoken_on_own_server, db, monkeypatch):
    workspace = add_workspace(db)
    add_install_model(db, MODEL, status=own.INACTIVE)
    factory, _ = _factory(monkeypatch, db, INSTALL_KEY)
    runtime = _runtime(workspace)

    assert _spoken(factory, runtime, workspace) is runtime


def test_a_row_that_cannot_be_read_keeps_the_turn_on_the_agents_model(
        spoken_on_own_server, db, monkeypatch, caplog):
    def broken(*_a, **_k):
        raise RuntimeError("database down")

    monkeypatch.setattr(own, "own_server_row", broken)
    workspace = add_workspace(db)
    factory, asked = _factory(monkeypatch, db, INSTALL_KEY)
    runtime = _runtime(workspace)
    caplog.set_level(logging.INFO, logger=SPOKEN_LOGGER)

    assert _spoken(factory, runtime, workspace) is runtime
    assert asked == []                                                   # no key looked up
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records if r.name == SPOKEN_LOGGER)
    assert any("not on the model server that serves this workspace" in r.getMessage() for r in _stays(caplog))


# ── the default settings: as before ─────────────────────────────────────────


def test_with_the_default_settings_a_spoken_turn_answers_as_before(db, monkeypatch):
    # The values on main before this change (config.py): SPOKEN_MODE_PROVIDER=anthropic,
    # SPOKEN_MODE_MODEL=claude-haiku-5-5.
    monkeypatch.setattr(config, "SPOKEN_MODE_PROVIDER", ANTHROPIC)
    monkeypatch.setattr(config, "SPOKEN_MODE_MODEL", HAIKU)
    monkeypatch.setattr(own, "own_server_row", lambda *a, **k: pytest.fail("an own-server row was read"))
    workspace = add_workspace(db)
    key = ResolvedKey(api_key="platform-key", source="env", is_byok=False, provider=ANTHROPIC)
    factory, asked = _factory(monkeypatch, db, key)

    spoken = _spoken(factory, _runtime(workspace), workspace)

    assert (spoken.llm_manager.config.provider, spoken.llm_manager.config.model) == (LLMProvider.ANTHROPIC, HAIKU)
    assert spoken.llm_manager.config.api_key == "platform-key"
    assert asked == [ANTHROPIC]
