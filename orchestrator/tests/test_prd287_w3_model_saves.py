"""PRD-287 US-301 (§4.5 routes table): the two model saves refuse a CHANGE to a model the workspace cannot
call, with the no-key sentence; a save that keeps the model is never refused for want of a key.

- ``PUT /api/agents/{id}/model-config`` (``api.agent_model_config.checked_model_config``);
- ``PUT /api/workspaces/current/orchestrator`` (``api.orchestrator_model_check.validate_orchestrator_model``),
  judged against the model Auto holds now, or for a workspace whose Auto row is not seeded yet, the model
  seeding would give it.

The workspace calls OpenRouter on the install's key and has no Anthropic key. Where the install keeps keys
to itself (D14), the sentence does not ask the workspace to add one. In-memory SQLite over the real tables,
the real callable rule (``helpers_prd287_w3_read``).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from config import config
from core.llm.no_key import no_key_sentence
from core.models.core import Agent
from services.provider_access import REASON_MESSAGES_KEYS_KEPT_TO_INSTALL, REASON_NO_KEY
from tests.helpers_prd287_w3_read import add_model, add_workspace, install_key, open_world, own_key, sqlite_sessions

OPENROUTER = "openrouter"
ANTHROPIC = "anthropic"
CLOSED = "claude-closed"
OPEN = "vendor/open"


@pytest.fixture
def world(monkeypatch):
    open_world(monkeypatch)
    install_key(monkeypatch, OPENROUTER)
    db = sqlite_sessions()()
    workspace = add_workspace(db)
    add_model(db, ANTHROPIC, CLOSED)
    add_model(db, OPENROUTER, OPEN)
    yield SimpleNamespace(db=db, workspace=workspace)
    db.close()


def _agent(provider, model_id):
    return SimpleNamespace(name="Analyst", is_system_agent=False,
                           model_config={"provider": provider, "model_id": model_id, "temperature": 0.2})


def _save_agent(world, agent, provider, model_id):
    from api.agent_model_config import checked_model_config

    return checked_model_config(world.db, world.workspace, agent,
                                {"provider": provider, "model_id": model_id, "temperature": 0.9})


def _auto(world, provider, model_id):
    world.db.add(Agent(name="Auto", slug=f"auto-{world.workspace}", agent_type="custom",
                       workspace_id=world.workspace, is_system_agent=True,
                       model_config={"provider": provider, "model_id": model_id}))
    world.db.commit()


def _save_auto(world, provider, model_id):
    from api.orchestrator_model_check import validate_orchestrator_model

    validate_orchestrator_model(world.db, world.workspace, {"provider": provider, "model_id": model_id})


# ── an agent's model ────────────────────────────────────────────────────────


def test_an_agent_moved_to_a_model_it_cannot_call_is_refused_with_the_no_key_sentence(world):
    with pytest.raises(HTTPException) as refused:
        _save_agent(world, _agent(OPENROUTER, OPEN), ANTHROPIC, CLOSED)

    assert (refused.value.status_code, refused.value.detail) == (422, no_key_sentence(ANTHROPIC, CLOSED))


def test_a_save_that_keeps_the_agents_model_passes_whatever_its_key(world):
    saved = _save_agent(world, _agent(ANTHROPIC, CLOSED), ANTHROPIC, CLOSED)

    assert (saved["provider"], saved["model_id"], saved["temperature"]) == (ANTHROPIC, CLOSED, 0.9)


def test_an_agent_moved_to_a_model_it_can_call_passes(world):
    saved = _save_agent(world, _agent(ANTHROPIC, CLOSED), OPENROUTER, OPEN)

    assert (saved["provider"], saved["model_id"]) == (OPENROUTER, OPEN)


def test_a_new_key_opens_the_change(world):
    own_key(world.db, world.workspace, ANTHROPIC)

    assert _save_agent(world, _agent(OPENROUTER, OPEN), ANTHROPIC, CLOSED)["model_id"] == CLOSED


def test_where_the_install_keeps_keys_the_sentence_asks_for_none(world, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)

    with pytest.raises(HTTPException) as refused:
        _save_agent(world, _agent(OPENROUTER, OPEN), ANTHROPIC, CLOSED)

    assert refused.value.detail == f"Anthropic {CLOSED}: {REASON_MESSAGES_KEYS_KEPT_TO_INSTALL[REASON_NO_KEY]}"


# ── Auto's model ────────────────────────────────────────────────────────────


def test_auto_moved_to_a_model_it_cannot_call_is_refused_with_the_no_key_sentence(world):
    _auto(world, OPENROUTER, OPEN)

    with pytest.raises(HTTPException) as refused:
        _save_auto(world, ANTHROPIC, CLOSED)

    assert (refused.value.status_code, refused.value.detail) == (422, no_key_sentence(ANTHROPIC, CLOSED))


def test_a_save_that_keeps_autos_model_passes_whatever_its_key(world):
    _auto(world, ANTHROPIC, CLOSED)

    _save_auto(world, ANTHROPIC, CLOSED)  # its other settings can still be saved


def test_auto_moved_to_a_model_it_can_call_passes(world):
    _auto(world, ANTHROPIC, CLOSED)

    _save_auto(world, OPENROUTER, OPEN)


def test_with_no_auto_row_yet_the_model_seeding_would_give_it_is_the_one_kept(world, monkeypatch):
    monkeypatch.setattr("core.llm.new_agent_model.default_route", lambda: (ANTHROPIC, CLOSED))
    add_model(world.db, ANTHROPIC, "claude-closed-too")

    _save_auto(world, ANTHROPIC, CLOSED)
    with pytest.raises(HTTPException) as refused:
        _save_auto(world, ANTHROPIC, "claude-closed-too")

    assert refused.value.detail == no_key_sentence(ANTHROPIC, "claude-closed-too")
