"""PRD-287 US-501 (3): Auto's agent create and update refuse a model the workspace cannot call.

- A change to a model whose provider has no key is refused with the no-key sentence, the save's own (the
  tool calls ``services.model_choice.change_refusal``, which the Model tab's save calls), and nothing
  changes; the answer tells Auto it may offer the key card for that provider.
- The same for a new agent that names such a model: no agent is made.
- Where the install keeps keys to itself (D14), the refusal offers no key card.
- The tool calls the save's rule, never a copy: whatever the rule answers is the tool's refusal.
- A model the workspace can call is set as before.
- The model text of both tools points at ``platform_list_llms``.

In-memory SQLite over the real tables, the real callable rule (``helpers_prd287_w3_read``).
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from config import config
from core.llm.no_key import no_key_sentence
from core.models.core import Agent
from modules.tools.discovery.handlers_agents import create_agent, update_agent
from tests.helpers_prd287_w3_read import add_model, add_workspace, install_key, open_world, sqlite_sessions
from tests.helpers_prd287_w4_limit import add_agent, agent_route

OPENROUTER = "openrouter"
ANTHROPIC = "anthropic"
OPEN = "vendor/open"
CLOSED = "claude-closed"


@pytest.fixture
def world(monkeypatch):
    """A workspace on the install's OpenRouter key, an Anthropic model it has no key for, and an agent."""
    open_world(monkeypatch)
    install_key(monkeypatch, OPENROUTER)
    sessions = sqlite_sessions()
    db = sessions()
    workspace = add_workspace(db)
    add_model(db, OPENROUTER, OPEN)
    add_model(db, ANTHROPIC, CLOSED)
    agent = add_agent(db, workspace, "Analyst", OPENROUTER, OPEN)
    yield SimpleNamespace(db=db, workspace=workspace, agent=agent)
    db.close()


def _update(world, **params):
    return asyncio.run(update_agent(world.db, world.workspace, {"agent_id": world.agent.id, **params}))


def _create(world, **params):
    return asyncio.run(create_agent(world.db, world.workspace, params))


def _agents_called(world, name):
    return world.db.query(Agent).filter(Agent.workspace_id == world.workspace, Agent.name == name).count()


def test_an_update_to_a_model_with_no_key_is_refused_with_the_no_key_sentence_and_the_key_card(world):
    refused = _update(world, model_id=CLOSED, description="Reads the numbers.")
    assert refused["success"] is False
    assert refused["error"] == no_key_sentence(ANTHROPIC, CLOSED)
    assert refused["key_card_provider"] == ANTHROPIC
    assert "platform_show_key_card" in refused["next_step"] and "Never ask them to type a key" in refused["next_step"]
    assert agent_route(world.db, world.agent.id) == (OPENROUTER, OPEN)


def test_a_new_agent_on_a_model_with_no_key_is_refused_and_not_made(world):
    refused = _create(world, name="Scout", model_id=CLOSED)
    assert (refused["success"], refused["error"]) == (False, no_key_sentence(ANTHROPIC, CLOSED))
    assert refused["key_card_provider"] == ANTHROPIC
    assert _agents_called(world, "Scout") == 0


def test_where_the_install_keeps_keys_the_refusal_offers_no_key_card(world, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)
    refused = _update(world, model_id=CLOSED)
    assert refused["success"] is False and "key_card_provider" not in refused and "next_step" not in refused
    assert "administrator sets the keys" in refused["error"]


def test_the_tool_calls_the_saves_rule_never_a_copy(world, monkeypatch):
    import services.model_choice as model_choice

    seen = []

    def rule(db, workspace_id, model, *, current, requested_provider):
        seen.append((model.model_id, current))
        return "The save's own sentence."

    monkeypatch.setattr(model_choice, "change_refusal", rule)
    assert _update(world, model_id=OPEN, temperature=0.2) == {"success": False, "error": "The save's own sentence."}
    assert _create(world, name="Scribe", model_id=OPEN)["error"] == "The save's own sentence."
    assert seen == [(OPEN, (OPENROUTER, OPEN)), (OPEN, (None, None))]


def test_a_model_the_workspace_can_call_is_set_as_before(world):
    other = add_agent(world.db, world.workspace, "Writer", ANTHROPIC, CLOSED)
    moved = asyncio.run(update_agent(world.db, world.workspace, {"agent_id": other.id, "model_id": OPEN}))
    assert moved["success"] is True
    assert agent_route(world.db, other.id) == (OPENROUTER, OPEN)
    made = _create(world, name="Scribe", model_id=OPEN)
    assert (made["success"], made["agent"]["provider"], made["agent"]["model_id"]) == (True, OPENROUTER, OPEN)


@pytest.mark.parametrize("name", ["platform_create_agent", "platform_update_agent"])
def test_the_model_text_points_at_platform_list_llms(name):
    from modules.tools.discovery.action_registry import get_action_registry

    copy = json.dumps(get_action_registry().get(name).parameters)
    assert "platform_list_llms" in copy and "platform_list_workspace_models" not in copy
