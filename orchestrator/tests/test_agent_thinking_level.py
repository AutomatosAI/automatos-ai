"""Every agent's own thinking level (PRD-293 D26 as the owner amended it on 18 Dec 2026).

* An ordinary agent with level ``low``, on your own model server and a model the catalogue marks as
  reasoning, is activated with that level and its request carries ``reasoning_effort: "low"``.
* An agent with no level, and an agent whose model takes none, send nothing; Auto's level reaches its
  request as before.
* The agent API's create and update requests take ``thinking_level`` only from off, low, medium and high:
  anything else is a 422 that says so in words.
* ``platform_update_agent`` takes the same level, checked the same way, and writes it to the agent's
  configuration; the change card names it.

No database: the catalogue read is replaced, the key lookup answers from a dict, and the model client is
never built.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

import modules.agents.factory.agent_factory as factory_mod
from core.llm import budget_snapshot, reasoning_request
from core.llm import providers as registry
from core.llm.clients.openai_chat_request import chat_kwargs
from core.llm.key_resolver import ResolvedKey
from core.models import AgentCreate, AgentUpdate
from core.thinking_level import LEVEL_REFUSED, THINKING_LEVELS
from modules.agents.factory.agent_factory import AgentFactory
from modules.tools.discovery import agent_thinking_level as tool_level
from modules.tools.discovery import card_question_rows

OWN = "own_server"
MARKED = "thinker-1"
NOT_MARKED = "plain-1"
WS = uuid.UUID("5b0e6f3e-2a49-4bd4-9a51-8a0f3c1d2e77")
OWN_KEY = ResolvedKey(api_key=registry.NO_KEY_PLACEHOLDER, source="byok", is_byok=True, provider=OWN)
MESSAGES = [{"role": "user", "content": "Summarise the week."}]


@pytest.fixture(autouse=True)
def catalogue(monkeypatch):
    """The catalogue marks MARKED as reasoning on every route, and nothing else."""
    reasoning_request.forget()
    monkeypatch.setattr(reasoning_request, "_read_mark", lambda slug, model, owner: model == MARKED)
    monkeypatch.setattr(budget_snapshot, "model_facts", lambda model: budget_snapshot.NOT_THINKING)
    yield
    reasoning_request.forget()


def _agent(level, *, auto: bool = False):
    configuration = {} if level is None else {"thinking_level": level}
    slug = f"auto-{WS}" if auto else "researcher"
    return NS(id=7, name="Auto" if auto else "Researcher", is_system_agent=auto, slug=slug, workspace_id=WS,
              configuration=configuration)


@pytest.fixture
def factory(monkeypatch):
    """A factory on your own model server: its key answers from OWN_KEY, the client is a record of its config."""
    made = AgentFactory(db_session=MagicMock())
    monkeypatch.setattr(made, "_platform_unfunded", lambda _ws: None)
    monkeypatch.setattr(made, "_seat_policy_config", lambda agent, agent_id, built: built)

    async def resolve(provider, agent_name="", workspace_id=None, own_keys_only=False):
        return OWN_KEY if provider == OWN else None

    monkeypatch.setattr(made, "_resolve_api_key", resolve)
    monkeypatch.setattr(factory_mod, "LLMManager", lambda **kw: NS(**kw))
    return made


def _sent(factory, monkeypatch, agent, model=MARKED):
    """What the agent's activated manager would send its model."""
    monkeypatch.setattr(factory, "_tier_llm_config", lambda *a, **k: {"provider": OWN, "model": model,
                                                                         "max_tokens": 4000})
    built = factory._activation_llm_config(agent, agent.id, False, None, workspace_id=WS)
    manager, _, provider = asyncio.run(factory._activation_llm_manager(built, agent, agent.id, WS))
    assert provider == OWN
    return chat_kwargs(manager.config, MESSAGES, sampling=True, completion_tokens=False)


# ── activation ───────────────────────────────────────────────────────────────


def test_an_ordinary_agent_on_your_own_model_server_sends_its_level(factory, monkeypatch):
    sent = _sent(factory, monkeypatch, _agent("low"))
    assert sent["reasoning_effort"] == "low"


@pytest.mark.parametrize("level", [None, "off"])
def test_an_agent_with_no_level_sends_none(factory, monkeypatch, level):
    sent = _sent(factory, monkeypatch, _agent(level))
    assert "reasoning_effort" not in sent and sent["max_tokens"] == 4000


def test_a_model_that_takes_no_level_is_sent_none(factory, monkeypatch):
    sent = _sent(factory, monkeypatch, _agent("high"), model=NOT_MARKED)
    assert "reasoning_effort" not in sent and sent["max_tokens"] == 4000


def test_auto_keeps_its_level(factory, monkeypatch):
    sent = _sent(factory, monkeypatch, _agent("medium", auto=True))
    assert sent["reasoning_effort"] == "medium"


# ── the agent API ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("model", [AgentCreate, AgentUpdate])
@pytest.mark.parametrize("level", [*THINKING_LEVELS, None])
def test_the_requests_take_the_dials_levels(model, level):
    fields = {"name": "Researcher", "agent_type": "custom"} if model is AgentCreate else {}
    made = model(**fields, configuration={"thinking_level": level, "category": "research"})
    assert made.configuration == {"thinking_level": level, "category": "research"}


@pytest.mark.parametrize("model", [AgentCreate, AgentUpdate])
@pytest.mark.parametrize("level", ["max", "minimal", "HIGH", 3, ["low"]])
def test_the_requests_refuse_any_other_level(model, level):
    fields = {"name": "Researcher", "agent_type": "custom"} if model is AgentCreate else {}
    with pytest.raises(ValidationError) as refused:
        model(**fields, configuration={"thinking_level": level})
    assert LEVEL_REFUSED in str(refused.value)


def test_a_configuration_without_a_level_is_taken_as_before():
    assert AgentUpdate(configuration={"modules": ["x"]}).configuration == {"modules": ["x"]}
    assert AgentUpdate().configuration is None


def test_an_update_with_a_bad_level_is_a_422_in_words():
    app = FastAPI()

    @app.put("/agents/{agent_id}")
    def update(agent_id: int, body: AgentUpdate) -> dict:
        return {"ok": True}

    answer = TestClient(app).put("/agents/1", json={"configuration": {"thinking_level": "max"}})
    assert answer.status_code == 422
    assert LEVEL_REFUSED in answer.text


# ── platform_update_agent ────────────────────────────────────────────────────


class _Handler:
    """``handlers_agents.update_agent`` as the wrapper sees it: records what it was given."""

    def __init__(self):
        self.given = []

    async def __call__(self, db, workspace_id, params):
        self.given.append(dict(params))
        return {"success": True, "agent_id": 7, "changes": ["name -> 'Scout'"]}


@pytest.fixture
def row(monkeypatch):
    agent = _agent(None)
    agent.configuration = {"category": "research"}
    monkeypatch.setattr(tool_level, "_the_agent", lambda db, ws, params: agent)
    return agent


def test_the_tool_writes_a_level_alone_without_the_handler(row):
    handler, db = _Handler(), MagicMock()
    answer = asyncio.run(tool_level.sets_the_thinking_level_on_update(handler)(
        db, WS, {"agent_id": 7, "thinking_level": "low"}))
    assert answer["success"] and answer["changes"] == ["thinking level: off → low"]
    assert row.configuration == {"category": "research", "thinking_level": "low"}
    assert handler.given == [] and db.flush.called


def test_the_tool_passes_the_other_fields_on_then_writes_the_level(row):
    handler = _Handler()
    answer = asyncio.run(tool_level.sets_the_thinking_level_on_update(handler)(
        MagicMock(), WS, {"agent_id": 7, "new_name": "Scout", "thinking_level": "high"}))
    assert handler.given == [{"agent_id": 7, "new_name": "Scout"}]
    assert answer["changes"] == ["name -> 'Scout'", "thinking level: off → high"]
    assert row.configuration["thinking_level"] == "high"


@pytest.mark.parametrize("level", ["max", "minimal", 2])
def test_the_tool_refuses_any_other_level_and_changes_nothing(row, level):
    handler = _Handler()
    answer = asyncio.run(tool_level.sets_the_thinking_level_on_update(handler)(
        MagicMock(), WS, {"agent_id": 7, "new_name": "Scout", "thinking_level": level}))
    assert not answer["success"] and LEVEL_REFUSED in answer["error"]
    assert handler.given == [] and "thinking_level" not in row.configuration


def test_a_call_without_a_level_reaches_the_handler_as_it_was(row):
    handler = _Handler()
    asyncio.run(tool_level.sets_the_thinking_level_on_update(handler)(MagicMock(), WS, {"agent_id": 7, "new_name": "S"}))
    assert handler.given == [{"agent_id": 7, "new_name": "S"}]


def test_the_tool_declares_the_level():
    from modules.tools.discovery.action_registry import ActionRegistry
    from modules.tools.discovery.actions_agents import register_agents_actions

    registry = ActionRegistry()
    register_agents_actions(registry)
    declared = registry._actions["platform_update_agent"].parameters["properties"]["thinking_level"]
    assert declared["enum"] == list(THINKING_LEVELS)


def test_the_change_card_names_the_level(monkeypatch):
    import modules.tools.discovery.handlers_assignments as assignments

    agent = _agent("low")
    monkeypatch.setattr(assignments, "resolve_agent", lambda db, ws, params: (agent, None))
    lines = card_question_rows.agent_lines(MagicMock(), WS, {"agent_id": 7, "thinking_level": "high"})
    assert any("thinking level" in line and "low" in line and "high" in line for line in lines)
