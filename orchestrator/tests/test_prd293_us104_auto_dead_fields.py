"""PRD-293 US-104: Auto's settings no longer carry stop sequences or a request timeout.

Neither value reached a model call: Auto's turn builds its config in
``AgentFactory._tier_llm_config``, which carries no ``stop`` or ``timeout``. The save
route takes its body as a plain dict, so a request that still names them is accepted;
the save writes only ``LLM_KEYS`` and leaves them out. Values already stored on an
Auto row stay where they are. No DB.
"""
from types import SimpleNamespace

import pytest

import api.workspaces as ws
import services.orchestrator_auto_agent as auto

REMOVED_KEYS = ("stop", "timeout")
ROUTE = {"provider": "anthropic", "model_id": "claude"}


@pytest.fixture
def flagged(monkeypatch):
    calls = []
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda obj, key: calls.append(key))
    monkeypatch.setattr("core.llm.new_agent_model.default_route", lambda: ("anthropic", "claude-haiku-5-5"))
    return calls


def test_the_save_keys_no_longer_name_stop_or_timeout():
    assert not set(REMOVED_KEYS) & set(auto.LLM_KEYS)


def test_the_llm_view_carries_neither_key_even_when_the_row_stores_them():
    view = auto.auto_llm_view({**ROUTE, "stop": ["END"], "timeout": 30})
    assert not set(REMOVED_KEYS) & set(view)


def test_a_request_that_still_sends_them_is_accepted_and_they_are_not_written(flagged):
    body = {"llm": {**ROUTE, "temperature": 0.2, "stop": ["END"], "timeout": 30}}
    ws._validate_orchestrator_payload(body)  # a plain dict body: extra keys never fail validation
    assert "llm" not in ws._merge_orchestrator({}, body)

    agent = SimpleNamespace(model_config={})
    auto.sync_auto_llm(None, agent, body["llm"])

    assert agent.model_config["temperature"] == 0.2
    assert not set(REMOVED_KEYS) & set(agent.model_config)


def test_values_already_stored_on_the_row_are_left_in_place(flagged):
    agent = SimpleNamespace(model_config={"stop": ["old"], "timeout": 9})
    auto.sync_auto_llm(None, agent, {**ROUTE, "stop": ["new"], "timeout": 99})
    assert (agent.model_config["stop"], agent.model_config["timeout"]) == (["old"], 9)
