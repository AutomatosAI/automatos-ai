"""#2073: ``exec_platform`` adds ``_agent_id`` and ``_agent_name`` to an agent's call, and the six persona and
agent-settings tools must not refuse the call for them. A field the model made up is still refused by name."""
from __future__ import annotations

import pytest

from modules.tools.discovery import agent_config_fields, persona_key_writes
from modules.tools.execution.server_params import SERVER_PARAMS

ACTOR = {"_agent_id": 7, "_agent_name": "Runner"}
PERSONA_CALLS = {
    persona_key_writes.CREATE: {"name": "House Voice"},
    persona_key_writes.UPDATE: {"persona_id": "p", "name": "House Voice"},
    persona_key_writes.DELETE: {"persona_id": "p"},
}
SETTINGS_ACTIONS = ("platform_set_agent_persona", "platform_set_agent_model_config", "platform_set_agent_plugins")


def test_the_actor_fields_are_the_servers():
    assert set(ACTOR) <= SERVER_PARAMS


@pytest.mark.parametrize("action", sorted(PERSONA_CALLS))
def test_a_persona_tool_takes_an_agents_call(action):
    call = {**PERSONA_CALLS[action], **ACTOR}
    assert persona_key_writes.fields_problem(action, call) is None
    assert "_made_up" in persona_key_writes.fields_problem(action, {**call, "_made_up": 1})


@pytest.mark.parametrize("action", SETTINGS_ACTIONS)
def test_a_settings_tool_takes_an_agents_call(action):
    assert action in agent_config_fields.TAKES
    assert agent_config_fields.unknown_field(action, ACTOR) is None
    assert "_made_up" in agent_config_fields.unknown_field(action, {**ACTOR, "_made_up": 1})
