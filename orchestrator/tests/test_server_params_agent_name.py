"""#2073: ``exec_platform`` adds ``_agent_id`` and ``_agent_name`` to an agent's call, and the six persona and
agent-settings tools must not refuse the call for them. A field the model made up is still refused by name."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from modules.tools.discovery import agent_config_fields, persona_key_writes
from modules.tools.discovery import platform_executor
from modules.tools.execution import exec_platform, key_pre_ask
from modules.tools.execution.server_params import SERVER_PARAMS

ACTOR = {"_agent_id": 7, "_agent_name": "Runner"}
WORKSPACE = "00000000-0000-4000-8000-000000002073"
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


@pytest.fixture
def reached(monkeypatch):
    """What ``exec_platform`` hands the platform executor for an agent's call, its database reads stubbed."""
    seen: dict = {}

    class Executor:
        def __init__(self, **_kwargs):
            """Takes the executor's own arguments and opens nothing."""

        async def execute(self, action, params, caller_context=None):
            seen[action] = params
            return {"success": True}

    async def nothing_refused(*_args):
        return None

    monkeypatch.setattr(platform_executor, "PlatformActionExecutor", Executor)
    monkeypatch.setattr(key_pre_ask, "refused_before_the_ask", nothing_refused)
    monkeypatch.setattr(exec_platform, "_agent_name_param", lambda *_args: {"_agent_name": ACTOR["_agent_name"]})
    return seen


CALLS = {**PERSONA_CALLS, **{action: {"agent_id": 9} for action in SETTINGS_ACTIONS}}


@pytest.mark.parametrize("action", sorted(CALLS))
def test_what_exec_platform_adds_passes_the_tools_own_check(reached, action):
    """The names come from ``exec_platform`` itself, so a field it adds later and nobody lists fails here."""
    sent = {**CALLS[action], "_agent_name": "Somebody else"}
    answer = asyncio.run(exec_platform.execute_platform_action(
        NS(db=None), action, sent, workspace_id=WORKSPACE, agent_id=ACTOR["_agent_id"]))

    assert answer == {"success": True}
    assert reached[action] == {**CALLS[action], **ACTOR}
    persona_tool = action in PERSONA_CALLS
    refusal = persona_key_writes.fields_problem if persona_tool else agent_config_fields.unknown_field
    assert refusal(action, reached[action]) is None
