"""A tool call writes one INFO line, and an agent run says how many tools it has, not their names.

Each tool call wrote up to four INFO lines (its parameters' keys, where it was routed, that it was
done), a platform action one more that it had worked, and each agent run listed every tool name it
had, several kilobytes, between two lines of "=".
The detail is still there at DEBUG. No database, no model.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from modules.agents.factory.agent_factory import AgentFactory
from modules.tools.execution import exec_platform, unified_executor
from modules.tools.execution.unified_executor import UnifiedToolExecutor

RUN_LOGGER = "tests.an_agent_run"


def _messages(caplog, logger, level):
    return [r.getMessage() for r in caplog.records if r.name == logger and r.levelno == level]


@pytest.mark.parametrize("tool, parameters", [
    ("http_request", {"url": "https://example.com"}),
    ("platform_list_agents", {}),
    ("platform_execute", {"action": "platform_list_agents", "params": {}}),
])
def test_a_tool_call_writes_one_info_line(monkeypatch, caplog, tool, parameters):
    done = AsyncMock(return_value={"success": True})
    for name in ("fire_telemetry", "capture_tool_outcome", "fire_tool_trace"):
        monkeypatch.setattr(unified_executor, name, lambda **_kwargs: None)
    monkeypatch.setattr(UnifiedToolExecutor, "_policy_gate_check", lambda self, *_a, **_k: None)
    monkeypatch.setattr(UnifiedToolExecutor, "_execute_platform_action", done)
    executor = UnifiedToolExecutor.__new__(UnifiedToolExecutor)
    executor.db, executor.composio_actions, executor.tool_routes = None, {}, {"http_request": done}
    executor._tool_registry = NS(get_tool=lambda _name: NS(metadata=None))

    with caplog.at_level(logging.DEBUG, logger=unified_executor.__name__):
        result = asyncio.run(executor.execute_tool(tool, parameters, agent_id=1, trace_id="t-1"))

    assert result == {"success": True}
    (line,) = _messages(caplog, unified_executor.__name__, logging.INFO)
    assert line.startswith(f"[tool-trace t-1] Executing tool '{tool}'")


@pytest.mark.parametrize("worked, level", [(True, logging.DEBUG), (False, logging.INFO)])
def test_a_platform_action_is_heard_of_at_info_only_when_it_did_not_work(monkeypatch, caplog, worked, level):
    monkeypatch.setattr("modules.tools.discovery.platform_executor.PlatformActionExecutor",
                        lambda **_kwargs: NS(execute=AsyncMock(return_value={"success": worked})))

    with caplog.at_level(logging.DEBUG, logger=exec_platform.__name__):
        asyncio.run(exec_platform.execute_platform_action(
            NS(db=None), "platform_list_agents", {}, workspace_id="3f0c2d4e-0000-4000-8000-0000000000aa", trace_id="t-1"))

    said = f"[tool-trace t-1] Platform action platform_list_agents success={worked}"
    assert [(r.levelno, r.getMessage()) for r in caplog.records if r.name == exec_platform.__name__] == [(level, said)]


def test_an_agent_run_counts_its_tools_and_names_them_at_debug(monkeypatch, caplog):
    offered = [{"type": "function", "function": {"name": name}} for name in ("search_knowledge", "http_request")]

    async def straight_through(_agent, runtime, _workspace_dir, _context, run):
        return await run(runtime)

    monkeypatch.setattr("modules.tools.tool_router.get_tools_for_agent_async", AsyncMock(return_value=offered))
    # The run ends once its tools are known: no model is called.
    monkeypatch.setattr("modules.agents.factory.run_fit.guard_the_run", AsyncMock(return_value=NS(stopped="here")))
    monkeypatch.setattr("modules.agents.factory.run_fit.stopped_result", lambda _runtime, _why: {"status": "stopped"})
    factory = AgentFactory.__new__(AgentFactory)
    factory.db_session, factory.logger = None, logging.getLogger(RUN_LOGGER)
    monkeypatch.setattr(factory, "_runtime_mismatch", lambda _agent: None)
    monkeypatch.setattr(factory, "_inactive_refusal", lambda _agent: None)
    monkeypatch.setattr(factory, "_run_as_ask", straight_through)
    agent = NS(agent_id=101, workspace_id=None, metadata=NS(name="Scribe", agent_type="worker"),
               lifecycle_state=None, tools=[], memory=[], llm_manager=None)

    with caplog.at_level(logging.DEBUG, logger=RUN_LOGGER):
        result = asyncio.run(factory.execute_with_prompt(agent, "Draft the reply.", system_prompt="You are Scribe."))

    assert result == {"status": "stopped"}
    assert _messages(caplog, RUN_LOGGER, logging.INFO) == [
        "EXECUTING AGENT: Scribe (ID: 101, Type: worker)", "Providing 2 tools to agent 101"]
    assert _messages(caplog, RUN_LOGGER, logging.DEBUG) == [
        "Tools of agent 101: ['search_knowledge', 'http_request']"]
