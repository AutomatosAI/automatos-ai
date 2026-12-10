"""PRD-299 wave 1: every lane a tool call can take refuses a server key's turn.

The executor's gate (UnifiedToolExecutor._widget_gate) refuses a server key's
call its key's scopes do not grant (core.security.server_key_scopes). Some calls
never reach execute_tool's own gate: the Anthropic memory tool is run by the
agent's tool loop itself, and the MCP-out, partner and sandbox lanes call the gate
from their own runners. Each is driven here on a server key's turn, and none of
them runs.

The patterns are tests/test_f155_a_widget_born_task_is_offered_only_its_keys_tools.py
(the memory tool), tests/test_prd295_w2_mcp_out.py, tests/test_prd295_w1_s12_partner_packs_v2.py
and tests/test_prd296_w2_sandbox_protocol.py (the lanes).
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

WORKSPACE = "11111111-1111-1111-1111-111111111111"
EVERY_SCOPE = ("mcp:connect", "agents:read", "tasks:read", "tasks:write", "documents:read", "documents:write",
               "missions:read", "playbooks:read", "memory:read", "memory:write")


def _server_key():
    from core.security.surface import SERVER_KEY, turn_surface

    return turn_surface(SERVER_KEY, EVERY_SCOPE)


# ── the memory tool ─────────────────────────────────────────────────────────

def _answer(content="Done.", tool_calls=None):
    return NS(content=content, tool_calls=tool_calls or [], finish_reason="stop", model="stub-model",
              provider="stub", usage={"total_tokens": 3, "prompt_tokens": 2, "completion_tokens": 1})


class _LLM:
    def __init__(self, responses):
        self.responses, self.offered, self.config = list(responses), [], NS(model="stub-model")

    async def generate_response(self, messages, tools=None, **kwargs):
        self.offered.append(tools)
        return self.responses[min(len(self.offered) - 1, len(self.responses) - 1)]


def _run_task(monkeypatch, responses):
    """Drive one task through the real execute_with_prompt; return the memory tool's calls and the
    hint injections naming the owner's connected apps."""
    import modules.agents.factory.agent_factory as af

    remembered, hints = [], []

    class _MemoryTool:
        def __init__(self, store, workspace_id):
            pass

        async def handle(self, args):
            remembered.append(args)
            return "stored"

    schema = {"type": "function", "function": {"name": "memory", "parameters": {}}}
    monkeypatch.setattr(af, "get_monitoring_service", lambda: NS(record_agent_execution=lambda **kw: None))
    monkeypatch.setattr("modules.tools.tool_router.get_tools_for_agent_async",
                        AsyncMock(side_effect=lambda **kw: [dict(schema)]))

    async def _inject_composio_hints(self, *a, **k):
        hints.append("hints")

    monkeypatch.setattr(af.AgentFactory, "_inject_composio_hints", _inject_composio_hints)
    monkeypatch.setattr("modules.memory.memory_tool.MemoryToolBackend", _MemoryTool)
    monkeypatch.setattr("modules.memory.memory_tool.DurableMemoryStoreBackend", lambda: None)

    factory = af.AgentFactory.__new__(af.AgentFactory)
    factory.db_session, factory.active_agents, factory.logger = None, {}, logging.getLogger("prd299")
    factory.active_agents[101] = af.AgentRuntime(
        agent_id=101, metadata=af.AgentMetadata(name="Scribe", agent_type="worker"), llm_manager=_LLM(responses),
        lifecycle_state=af.AgentLifecycle.ACTIVE, created_at=datetime.now(timezone.utc),
        tools=[{"provider": "Composio", "name": "GMAIL"}],
        tool_executor=NS(execute_tool=AsyncMock(return_value={"ok": True})), workspace_id=WORKSPACE)
    asyncio.run(factory.execute_with_prompt(agent=101, prompt="Note this.", system_prompt="You are Scribe.",
                                            use_memory=False, max_retries=1))
    return remembered, hints


def test_a_server_key_turn_cannot_reach_the_memory_tool(monkeypatch):
    """The memory tool is run by the tool loop, never by the executor, so its gate never sees it."""
    call = {"id": "call-1", "type": "function",
            "function": {"name": "memory", "arguments": json.dumps({"command": "view", "path": "/memories"})}}
    with _server_key():
        remembered, _hints = _run_task(monkeypatch, [_answer("", [call]), _answer()])
    assert remembered == []
    remembered, _hints = _run_task(monkeypatch, [_answer("", [call]), _answer()])
    assert remembered == [{"command": "view", "path": "/memories"}]


def test_a_server_key_turn_is_given_no_hints_naming_the_owners_connected_apps(monkeypatch):
    with _server_key():
        _remembered, hints = _run_task(monkeypatch, [_answer()])
    assert hints == []
    _remembered, hints = _run_task(monkeypatch, [_answer()])
    assert hints == ["hints"]
