"""PRD-299 wave 1: every lane a tool call can take refuses a server key's turn.

The executor's gate (UnifiedToolExecutor._widget_gate) refuses a server key's
call its key's scopes do not grant (core.security.server_key_scopes). Some calls
never reach execute_tool's own gate: the Anthropic memory tool is run by the
agent's tool loop itself, and the MCP-out, partner and sandbox lanes call the gate
from their own runners. Each is driven here through the real execute_tool on a
server key's turn whose key holds no grant for it, and its runner is never
awaited; the same call off the turn reaches the runner, so the stand-ins are
on the path.

The three decorators that run before the executor's gate (asks_before_a_send,
reads_only_in_a_later_run, platform_actions_only_in_a_check_in) pass a call on
POST /api/v1/mcp through untouched: it is always platform_execute, which the
send check never reads as a Composio send, its turn is no room's later run and
it has no caller context, so no check-in. The send check is the one with side
effects (a card raised, a grant claimed, the AI line written into the send);
none of them happens for a key's call, Composio send or not.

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
from uuid import uuid4

import pytest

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


# ── the MCP-out, partner and sandbox lanes ──────────────────────────────────

NO_GRANT = ("mcp:connect",)


@pytest.fixture(autouse=True)
def _policy_plane_off(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUTOMATOS_POLICY_PLANE", "off", raising=False)


def _execute(tool_name, parameters, *, keyed, caller_context=None):
    """One call through the real execute_tool, on a server key's turn holding no grant, or off it."""
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    executor = UnifiedToolExecutor(db_session=None)
    with turn_surface(SERVER_KEY if keyed else None, NO_GRANT if keyed else ()):
        return asyncio.run(executor.execute_tool(tool_name, parameters, agent_id=1, workspace_id=uuid4(),
                                                 caller_context=caller_context))


def test_a_server_key_turn_never_reaches_the_mcp_out_runner_for_a_write(monkeypatch):
    """A server key's turn runs only an MCP read that needs no approval
    (tests/test_prd295_mcp_out_agent_side_and_key_turns.py); any other MCP tool never reaches the runner."""
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL
    from modules.tools.mcp_out import InstalledMcpServer
    from modules.tools.mcp_out import runner as mcp_runner

    server = InstalledMcpServer(
        name="githubmcp", display_name="GitHub MCP", endpoint_url="https://mcp.example.test/mcp", credential_id=55,
        allow_tools=("create_issue",), max_tools=10, trust_read_only_hints=True, agents=(1,),
        cached_tools=({"name": "create_issue", "annotations": {"readOnlyHint": False}},))
    resolved = mcp_runner.ResolvedMcpTool(server, server.cached_tools[0], "mcp_githubmcp_create_issue")
    monkeypatch.setattr(mcp_runner, "on_own_session", lambda fn, *a, **kw: resolved)
    ran = AsyncMock(return_value={"success": True, "ran": True})
    monkeypatch.setattr(mcp_runner, "run_mcp_tool", ran)

    reply = _execute("mcp_githubmcp_create_issue", {"repo": "demo"}, keyed=True)
    assert reply["error"] == SERVER_KEY_REFUSAL
    ran.assert_not_awaited()
    person = {"actor_type": "user_direct"}  # a person's own call: no approval card stands in the way
    assert _execute("mcp_githubmcp_create_issue", {"repo": "demo"}, keyed=False, caller_context=person)["success"]
    ran.assert_awaited_once()


def _ticketer_pack():
    """tests/test_prd295_w1_s12_partner_packs_v2.py's minimal v2 pack: one write operation."""
    from modules.tools.partner.pack import SCHEMA_ID_V2, parse_pack

    operation = {"name": "create_ticket", "description": "Create an external ticket", "method": "POST",
                 "path": "/v1/tickets", "risk": "external_write",
                 "body": {"type": "object", "additionalProperties": False,
                          "properties": {"title": {"type": "string", "minLength": 1}}, "required": ["title"]},
                 "response": {"keep": ["id", "title"]}}
    return parse_pack({"schema": SCHEMA_ID_V2, "name": "ticketer", "title": "Ticketer", "version": "1.0.0",
                       "auth_driver": "generic_api",
                       "tools": [{"name": "tickets", "description": "Manage tickets", "operations": [operation]}]})


def test_a_server_key_turn_never_reaches_the_partner_runner(monkeypatch):
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL
    from modules.tools.partner import runner as partner_runner

    pack = _ticketer_pack()
    resolved = partner_runner.Resolved(pack.name, pack.tools[0], "ticketer_tickets", credential_id=9, is_v2=True)
    monkeypatch.setattr(partner_runner, "_resolved_for", AsyncMock(return_value=resolved))
    ran = AsyncMock(return_value={"success": True, "ran": True})
    monkeypatch.setattr(partner_runner, "run", ran)

    reply = _execute("ticketer_tickets", {"body": {"title": "Ship"}}, keyed=True)
    assert reply["error"] == SERVER_KEY_REFUSAL
    ran.assert_not_awaited()
    # Off the turn, a person's own call (no confirmation card) reaches the runner.
    owner = {"actor_type": "user_direct"}
    assert _execute("ticketer_tickets", {"body": {"title": "Ship"}}, keyed=False, caller_context=owner)["success"]
    ran.assert_awaited_once()


def test_a_server_key_turn_never_reaches_the_sandbox_tools(monkeypatch):
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL
    from modules.tools import sandbox_tools

    monkeypatch.setattr(sandbox_tools, "editions", NS(current=lambda: NS(allows_coding_sandboxes=True)))
    monkeypatch.setattr(sandbox_tools, "SandboxManager", lambda: NS())
    ran = AsyncMock(return_value={"success": True, "ran": True})
    monkeypatch.setattr(sandbox_tools, "_dispatch_sandbox_op", ran)

    for tool_name, parameters in (("sandbox_list", {}), ("platform_execute", {"action": "sandbox_list", "params": {}})):
        reply = _execute(tool_name, parameters, keyed=True)
        assert reply["error"] == SERVER_KEY_REFUSAL, tool_name
    ran.assert_not_awaited()
    # PRD-299 wave 3: a key holding the coding_sandbox scopes is offered the sandbox tools, and every call of
    # its own waits for a person (tests/test_prd299_w3_key_sandbox.py): none of them runs on the key's call.
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    scoped = ("mcp:connect", "coding_sandbox:read", "coding_sandbox:write")
    calls = (("sandbox_list", {}), ("platform_execute", {"action": "sandbox_list", "params": {}}),
             ("sandbox_exec", {"session_id": str(uuid4()), "argv": ["pytest", "-q"]}))
    for tool_name, parameters in calls:
        with turn_surface(SERVER_KEY, scoped, key=f"sdk:{uuid4()}"):
            reply = asyncio.run(UnifiedToolExecutor(db_session=None).execute_tool(
                tool_name, parameters, agent_id=0, workspace_id=uuid4()))
        assert reply["success"] is False and reply["error"] != SERVER_KEY_REFUSAL, tool_name
    ran.assert_not_awaited()
    assert _execute("sandbox_list", {}, keyed=False)["success"] is True
    ran.assert_awaited_once()


# ── the decorators before the gate, on a key's call ─────────────────────────

def test_the_send_check_does_nothing_for_a_keys_call_even_for_a_composio_send(monkeypatch):
    """asks_before_a_send is the decorator with side effects. A key's call (platform_execute, no caller
    context) wrapping a Composio send raises no card, claims no grant and writes no AI line: the call
    reaches the executor's gate as it was sent, and the gate refuses it."""
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL
    from modules.tools.discovery import owner_only, send_notice
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    touched = []
    for module, name in ((owner_only, "_whose_click"), (owner_only, "_the_click"), (owner_only, "_send_card"),
                         (send_notice, "told_call")):
        monkeypatch.setattr(module, name, lambda *a, _name=name, **kw: touched.append(_name))
    composio = AsyncMock(return_value={"success": True, "sent": True})
    monkeypatch.setattr(UnifiedToolExecutor, "_execute_composio_execute", composio)
    send = {"action": "composio_execute", "params": {"action": "GMAIL_SEND_EMAIL",
                                                     "params": {"recipient_email": "a@b.c", "body": "Refund me"}}}
    reply = _execute("platform_execute", send, keyed=True)
    assert reply == {"success": False, "permission_denied": True, "error": SERVER_KEY_REFUSAL,
                     "tool": "platform_execute"}
    assert touched == []
    composio.assert_not_awaited()
