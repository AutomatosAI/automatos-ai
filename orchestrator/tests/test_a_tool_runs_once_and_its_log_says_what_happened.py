"""The executor makes each tool call once, and what it records about the call is what the caller was told.

A routed tool that raised a ``TypeError`` was called a second time without its workspace, so whatever it had done it
did twice. Every route now takes the same context and is called once. A call refused before it ran (by a key's
scopes, by policy, or because no integration is connected) was logged as "Unknown dispatch failure"; its log now
holds the refusal the caller got.
"""
from __future__ import annotations

import inspect

import pytest

import modules.tools.execution.unified_executor as unified_executor
from modules.tools.execution.unified_executor import UnifiedToolExecutor
from services.budgets.stopped_work import OUTCOME_UNKNOWN

WORKSPACE = "11111111-1111-1111-1111-111111111111"
TRACE = "turn-1"


@pytest.fixture
def executor(monkeypatch):
    monkeypatch.setattr(UnifiedToolExecutor, "_policy_gate_check", lambda self, *a, **k: None)
    return UnifiedToolExecutor(db_session=None)


@pytest.fixture
def logged(monkeypatch):
    """The results handed to the tool log, in order."""
    results = []
    monkeypatch.setattr(unified_executor, "fire_telemetry", lambda **call: results.append(call["result"]))
    return results


@pytest.mark.asyncio
async def test_a_tool_that_raises_a_type_error_runs_once(executor, logged):
    ran = []

    async def _writes_then_fails(tool_name, parameters, agent_id, **context):
        ran.append(context)
        raise TypeError("unsupported operand")

    executor.tool_routes["write_file"] = _writes_then_fails
    answer = await executor.execute_tool("write_file", {"path": "a", "content": "b"}, agent_id=1,
                                         workspace_id=WORKSPACE, trace_id=TRACE)
    assert [(call["workspace_id"], call["trace_id"]) for call in ran] == [(WORKSPACE, TRACE)]
    assert answer["success"] is False and answer[OUTCOME_UNKNOWN] is True
    assert [result["error"] for result in logged] == ["unsupported operand"]


def test_every_route_takes_the_context_it_is_called_with(executor):
    for name, route in executor.tool_routes.items():
        inspect.signature(route).bind(name, {}, 1, workspace_id=WORKSPACE, trace_id=TRACE, caller_context=None)


@pytest.mark.asyncio
async def test_an_http_request_is_run_for_its_workspace(executor, monkeypatch):
    seen = {}

    async def _request(_executor, _name, _parameters, _agent_id, **context):
        seen.update(context)
        return {"success": True}

    monkeypatch.setattr(unified_executor.exec_shell, "execute_http_request", _request)
    await executor.execute_tool("http_request", {"url": "https://api.example.com"}, agent_id=1,
                                workspace_id=WORKSPACE, trace_id=TRACE)
    assert seen == {"workspace_id": WORKSPACE, "trace_id": TRACE}


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["_widget_gate", "_policy_gate_check"])
async def test_a_refused_call_is_logged_with_its_refusal(executor, logged, monkeypatch, gate):
    refusal = {"success": False, "error": "This key may not do that.", "tool": "write_file"}
    monkeypatch.setattr(UnifiedToolExecutor, gate, lambda self, *a, **k: dict(refusal))
    answer = await executor.execute_tool("write_file", {"path": "a", "content": "b"}, agent_id=1)
    assert answer["error"] == refusal["error"]
    assert [result["error"] for result in logged] == [refusal["error"]]


@pytest.mark.asyncio
async def test_a_call_to_an_app_nobody_connected_is_logged_as_unavailable(executor, logged, monkeypatch):
    monkeypatch.setattr("core.composio.client.composio_available", lambda: False)
    await executor.execute_tool("composio_execute", {"action": "GMAIL_FETCH_EMAILS", "params": {}}, agent_id=1)
    assert [result.get("error_code") for result in logged] == ["integrations_unavailable"]
