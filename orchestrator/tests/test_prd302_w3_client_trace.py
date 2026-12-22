"""PRD-302 US-302-11 — optional X-Automatos-Client header trace attribution on POST /api/v1/mcp."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List
from uuid import UUID

import httpx
import pytest
from sqlalchemy import text

_CLI_SRC = Path(__file__).resolve().parents[2] / "clients" / "automatos-cli" / "src"
if str(_CLI_SRC) not in sys.path:
    sys.path.insert(0, str(_CLI_SRC))

from automatos_cli.client import McpClient  # noqa: E402
from core import best_effort  # noqa: E402
from services.mcp_server.approvals import key_as_it_stands  # noqa: E402
from services.mcp_server.caller import CLIENT_HEADER, KeyCaller, parse_client_kind  # noqa: E402
from services.mcp_server.runner import KEY_CALL_SOURCE, resume_for_key  # noqa: E402
from tests.helpers_prd299 import (  # noqa: E402
    WORKSPACE_TABLES,
    drop_workspace,
    make_workspace,
    mint_server_key,
    route_client,
)


@pytest.fixture(scope="module")
def engine():
    from sqlalchemy import create_engine
    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = make_workspace(new_session, "prd302-w3-trace")
    yield ws
    drop_workspace(new_session, ws, tables=WORKSPACE_TABLES)


@pytest.mark.parametrize(
    ("header_value", "expected"),
    [
        ("cli/0.1.0", "cli"),
        ("cli/1.2.3-rc.1_build", "cli"),
        ("cli/0.2.0+g1a2b3c", "cli"),
        ("cli/" + "a" * 32, "cli"),
        ("mcp/1.0", "mcp"),
        (None, "mcp"),
        (123, "mcp"),
        ("", "mcp"),
        ("cli", "mcp"),
        ("cli/", "mcp"),
        (" cli/0.1.0", "mcp"),
        ("cli/0.1.0 ", "mcp"),
        ("cli/0.1.0\n", "mcp"),
        ("cli/0.1.0\r\n", "mcp"),
        ("cli/0.1.0 extra", "mcp"),
        ("cli/\u0660.1.0", "mcp"),
        ("cli/" + "a" * 33, "mcp"),
        ("CLI/0.1.0", "mcp"),
        ("curl/8.4.0", "mcp"),
        ("cli:injected/1.0", "mcp"),
    ],
)
def test_parse_client_kind_strictly_validates_header(header_value: Any, expected: str):
    assert parse_client_kind(header_value) == expected


def test_key_caller_canonicalizes_invalid_client_kind():
    ws_id = UUID("00000000-0000-0000-0000-000000000001")
    caller = KeyCaller(workspace_id=ws_id, scopes=("mcp:connect",), principal="sdk:test", client_kind="bad\ninjection")
    assert caller.client_kind == "mcp"
    cli_caller = KeyCaller(workspace_id=ws_id, scopes=("mcp:connect",), principal="sdk:test", client_kind="cli")
    assert cli_caller.client_kind == "cli"


def test_mcp_route_stamps_cli_or_mcp_trace_prefix_and_preserves_telemetry_source(
    new_session, workspace, monkeypatch,
):
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    minted = mint_server_key(new_session, workspace, ("mcp:connect", "tasks:read"))
    principal = f"sdk:{minted['id']}"
    captured: List[Dict[str, Any]] = []
    real_execute = UnifiedToolExecutor.execute_tool

    async def spy_execute(self, *args, **kwargs):
        captured.append({"trace_id": kwargs.get("trace_id"), "caller_context": dict(kwargs.get("caller_context") or {})})
        return await real_execute(self, *args, **kwargs)

    monkeypatch.setattr(UnifiedToolExecutor, "execute_tool", spy_execute)

    tc = route_client(monkeypatch)
    try:
        run_action_rpc = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "run_action", "arguments": {"action": "platform_list_tasks", "params": {}}},
        }
        direct_tool_rpc = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "platform_list_tasks", "arguments": {}},
        }
        auth = {"Authorization": f"Bearer {minted['key']}"}

        # 1. Valid CLI header (case-insensitive) via run_action -> cli:{principal}:{action}.
        r1 = tc.post("/api/v1/mcp", json=run_action_rpc, headers={**auth, CLIENT_HEADER.lower(): "cli/0.1.0"})
        assert r1.status_code == 200 and not r1.json()["result"].get("isError")
        assert len(captured) == 1
        assert captured[-1]["trace_id"] == f"cli:{principal}:platform_list_tasks"
        assert captured[-1]["caller_context"]["telemetry_source"] == KEY_CALL_SOURCE

        # 2. Direct offered-tool call with CLI header -> cli:{principal}:{action}.
        r2 = tc.post("/api/v1/mcp", json=direct_tool_rpc, headers={**auth, CLIENT_HEADER: "cli/0.1.0"})
        assert r2.status_code == 200 and not r2.json()["result"].get("isError")
        assert len(captured) == 2
        assert captured[-1]["trace_id"] == f"cli:{principal}:platform_list_tasks"
        assert captured[-1]["caller_context"]["telemetry_source"] == KEY_CALL_SOURCE

        # 3. Missing header -> defaults to mcp:{principal}:{action}.
        r3 = tc.post("/api/v1/mcp", json=run_action_rpc, headers=auth)
        assert r3.status_code == 200 and not r3.json()["result"].get("isError")
        assert len(captured) == 3
        assert captured[-1]["trace_id"] == f"mcp:{principal}:platform_list_tasks"
        assert captured[-1]["caller_context"]["telemetry_source"] == KEY_CALL_SOURCE

        # 4. Malformed/unknown header -> defaults to mcp:{principal}:{action}.
        r4 = tc.post("/api/v1/mcp", json=run_action_rpc, headers={**auth, CLIENT_HEADER: "evil/1.0"})
        assert r4.status_code == 200 and not r4.json()["result"].get("isError")
        assert len(captured) == 4
        assert captured[-1]["trace_id"] == f"mcp:{principal}:platform_list_tasks"
        assert captured[-1]["caller_context"]["telemetry_source"] == KEY_CALL_SOURCE

        # 5. Real automatos McpClient sends X-Automatos-Client: cli/<version> and produces cli: trace.
        def forward(req: httpx.Request) -> httpx.Response:
            resp = tc.request(req.method, req.url.raw_path.decode("ascii"), content=req.content, headers=dict(req.headers))
            return httpx.Response(resp.status_code, headers=dict(resp.headers), content=resp.content)

        with McpClient("http://testserver", minted["key"], allow_insecure_http=True, transport=httpx.MockTransport(forward)) as client:
            client.run_action("platform_list_tasks", {})
        assert len(captured) == 5
        assert captured[-1]["trace_id"] == f"cli:{principal}:platform_list_tasks"
        assert captured[-1]["caller_context"]["telemetry_source"] == KEY_CALL_SOURCE

        # 6. Verify persisted tool_execution_logs preserve PRD-299 US-104 safety invariants.
        # They are written on the best-effort threads, after the answer: wait for the last one.
        assert best_effort.drain()
        with new_session() as db:
            rows = db.execute(
                text(
                    "SELECT telemetry_source, user_id, agent_id FROM tool_execution_logs "
                    "WHERE workspace_id = :ws"
                ),
                {"ws": str(workspace)},
            ).fetchall()
        assert len(rows) >= 5
        assert all(src == KEY_CALL_SOURCE and uid is None and aid is None for src, uid, aid in rows)
    finally:
        tc.close()


@pytest.mark.asyncio
async def test_resume_for_key_via_key_as_it_stands_keeps_mcp_trace_prefix(new_session, workspace, monkeypatch):
    from config import config as app_config
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    monkeypatch.setattr(app_config, "MCP_SERVER_ENABLED", True)
    minted = mint_server_key(new_session, workspace, ("mcp:connect", "tasks:read"))
    principal = f"sdk:{minted['id']}"
    captured: List[Dict[str, Any]] = []

    async def fake_execute(self, *args, **kwargs):
        captured.append({"trace_id": kwargs.get("trace_id"), "caller_context": dict(kwargs.get("caller_context") or {})})
        return {"success": True}

    monkeypatch.setattr(UnifiedToolExecutor, "execute_tool", fake_execute)

    with new_session() as db:
        standing = key_as_it_stands(db, UUID(str(workspace)), principal, "platform_list_tasks")
        assert standing.refusal is None and standing.caller is not None
        assert standing.caller.client_kind == "mcp"
        result = await resume_for_key(db, grant_id=99, caller=standing.caller, action="platform_list_tasks", params={})
    assert result == {"success": True}
    assert len(captured) == 1
    assert captured[-1]["trace_id"] == f"mcp:{principal}:platform_list_tasks"
    assert captured[-1]["caller_context"]["telemetry_source"] == KEY_CALL_SOURCE
