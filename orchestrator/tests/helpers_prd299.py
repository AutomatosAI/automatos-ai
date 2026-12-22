"""PRD-299: shared helpers for the tests of POST /api/v1/mcp and each category a server key reads there.

A test file using these defines a module-scoped ``engine`` fixture (conftest's ``new_session`` binds to it),
as tests/test_afp_w1_server_key_gate.py does; the route itself reads and writes through ``SessionLocal``, on
the same database, so what ``new_session`` commits the route sees.

- ``make_workspace`` / ``drop_workspace``: a workspace of the test's own, and everything the route's calls
  leave in it;
- ``mint_server_key``: a real key, built by ``ApiKeyService`` as the key tests build theirs;
- ``key_request``: a bare request carrying a bearer token, for a gate test;
- ``route_client``: a TestClient on the route alone, with ``MCP_SERVER_ENABLED`` on;
- ``rpc``, ``initialize``, ``list_tools``, ``call_tool``: one JSON-RPC message to the route as a key;
- ``tool_text``, ``tool_json``: a tools/call result's text, and that text read as JSON.
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Iterable, List, Optional

from sqlalchemy import text
from starlette.requests import Request
from tests.helpers_audit_rows import remove_audit_rows

ROUTE = "/api/v1/mcp"
PROTOCOL_VERSION = "2025-11-25"
# What the route's calls may leave in a test's workspace, children first.
WORKSPACE_TABLES = ("tool_execution_logs", "board_tasks", "agents", "sdk_api_keys")


def make_workspace(new_session: Any, name: str = "prd299-mcp") -> str:
    """A committed workspace of the test's own; its id."""
    ws = str(uuid.uuid4())
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), :name)"), {"id": ws, "name": name})
    s.commit()
    s.close()
    return ws


def drop_workspace(new_session: Any, ws: str, tables: Iterable[str] = WORKSPACE_TABLES) -> None:
    """Remove the workspace and the rows ``tables`` hold for it."""
    s = new_session.sweep()
    remove_audit_rows(s, "workspace_id = CAST(:id AS uuid)", id=ws)
    for table in tables:
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:id AS uuid)"), {"id": ws})  # noqa: S608
    s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": ws})
    s.commit()
    s.close()


def mint_server_key(new_session: Any, ws: str, scopes: Iterable[str], *, key_type: str = "server",
                    **limits: Any) -> Dict[str, Any]:
    """A real key in ``ws`` with ``scopes``: ``{"key", "id", ...}`` as ApiKeyService answers."""
    from core.services.api_key_service import ApiKeyService

    s = new_session()
    try:
        return ApiKeyService.create_api_key(s, uuid.UUID(ws), "acme backend", key_type=key_type,
                                            permissions=list(scopes), **limits)
    finally:
        s.close()


def key_request(token: Optional[str] = None, **headers: str) -> Request:
    """A POST request carrying ``token`` as its bearer, for calling a gate directly."""
    pairs = [(k.lower().replace("_", "-").encode(), v.encode()) for k, v in headers.items()]
    if token:
        pairs.append((b"authorization", f"Bearer {token}".encode()))
    return Request({"type": "http", "method": "POST", "path": "/", "headers": pairs, "query_string": b"",
                    "path_params": {}})


def route_client(monkeypatch: Any) -> Any:
    """A TestClient on POST /api/v1/mcp alone, with the route switched on."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import api.mcp_server as mcp_route
    from config import config

    monkeypatch.setattr(config, "MCP_SERVER_ENABLED", True)
    app = FastAPI()
    app.include_router(mcp_route.router)
    return TestClient(app)


def rpc(client: Any, key: Optional[str], method: str, params: Optional[Dict[str, Any]] = None, *,
        rpc_id: Any = 1, list_all: bool = False) -> Any:
    """One JSON-RPC message to the route as ``key``; the HTTP response."""
    message: Dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if rpc_id is not None:
        message["id"] = rpc_id
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return client.post(ROUTE + ("?tools=all" if list_all else ""), json=message, headers=headers)


def initialize(client: Any, key: str, version: str = PROTOCOL_VERSION) -> Dict[str, Any]:
    """The initialize answer's result."""
    return rpc(client, key, "initialize", {"protocolVersion": version, "capabilities": {},
                                           "clientInfo": {"name": "acme", "version": "1"}}).json()["result"]


def list_tools(client: Any, key: str, list_all: bool = False) -> List[Dict[str, Any]]:
    """The tools/list answer's tools."""
    return rpc(client, key, "tools/list", list_all=list_all).json()["result"]["tools"]


def call_tool(client: Any, key: str, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A tools/call answer's result: ``{"content": [...], "isError": ...}``."""
    return rpc(client, key, "tools/call", {"name": name, "arguments": arguments or {}}).json()["result"]


def tool_text(result: Dict[str, Any]) -> str:
    """A tools/call result's text."""
    return "".join(part.get("text", "") for part in result.get("content") or [])


def tool_json(result: Dict[str, Any]) -> Any:
    """A tools/call result's text, read as JSON (a successful action's answer)."""
    return json.loads(tool_text(result))


__all__ = ["PROTOCOL_VERSION", "ROUTE", "WORKSPACE_TABLES", "call_tool", "drop_workspace", "initialize",
           "key_request", "list_tools", "make_workspace", "mint_server_key", "route_client", "rpc", "tool_json",
           "tool_text"]
