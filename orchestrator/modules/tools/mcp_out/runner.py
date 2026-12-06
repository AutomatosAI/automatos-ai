"""MCP-Out tool execution seam for ``UnifiedToolExecutor.execute_tool`` (PRD-295 Wave 2 · S2.1).

Mirrors ``partner.runner.runs_partner_tools``:
1. Matches ``mcp_<server>_<tool>`` for an agent that passes the dual-grant check.
2. Materializes an ``ActionDefinition`` using strict annotation precedence (``policy.py``) and
   scopes it around ``_widget_gate`` + ``_policy_gate_check``.
3. Resolves optional credential auth headers, invokes remote ``tools/call`` over DNS-pinned HTTPS
   (``purpose="mcp"``), writes a fail-closed ``CredentialAuditLog`` when a credential is used,
   and tags the result with ``MCP_KEY`` so ``ToolResultFormatter.format_for_llm`` fences it.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from modules.tools.discovery.action_registry import scoped_action_definition
from modules.tools.mcp_out.client import MCPClientError, McpClient
from modules.tools.mcp_out.policy import mcp_action_definition
from modules.tools.mcp_out.registry import (
    InstalledMcpServer,
    effective_tools_for_server,
    full_mcp_tool_name,
    granted_mcp_servers,
    installed_mcp_servers,
    split_mcp_tool_name,
)
from modules.tools.partner.request import PartnerRefusal, auth_headers
from modules.tools.partner.store import credential_fields, on_own_session, record_call
from modules.tools.untrusted_output import MCP_KEY

logger = logging.getLogger(__name__)

Execute = Callable[..., Awaitable[Dict[str, Any]]]


@dataclass(frozen=True)
class ResolvedMcpTool:
    server: InstalledMcpServer
    tool_meta: Mapping[str, Any]
    full_name: str


def resolve_mcp_tool(db: Any, workspace_id: Any, agent_id: Any, tool_name: str) -> Optional[ResolvedMcpTool]:
    parts = split_mcp_tool_name(tool_name)
    if parts is None or workspace_id is None or agent_id is None:
        return None
    server_slug, _ = parts
    if server_slug not in granted_mcp_servers(db, agent_id, workspace_id):
        return None
    for server in installed_mcp_servers(db, workspace_id, [server_slug]):
        if int(agent_id) not in server.agents:
            return None
        for meta in effective_tools_for_server(server):
            if full_mcp_tool_name(server.name, str(meta["name"])) == tool_name:
                return ResolvedMcpTool(server=server, tool_meta=meta, full_name=tool_name)
    return None


async def _auth_headers_for(server: InstalledMcpServer, workspace_id: Any) -> Dict[str, str]:
    if server.credential_id is None:
        return {}
    fields = await asyncio.to_thread(on_own_session, credential_fields, workspace_id, server.credential_id)
    if fields.get("access_token") and not fields.get("api_key"):
        return {"Authorization": f"Bearer {fields['access_token']}"}
    return auth_headers(fields)


async def run_mcp_tool(
    resolved: ResolvedMcpTool,
    arguments: Mapping[str, Any],
    *,
    workspace_id: Any,
    agent_id: Any,
    transport: Any = None,
) -> Dict[str, Any]:
    """Execute one MCP-Out tool call with fail-closed audit logging."""
    started = time.monotonic()
    server = resolved.server
    remote_name = str(resolved.tool_meta["name"])
    try:
        headers = await _auth_headers_for(server, workspace_id)
    except (PartnerRefusal, Exception) as exc:  # noqa: BLE001
        return {
            "success": False,
            MCP_KEY: {"server": server.name, "tool": remote_name},
            "error": str(exc),
            "error_code": "mcp_credential_failed",
        }

    client = McpClient(server.endpoint_url, headers=headers, transport=transport)
    error_code: Optional[str] = None
    try:
        data = await client.call_tool(remote_name, arguments)
        result: Dict[str, Any] = {
            "success": not bool(data.get("isError")),
            MCP_KEY: {"server": server.name, "tool": remote_name},
            "data": data,
            "metadata": {"source": f"mcp:{server.name}/{remote_name}"},
        }
        if data.get("isError"):
            error_code = "mcp_tool_error"
            result["error"] = "Remote MCP tool returned isError=true."
    except MCPClientError as exc:
        error_code = exc.code
        result = {
            "success": False,
            MCP_KEY: {"server": server.name, "tool": remote_name},
            "error": exc.message,
            "error_code": exc.code,
        }

    duration_ms = int((time.monotonic() - started) * 1000)
    if server.credential_id is not None:
        try:
            await asyncio.to_thread(
                on_own_session,
                record_call,
                server.credential_id,
                tool=resolved.full_name,
                operation=remote_name,
                status_code=200 if result["success"] else 502,
                duration_ms=duration_ms,
                success=bool(result["success"]),
                agent_id=agent_id,
                error_code=error_code,
            )
        except Exception:  # noqa: BLE001 — fail-closed: withhold output if audit fails
            logger.exception("[mcp-out] audit write failed for %s; withholding response", resolved.full_name)
            return {
                "success": False,
                MCP_KEY: {"server": server.name, "tool": remote_name},
                "error": "The MCP call could not be audited, so its answer was withheld.",
                "error_code": "mcp_audit_failed",
            }
    return result


async def _gated_mcp_run(executor: Any, resolved: ResolvedMcpTool, call: Mapping[str, Any]) -> Dict[str, Any]:
    tool_name = resolved.full_name
    parameters = call.get("parameters") if isinstance(call.get("parameters"), dict) else {}
    trace = call.get("trace_id") or "no-trace"
    action_def = mcp_action_definition(
        resolved.server.name,
        tool_name,
        resolved.tool_meta,
        trust_read_only_hints=resolved.server.trust_read_only_hints,
        admin_reviewed_allow_tools=resolved.server.allow_tools,
    )
    with scoped_action_definition(action_def):
        blocked = executor._widget_gate(tool_name, parameters, trace) or executor._policy_gate_check(
            tool_name,
            parameters,
            agent_id=call.get("agent_id"),
            workspace_id=call.get("workspace_id"),
            caller_context=call.get("caller_context"),
            trace=trace,
        )
    if blocked is not None:
        return blocked
    return await run_mcp_tool(
        resolved,
        parameters,
        workspace_id=call.get("workspace_id"),
        agent_id=call.get("agent_id"),
    )


def runs_mcp_tools(execute: Execute) -> Execute:
    """Wrap ``UnifiedToolExecutor.execute_tool`` so dual-granted MCP-Out tools run here."""
    sig = inspect.signature(execute)

    @functools.wraps(execute)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        tool_name = bound.arguments.get("tool_name")
        workspace_id = bound.arguments.get("workspace_id")
        if workspace_id is None or split_mcp_tool_name(tool_name) is None:
            return await execute(self, *args, **kwargs)
        resolved = await asyncio.to_thread(
            on_own_session, resolve_mcp_tool, workspace_id, bound.arguments.get("agent_id"), tool_name
        )
        if resolved is None:
            return await execute(self, *args, **kwargs)
        return await _gated_mcp_run(self, resolved, bound.arguments)

    return wrapped
