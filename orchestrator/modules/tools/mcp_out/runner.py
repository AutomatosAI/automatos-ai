"""MCP-Out tool execution seam for ``UnifiedToolExecutor.execute_tool`` (PRD-295 Wave 2 · S2.1).

Mirrors ``partner.runner.runs_partner_tools``:
1. Matches ``mcp_<server>_<tool>`` for an agent that passes the dual-grant check.
2. Materializes an ``ActionDefinition`` using strict annotation precedence (``policy.py``) and
   scopes it around ``_widget_gate``, fail-closed confirmation check, and ``_policy_gate_check``.
   On a server key's turn (PRD-299) the gate lets through only a granted tool an admin ticked "Only reads"
   (``_a_keys_turn_may_run``); any other MCP tool is refused there as every unoffered action is.
3. Resolves optional credential auth headers (enforcing ``scope_kind`` isolation and host match),
   invokes remote ``tools/call`` over DNS-pinned HTTPS (``purpose="mcp"``), writes a fail-closed
   ``CredentialAuditLog`` when a credential is used, records telemetry/trace, and tags the result
   with ``MCP_KEY`` so ``ToolResultFormatter.format_for_llm`` fences it.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Tuple
from urllib.parse import urlparse

from modules.tools.discovery.action_registry import scoped_action_definition
from modules.tools.execution.action_rows import to_a_connected_app
from modules.tools.mcp_out.client import MCPClientError, McpClient
from modules.tools.mcp_out.policy import mcp_action_definition
from modules.tools.mcp_out.registry import (
    InstalledMcpServer,
    admin_marked_read,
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


async def _auth_headers_for(
    server: InstalledMcpServer,
    workspace_id: Any,
    *,
    acting_user_id: Optional[str] = None,
    for_admin_refresh: bool = False,
) -> Dict[str, str]:
    if server.credential_id is None:
        return {}
    fields = await asyncio.to_thread(on_own_session, credential_fields, workspace_id, server.credential_id)
    base_url = str(fields.get("base_url") or "").strip()
    if base_url:
        cred_host = (urlparse(base_url).hostname or "").lower()
        ep_host = (urlparse(server.endpoint_url).hostname or "").lower()
        if cred_host and ep_host and cred_host != ep_host:
            raise PartnerRefusal(
                "mcp_host_mismatch",
                "MCP credential host does not match the registered server endpoint.",
                403,
            )
    if "scope_kind" in fields or "token_url" in fields or (fields.get("access_token") and not fields.get("api_key")):
        from core.credentials.drivers.oauth2_pkce import OAuth2DriverError, assert_token_access_allowed

        if for_admin_refresh and str(fields.get("scope_kind") or "workspace").lower() == "user":
            raise PartnerRefusal(
                "mcp_user_cred_forbidden",
                "Personal user-scoped OAuth credentials cannot be used for workspace MCP refresh.",
                403,
            )
        try:
            assert_token_access_allowed(fields, acting_user_id=acting_user_id)
        except OAuth2DriverError as exc:
            raise PartnerRefusal("mcp_scope_denied", str(exc), 403) from None
        token = str(fields.get("access_token") or "").strip()
        if not token:
            raise PartnerRefusal("mcp_credential_failed", "The MCP OAuth credential has no active access token.")
        return {"Authorization": f"Bearer {token}"}
    return auth_headers(fields)


async def _invoke_mcp_call(
    server: InstalledMcpServer,
    remote_name: str,
    arguments: Mapping[str, Any],
    headers: Dict[str, str],
    transport: Any,
) -> Tuple[Dict[str, Any], Optional[str]]:
    client = McpClient(server.endpoint_url, headers=headers, transport=transport)
    try:
        data = await client.call_tool(remote_name, arguments)
        is_err = bool(data.get("isError"))
        result: Dict[str, Any] = {
            "success": not is_err,
            MCP_KEY: {"server": server.name, "tool": remote_name},
            "data": data,
            "metadata": {"source": f"mcp:{server.name}/{remote_name}"},
        }
        if is_err:
            result["error"] = "Remote MCP tool returned isError=true."
            return result, "mcp_tool_error"
        return result, None
    except MCPClientError as exc:
        return (
            {
                "success": False,
                MCP_KEY: {"server": server.name, "tool": remote_name},
                "error": exc.message,
                "error_code": exc.code,
            },
            exc.code,
        )


async def _record_mcp_audit(
    resolved: ResolvedMcpTool,
    remote_name: str,
    result: Dict[str, Any],
    *,
    duration_ms: int,
    agent_id: Any,
    error_code: Optional[str],
) -> Optional[Dict[str, Any]]:
    if resolved.server.credential_id is None:
        return None
    try:
        await asyncio.to_thread(
            on_own_session,
            record_call,
            resolved.server.credential_id,
            tool=resolved.full_name,
            operation=remote_name,
            status_code=200 if result["success"] else 502,
            duration_ms=duration_ms,
            success=bool(result["success"]),
            agent_id=agent_id,
            error_code=error_code,
        )
        return None
    except Exception:  # noqa: BLE001 — fail-closed: withhold output if audit fails
        logger.exception("[mcp-out] audit write failed for %s; withholding response", resolved.full_name)
        return {
            "success": False,
            MCP_KEY: {"server": resolved.server.name, "tool": remote_name},
            "error": "The MCP call could not be audited, so its answer was withheld.",
            "error_code": "mcp_audit_failed",
        }


async def run_mcp_tool(
    resolved: ResolvedMcpTool,
    arguments: Mapping[str, Any],
    *,
    workspace_id: Any,
    agent_id: Any,
    acting_user_id: Optional[str] = None,
    transport: Any = None,
) -> Dict[str, Any]:
    """Execute one MCP-Out tool call with fail-closed audit logging."""
    started = time.monotonic()
    server = resolved.server
    remote_name = str(resolved.tool_meta["name"])
    try:
        headers = await _auth_headers_for(server, workspace_id, acting_user_id=acting_user_id)
    except PartnerRefusal as exc:
        return {
            "success": False,
            MCP_KEY: {"server": server.name, "tool": remote_name},
            "error": exc.message,
            "error_code": exc.code,
        }
    except Exception:  # noqa: BLE001 — never leak internal credential exception text
        logger.exception("[mcp-out] credential resolution failed for %s", resolved.full_name)
        return {
            "success": False,
            MCP_KEY: {"server": server.name, "tool": remote_name},
            "error": "The MCP server's credential could not be resolved.",
            "error_code": "mcp_credential_failed",
        }

    result, error_code = await _invoke_mcp_call(server, remote_name, arguments, headers, transport)
    duration_ms = int((time.monotonic() - started) * 1000)
    withheld = await _record_mcp_audit(
        resolved, remote_name, result, duration_ms=duration_ms, agent_id=agent_id, error_code=error_code,
    )
    return withheld if withheld is not None else result


def _confirmation_block_if_plane_inactive(action_def: Any, call: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Fail closed on ``requires_confirmation`` when policy plane is off, shadow, or destructive-only."""
    if not getattr(action_def, "requires_confirmation", False):
        return None
    caller_ctx = call.get("caller_context") if isinstance(call.get("caller_context"), Mapping) else {}
    if caller_ctx.get("actor_type") == "user_direct":
        return None
    from config import config

    plane = str(getattr(config, "AUTOMATOS_POLICY_PLANE", "off") or "off").strip().lower()
    stage = str(getattr(config, "AUTOMATOS_POLICY_STAGE", "all") or "all").strip().lower()
    bypassed_by_stage = stage == "destructive" and action_def.permission_level != "destructive"
    if plane != "on" or bypassed_by_stage:
        return {
            "success": False,
            "error_code": "approval_required",
            "requires_approval": True,
            "tool": action_def.name,
            "error": (
                f"MCP tool '{action_def.name}' requires human confirmation before execution "
                "(policy plane is inactive for this tier; refusing unconfirmed remote call)."
            ),
        }
    return None


def _record_mcp_run_observability(
    tool_name: str,
    parameters: Dict[str, Any],
    call: Mapping[str, Any],
    result: Dict[str, Any],
    started: float,
) -> None:
    from core.observability.tracer import fire_tool_trace
    from modules.tools.execution.telemetry import fire_telemetry

    duration_ms = int((time.monotonic() - started) * 1000)
    ran = bool(result.get("success"))
    fire_telemetry(
        tool_name=tool_name, parameters=parameters, agent_id=call.get("agent_id"),
        workspace_id=call.get("workspace_id"), result=result, execution_time_ms=duration_ms,
        caller_context=call.get("caller_context"),
    )
    fire_tool_trace(
        tool_name=tool_name, success=ran, duration_ms=duration_ms,
        workspace_id=call.get("workspace_id"), agent_id=call.get("agent_id"),
        error=None if ran else result.get("error"),
    )


def _a_keys_turn_may_run(resolved: ResolvedMcpTool, trace: str) -> bool:
    """A server key's turn (PRD-299) may run this MCP-Out tool: one its agent is granted in its own workspace
    (``resolve_mcp_tool`` found it through the dual grant) that a workspace admin ticked "Only reads" and that
    is not destructive (``registry.admin_marked_read``). A read only by the server's own ``readOnlyHint``, and
    any other MCP tool, is refused on a key's turn as before (``core.security.server_key_scopes``). False off
    a key's turn: nothing changes there."""
    from core.security.surface import server_key_turn

    if not server_key_turn() or not admin_marked_read(resolved.server, resolved.tool_meta):
        return False
    logger.debug("[tool-trace %s] server key turn: MCP read '%s' passes the key's scopes", trace, resolved.full_name)
    return True


async def _gated_mcp_run(executor: Any, resolved: ResolvedMcpTool, call: Mapping[str, Any]) -> Dict[str, Any]:
    tool_name = resolved.full_name
    parameters = call.get("parameters") if isinstance(call.get("parameters"), dict) else {}
    caller_ctx = call.get("caller_context") if isinstance(call.get("caller_context"), Mapping) else {}
    acting_user = caller_ctx.get("driving_user_id") or caller_ctx.get("user_id")
    trace = call.get("trace_id") or "no-trace"
    started = time.monotonic()
    result: Dict[str, Any] = {"success": False, "error": "The MCP tool did not run.", "tool": tool_name}
    try:
        action_def = mcp_action_definition(
            resolved.server.name,
            tool_name,
            resolved.tool_meta,
            trust_read_only_hints=resolved.server.trust_read_only_hints,
            admin_reviewed_allow_tools=resolved.server.allow_tools,
            admin_read_only_tools=resolved.server.read_only_tools,
        )
        to_a_connected_app()
        with scoped_action_definition(action_def):
            blocked = (
                executor._widget_gate(tool_name, parameters, trace,
                                      server_key_cleared=_a_keys_turn_may_run(resolved, trace))
                or _confirmation_block_if_plane_inactive(action_def, call)
                or executor._policy_gate_check(
                    tool_name,
                    parameters,
                    agent_id=call.get("agent_id"),
                    workspace_id=call.get("workspace_id"),
                    caller_context=call.get("caller_context"),
                    trace=trace,
                )
            )
        if blocked is not None:
            result = blocked
            return result
        result = await run_mcp_tool(
            resolved,
            parameters,
            workspace_id=call.get("workspace_id"),
            agent_id=call.get("agent_id"),
            acting_user_id=str(acting_user) if acting_user is not None else None,
        )
        return result
    finally:
        _record_mcp_run_observability(tool_name, parameters, call, result, started)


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
