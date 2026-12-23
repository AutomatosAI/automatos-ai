"""PRD-311 Wave 3: ``@runs_telemetry_tools`` execution seam for ``UnifiedToolExecutor.execute_tool``.

Mirrors ``modules/tools/mcp_out/runner.py`` and ``modules/tools/partner/runner.py``:
- Intercepts ``telemetry_list_metrics`` and ``telemetry_query``.
- Fails closed on disallowed surfaces (widget, server key, room, end-user, product turn, nobody's-authority, lean turns).
- Fail-closed caller allowlist:
  1. Human turns -> ``owner``/``admin``/``editor`` only (refuses ``viewer``/unknown/unattributed turns with 403).
  2. Verified unattended agent runs (``dashboard_standing.unattended_run`` over ``the_runs_context() | caller_context``) ->
     allowed ONLY with ``unattended=True`` (explicit per-agent grants only; never Auto's implicit workspace access).
  3. Everything else (``None``, ``{}``, webhooks, unknown callers) -> refused 403 fail-closed.
- Runs ``executor._widget_gate`` + ``executor._policy_gate_check`` inside ``scoped_action_definition``.
- Records ``fire_telemetry`` + ``fire_tool_trace`` and explicitly skips ``capture_tool_outcome``.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import time
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Tuple

from core.security.driving_user import SUPER_ADMIN, driving_user_id
from modules.tools.discovery.action_registry import scoped_action_definition
from modules.tools.discovery.dashboard_standing import unattended_run
from modules.tools.execution.held_context import the_runs_context
from modules.tools.execution.policy_asks import off_the_loop
from modules.tools.partner.store import on_own_session
from modules.tools.telemetry.actions import (
    TELEMETRY_LIST_METRICS,
    TELEMETRY_QUERY,
    TELEMETRY_TOOL_NAMES,
    telemetry_action_definition,
)
from modules.tools.telemetry.offer import telemetry_surface_blocked

logger = logging.getLogger(__name__)

Execute = Callable[..., Awaitable[Dict[str, Any]]]
ALLOWED_HUMAN_ROLES = frozenset({"owner", "admin", "editor"})
_HUMAN_INDICATOR_KEYS = ("driving_user_id", "user_id", "conversation_id", "turn_id", "system_role")
SURFACE_BLOCKED_MSG = "Native telemetry tools are not available on this surface."
RBAC_DENIED_MSG = "Workspace viewers and unauthorized callers cannot run telemetry tools."
INTERNAL_ERROR_MSG = "The telemetry tool failed unexpectedly. Try again in a moment."


def _is_human_caller(caller_context: Mapping[str, Any]) -> bool:
    actor_type = str(caller_context.get("actor_type") or "").strip().lower()
    if actor_type in ("user", "human", "user_direct"):
        return True
    return any(caller_context.get(key) not in (None, "") for key in _HUMAN_INDICATOR_KEYS)


def _authorize_caller_sync(
    db: Any,
    workspace_id: Any,
    caller_context: Mapping[str, Any],
    effective_ctx: Mapping[str, Any],
) -> Tuple[bool, Optional[int], bool]:
    """Return ``(allowed, driving_uid, is_unattended)`` using a fail-closed allowlist."""
    if _is_human_caller(caller_context):
        from modules.tools.discovery.handlers_module_pages import role_of_user

        uid = driving_user_id(caller_context)
        super_admin = caller_context.get("system_role") == SUPER_ADMIN
        role = role_of_user(db, workspace_id, uid, super_admin)
        return (role in ALLOWED_HUMAN_ROLES), uid, False
    if unattended_run(effective_ctx) is not None:
        return True, None, True
    return False, None, False


def _record_observability(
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
        tool_name=tool_name,
        parameters=parameters,
        agent_id=call.get("agent_id"),
        workspace_id=call.get("workspace_id"),
        result=result,
        execution_time_ms=duration_ms,
        caller_context=call.get("caller_context"),
    )
    fire_tool_trace(
        tool_name=tool_name,
        success=ran,
        duration_ms=duration_ms,
        workspace_id=call.get("workspace_id"),
        agent_id=call.get("agent_id"),
        error=None if ran else result.get("error"),
    )


async def _check_gates(executor: Any, tool_name: str, parameters: Dict[str, Any], call: Mapping[str, Any], trace: str) -> Optional[Dict[str, Any]]:
    action_def = telemetry_action_definition(tool_name)
    with scoped_action_definition(action_def):
        return executor._widget_gate(tool_name, parameters, trace) or await off_the_loop(
            executor._policy_gate_check,
            tool_name,
            parameters,
            agent_id=call.get("agent_id"),
            workspace_id=call.get("workspace_id"),
            caller_context=call.get("caller_context"),
            trace=trace,
        )


async def _gated_telemetry_run(executor: Any, tool_name: str, call: Mapping[str, Any]) -> Dict[str, Any]:
    raw_params = call.get("parameters")
    parameters = raw_params if isinstance(raw_params, dict) else {}
    workspace_id = call.get("workspace_id")
    agent_id = call.get("agent_id")
    caller_ctx = call.get("caller_context") if isinstance(call.get("caller_context"), Mapping) else {}
    effective_ctx = {**(the_runs_context() or {}), **caller_ctx}
    trace = call.get("trace_id") or "no-trace"
    started = time.monotonic()
    result: Dict[str, Any] = {"success": False, "error": "Telemetry tool did not run.", "tool": tool_name}
    try:
        if raw_params is not None and not isinstance(raw_params, dict):
            result = {"success": False, "error": "parameters must be a JSON object.", "error_code": "telemetry_bad_parameters", "status": 422, "tool": tool_name}
            return result
        if telemetry_surface_blocked() or workspace_id is None:
            result = {"success": False, "error": SURFACE_BLOCKED_MSG, "error_code": "telemetry_surface_blocked", "tool": tool_name}
            return result

        allowed, uid, is_unattended = await asyncio.to_thread(
            on_own_session, _authorize_caller_sync, workspace_id, caller_ctx, effective_ctx
        )
        if not allowed:
            result = {"success": False, "error": RBAC_DENIED_MSG, "error_code": "telemetry_rbac_denied", "status": 403, "tool": tool_name}
            return result

        blocked = await _check_gates(executor, tool_name, parameters, call, trace)
        if blocked is not None:
            result = blocked
            return result

        from modules.tools.telemetry.handlers import run_telemetry_list_metrics, run_telemetry_query

        if tool_name == TELEMETRY_LIST_METRICS:
            result = await run_telemetry_list_metrics(workspace_id, agent_id, parameters, user_id=uid, unattended=is_unattended)
        elif tool_name == TELEMETRY_QUERY:
            result = await run_telemetry_query(workspace_id, agent_id, parameters, user_id=uid, unattended=is_unattended)
        return result
    except Exception:  # noqa: BLE001 — never leak internal stack/driver/vault errors to the model
        logger.exception("[telemetry-tools] %s failed unexpectedly (trace=%s)", tool_name, trace)
        result = {"success": False, "error": INTERNAL_ERROR_MSG, "error_code": "telemetry_internal_error", "status": 500, "tool": tool_name}
        return result
    finally:
        _record_observability(tool_name, parameters, call, result, started)


def runs_telemetry_tools(execute: Execute) -> Execute:
    """Decorator for ``UnifiedToolExecutor.execute_tool`` handling native telemetry tools."""
    sig = inspect.signature(execute)

    @functools.wraps(execute)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        tool_name = bound.arguments.get("tool_name")
        if tool_name not in TELEMETRY_TOOL_NAMES:
            return await execute(self, *args, **kwargs)
        return await _gated_telemetry_run(self, tool_name, bound.arguments)

    return wrapped


__all__ = ["INTERNAL_ERROR_MSG", "RBAC_DENIED_MSG", "SURFACE_BLOCKED_MSG", "runs_telemetry_tools"]
