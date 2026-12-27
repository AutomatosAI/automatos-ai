"""Policy-gated coding sandbox tools and execution seam (PRD-296 Wave 2 · S2.1).

Exposes five first-class agent tools:
- ``sandbox_create`` (``external_write``, requires confirmation)
- ``sandbox_sync_repo`` (``read``)
- ``sandbox_exec`` (``external_write``, requires confirmation; argv list only)
- ``sandbox_read_artifacts`` (``read``)
- ``sandbox_destroy`` (``internal_write``, no confirmation; an agent ends only its own session)

Never returns raw ``gtok_*`` Git Proxy tokens to the LLM. Every untrusted sandbox stdout,
stderr, or artifact payload is marked with ``EXTERNAL_SOURCE_KEY`` and fenced via
``fence_sandbox_output``.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import logging
import time
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Tuple
from uuid import UUID

from core import editions
from core.database.session_health import rollback_if_aborted
from core.models.sandbox_sessions import NON_AGENT_OWNER_KINDS
from modules.tools.discovery.action_registry import (
    ActionDefinition,
    ActionRegistry,
    scoped_action_definition,
)
from modules.tools.discovery.workflow_step_tools import (
    SANDBOX_STEP_TOOLS,
    WorkflowStepSandboxContext,
    current_workflow_sandbox,
    in_a_workflow_step,
)
from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY
from services.pdlc.app_check import redact_secrets
from services.sandbox.manager import SandboxManager, registered_sandbox_drivers
from services.sandbox.protocol import (
    DEFAULT_EXEC_TIMEOUT_S,
    DEFAULT_MAX_OUTPUT_BYTES,
    SandboxError,
    SandboxPathError,
    SandboxPolicyError,
    fence_sandbox_output,
)

logger = logging.getLogger(__name__)

Execute = Callable[..., Awaitable[Dict[str, Any]]]

MAX_TOOL_ARTIFACT_CHARS = 32_768
NO_OWNER = ""  # a list's owner filter that matches no session
SANDBOXES_OFF = "Coding sandboxes are disabled in this edition configuration."

SANDBOX_TOOL_NAMES = frozenset({
    "sandbox_create",
    "sandbox_list",
    "sandbox_sync_repo",
    "sandbox_exec",
    "sandbox_read_artifacts",
    "sandbox_destroy",
})

_ACTION_SPECS: Dict[str, ActionDefinition] = {
    "sandbox_create": ActionDefinition(
        name="sandbox_create",
        description=(
            "Create an ephemeral isolated coding sandbox bound to a task ID and optional "
            "repository. Issues a short-lived Git Proxy grant inside the backend without "
            "exposing any raw credentials or tokens to the sandbox or model."
        ),
        category="coding_sandbox",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Ticket/task identifier (e.g. 'ISSUE-42')."},
                "image_ref": {"type": "string", "description": "Allowlisted container image ref."},
                "repo": {"type": "string", "description": "Optional 'owner/repo' to bind via Git Proxy."},
                "credential_id": {"type": "integer", "description": "Optional workspace Git credential ID."},
                "allow_write": {"type": "boolean", "description": "Allow pushing to automatos/<task_id>/*."},
                "egress_mode": {"type": "string", "enum": ["proxy_only", "mirror_allowlist"]},
                "ttl_seconds": {"type": "integer", "description": "Session TTL in seconds (capped by config)."},
                "driver": {"type": "string", "description": "Optional explicit sandbox driver name."},
            },
            "required": ["task_id", "image_ref"],
        },
        permission_level="write",
        requires_confirmation=True,
        promoted=True,
        tags=["sandbox", "coding", "external_write"],
    ),
    "sandbox_list": ActionDefinition(
        name="sandbox_list",
        description=(
            "List ephemeral coding sandboxes in this workspace (active by default) with "
            "session_id, task_id, repo, status, and expires_at so running sandboxes can be "
            "inspected, resumed, or destroyed across turns."
        ),
        category="coding_sandbox",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Optional ticket/task ID filter."},
                "include_inactive": {
                    "type": "boolean",
                    "description": "Include destroyed/expired sandboxes (default false).",
                },
                "limit": {"type": "integer", "description": "Maximum rows to return (default 25, max 100)."},
            },
            "required": [],
        },
        permission_level="read",
        requires_confirmation=False,
        promoted=True,
        tags=["sandbox", "coding", "list", "read"],
    ),
    "sandbox_sync_repo": ActionDefinition(
        name="sandbox_sync_repo",
        description=(
            "Clone or sync the session's bound repository into an active coding sandbox via "
            "the Zero-Token Git Branch-Guard Proxy on an allowed automatos/task-<id>-* branch."
        ),
        category="coding_sandbox",
        parameters={
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Active sandbox session UUID."},
                "base_ref": {"type": "string", "description": "Base ref to clone from (default 'main')."},
                "branch_name": {"type": "string", "description": "Target branch under automatos/task-<id>-*."},
                "depth": {"type": "integer", "description": "Optional shallow clone depth (default 1)."},
            },
            "required": ["session_id"],
        },
        permission_level="read",
        requires_confirmation=False,
        promoted=True,
        tags=["sandbox", "coding", "git", "read"],
    ),
    "sandbox_exec": ActionDefinition(
        name="sandbox_exec",
        description=(
            "Execute an explicit argv list inside an active coding sandbox (shell=False; "
            "no shell-string execution). Returns fenced, truncated stdout/stderr and exit code."
        ),
        category="coding_sandbox",
        parameters={
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Active sandbox session UUID."},
                "argv": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Executable and arguments as a non-empty list of strings.",
                },
                "cwd": {"type": "string", "description": "Optional relative working directory inside /workspace."},
                "timeout_s": {"type": "integer", "description": "Timeout in seconds (max 900)."},
            },
            "required": ["session_id", "argv"],
        },
        permission_level="write",
        requires_confirmation=True,
        promoted=True,
        tags=["sandbox", "coding", "exec", "external_write"],
    ),
    "sandbox_read_artifacts": ActionDefinition(
        name="sandbox_read_artifacts",
        description=(
            "Read bounded relative files/artifacts from an active coding sandbox "
            "(traversal and absolute paths are rejected; large or binary files return metadata + digest)."
        ),
        category="coding_sandbox",
        parameters={
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Active sandbox session UUID."},
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Relative paths inside the sandbox workspace.",
                },
            },
            "required": ["session_id", "paths"],
        },
        permission_level="read",
        requires_confirmation=False,
        promoted=True,
        tags=["sandbox", "coding", "artifacts", "read"],
    ),
    "sandbox_destroy": ActionDefinition(
        name="sandbox_destroy",
        description=(
            "Idempotently destroy an ephemeral coding sandbox container/pod and immediately "
            "revoke all associated Git Proxy gtok_* grants."
        ),
        category="coding_sandbox",
        parameters={
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Sandbox session UUID to destroy."},
            },
            "required": ["session_id"],
        },
        permission_level="write",
        requires_confirmation=False,
        promoted=True,
        tags=["sandbox", "coding", "internal_write"],
    ),
}


def register_sandbox_actions(registry: ActionRegistry) -> None:
    """Register all five PRD-296 coding sandbox tools in ``ActionRegistry``."""
    for action_def in _ACTION_SPECS.values():
        registry.register(action_def)


def should_hide_legacy_workspace_exec() -> bool:
    """True when coding sandboxes are active, a permitted driver is registered, and policy plane is on."""
    from config import config

    caps = editions.current()
    if not caps.allows_coding_sandboxes:
        return False
    plane = str(getattr(config, "POLICY_PLANE_MODE", "off") or "off").strip().lower()
    if plane != "on":
        return False
    return bool(set(registered_sandbox_drivers()) & set(caps.allowed_sandbox_drivers))


def _confirmation_block_if_plane_inactive(action_def: ActionDefinition, call: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if not action_def.requires_confirmation:
        return None
    caller_ctx = call.get("caller_context") if isinstance(call.get("caller_context"), Mapping) else {}
    if caller_ctx.get("actor_type") == "user_direct":
        return None
    from config import config

    plane = str(getattr(config, "POLICY_PLANE_MODE", "off") or "off").strip().lower()
    bypassed = plane == "destructive" and action_def.permission_level != "destructive"
    if plane != "on" or bypassed:
        return {
            "success": False,
            "error_code": "approval_required",
            "requires_approval": True,
            "tool": action_def.name,
            "error": (
                f"Sandbox tool '{action_def.name}' requires human confirmation before execution "
                "(policy plane is inactive for this tier; refusing unconfirmed call)."
            ),
        }
    return None


def _encode_artifact_payload(raw: bytes, path: str) -> Dict[str, Any]:
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {
            "encoding": "binary_omitted",
            "size_bytes": len(raw),
            "sha256": digest,
            "truncated": True,
        }
    redacted = redact_secrets(text)
    truncated = len(redacted) > MAX_TOOL_ARTIFACT_CHARS
    snippet = redacted[:MAX_TOOL_ARTIFACT_CHARS] if truncated else redacted
    return {
        "encoding": "utf-8",
        "size_bytes": len(raw),
        "sha256": digest,
        "truncated": truncated,
        "content": fence_sandbox_output(snippet, tool_name=f"sandbox_read_artifacts:{path}"),
    }


async def _op_create(
    manager: SandboxManager, db: Any, params: Mapping[str, Any],
    *, workspace_id: Any, agent_id: Any, user_id: Optional[str],
) -> Dict[str, Any]:
    row, _grant = await manager.create_session(
        db,
        workspace_id=workspace_id,
        task_id=str(params.get("task_id") or ""),
        image_ref=str(params.get("image_ref") or ""),
        repo=params.get("repo"),
        credential_id=params.get("credential_id"),
        allow_write=bool(params.get("allow_write", True)),
        egress_mode=str(params.get("egress_mode") or "proxy_only"),
        ttl_seconds=params.get("ttl_seconds"),
        driver_name=params.get("driver"),
        agent_id=agent_id,
        user_id=user_id,
    )
    return {
        "success": True,
        "tool": "sandbox_create",
        "data": {
            "session_id": str(row.id),
            "driver": row.driver,
            "status": row.status,
            "repo": row.repo,
            "branch_prefix": row.branch_prefix,
            "egress_mode": row.egress_mode,
            "expires_at": row.expires_at.isoformat() if row.expires_at else None,
        },
    }


async def _op_sync_repo(
    manager: SandboxManager, db: Any, params: Mapping[str, Any], *, workspace_id: Any, agent_id: Any,
) -> Dict[str, Any]:
    raw_depth = params.get("depth", 1)
    depth = max(1, int(raw_depth)) if raw_depth is not None else None
    res = await manager.sync_repo(
        db,
        workspace_id=workspace_id,
        session_id=str(params.get("session_id") or ""),
        base_ref=str(params.get("base_ref") or "main"),
        branch_name=params.get("branch_name"),
        depth=depth,
        agent_id=agent_id,
        caller="agent",
    )
    return {
        "success": True,
        "tool": "sandbox_sync_repo",
        "data": {
            "repo": res.repo,
            "branch": res.branch,
            "base_ref": res.base_ref,
            "head_sha": res.head_sha,
            "workdir": res.workdir,
        },
    }


def _active_workflow_sandbox() -> Optional[WorkflowStepSandboxContext]:
    """Return the bound workflow sandbox ONLY when also inside an active workflow step."""
    return current_workflow_sandbox() if in_a_workflow_step() else None


def _workflow_sandbox_call_scope(
    tool_name: str,
    params: Mapping[str, Any],
    bound: Optional[WorkflowStepSandboxContext],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Pin ``session_id`` and build manager ownership kwargs inside a bound workflow step."""
    if bound is None or not in_a_workflow_step():
        return dict(params), {"caller": "agent"}
    if tool_name not in SANDBOX_STEP_TOOLS:
        raise SandboxPolicyError("This workflow step may only use sandbox_exec and sandbox_read_artifacts.")
    requested = str(params.get("session_id") or "").strip()
    if requested and requested != bound.session_id:
        raise SandboxPolicyError("This workflow step may only use its assigned sandbox session.")
    pinned = {**params, "session_id": bound.session_id}
    return pinned, {
        "caller": "workflow_agent",
        "workflow_run_id": UUID(str(bound.workflow_run_id)),
        "workflow_session_id": bound.session_id,
    }


async def _op_exec(
    manager: SandboxManager,
    db: Any,
    params: Mapping[str, Any],
    *,
    workspace_id: Any,
    agent_id: Any,
    scope: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    effective_scope = dict(scope) if scope is not None else {"caller": "agent"}
    res = await manager.exec(
        db,
        workspace_id=workspace_id,
        session_id=str(params.get("session_id") or ""),
        argv=params.get("argv") if isinstance(params.get("argv"), list) else [],
        cwd=params.get("cwd"),
        timeout_s=int(params.get("timeout_s") or DEFAULT_EXEC_TIMEOUT_S),
        max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
        agent_id=agent_id,
        **effective_scope,
    )
    return {
        "success": True,
        "tool": "sandbox_exec",
        EXTERNAL_SOURCE_KEY: "sandbox",
        "data": {
            "exit_code": res.exit_code,
            "command_succeeded": res.exit_code == 0,
            "duration_ms": res.duration_ms,
            "truncated": res.truncated,
            "stdout": fence_sandbox_output(redact_secrets(res.stdout), tool_name="sandbox_exec:stdout"),
            "stderr": fence_sandbox_output(redact_secrets(res.stderr), tool_name="sandbox_exec:stderr"),
        },
    }


async def _op_read_artifacts(
    manager: SandboxManager,
    db: Any,
    params: Mapping[str, Any],
    *,
    workspace_id: Any,
    agent_id: Any,
    scope: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    effective_scope = dict(scope) if scope is not None else {"caller": "agent"}
    paths = params.get("paths") if isinstance(params.get("paths"), list) else []
    files = await manager.read_artifacts(
        db, workspace_id=workspace_id, session_id=str(params.get("session_id") or ""),
        paths=paths, agent_id=agent_id, **effective_scope,
    )
    return {
        "success": True,
        "tool": "sandbox_read_artifacts",
        EXTERNAL_SOURCE_KEY: "sandbox",
        "data": {p: _encode_artifact_payload(raw, p) for p, raw in files.items()},
    }


def _listed_for() -> Optional[str]:
    """Whose sessions a list returns: on a server key's turn (PRD-299) only those the key's own create
    recorded (``user_id`` is the key's principal, as its exec, read, sync and destroy require; a turn with
    no principal matches no row); on every other turn None, every session of the workspace as before."""
    from core.security.surface import server_key_principal, server_key_turn

    if not server_key_turn():
        return None
    return server_key_principal() or NO_OWNER


def _op_list(
    manager: SandboxManager, db: Any, params: Mapping[str, Any], *, workspace_id: Any,
) -> Dict[str, Any]:
    rows = manager.list_sessions(
        db,
        workspace_id=workspace_id,
        task_id=params.get("task_id"),
        include_inactive=bool(params.get("include_inactive", False)),
        limit=int(params.get("limit") or 25),
        user_id=_listed_for(),
        exclude_owner_kinds=NON_AGENT_OWNER_KINDS,
    )
    return {
        "success": True,
        "tool": "sandbox_list",
        "data": {
            "count": len(rows),
            "sessions": [
                {
                    "session_id": str(r.id),
                    "task_id": r.task_id,
                    "agent_id": r.agent_id,
                    "driver": r.driver,
                    "status": r.status,
                    "repo": r.repo,
                    "branch_prefix": r.branch_prefix,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                    "expires_at": r.expires_at.isoformat() if r.expires_at else None,
                }
                for r in rows
            ],
        },
    }


async def _dispatch_sandbox_op(
    manager: SandboxManager,
    db: Any,
    tool_name: str,
    params: Mapping[str, Any],
    *,
    workspace_id: Any,
    agent_id: Any,
    user_id: Optional[str],
    bound: Optional[WorkflowStepSandboxContext] = None,
) -> Dict[str, Any]:
    effective_params, scope = _workflow_sandbox_call_scope(tool_name, params, bound)
    if tool_name == "sandbox_create":
        return await _op_create(manager, db, effective_params, workspace_id=workspace_id, agent_id=agent_id, user_id=user_id)
    if tool_name == "sandbox_list":
        return _op_list(manager, db, effective_params, workspace_id=workspace_id)
    if tool_name == "sandbox_sync_repo":
        return await _op_sync_repo(manager, db, effective_params, workspace_id=workspace_id, agent_id=agent_id)
    if tool_name == "sandbox_exec":
        return await _op_exec(manager, db, effective_params, workspace_id=workspace_id, agent_id=agent_id, scope=scope)
    if tool_name == "sandbox_read_artifacts":
        return await _op_read_artifacts(manager, db, effective_params, workspace_id=workspace_id, agent_id=agent_id, scope=scope)
    destroyed = await manager.destroy_session(
        db, workspace_id=workspace_id, session_id=str(effective_params.get("session_id") or ""),
        agent_id=agent_id, caller="agent",
    )
    return {"success": True, "tool": tool_name, "data": {"destroyed": destroyed}}


def _record_sandbox_observability(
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


def _sandbox_card_subject(parameters: Mapping[str, Any]) -> str:
    """Short human-readable subject suffix for a sandbox tool approval card."""
    repo = str(parameters.get("repo") or "").strip()
    task_id = str(parameters.get("task_id") or "").strip()
    argv = parameters.get("argv")
    if isinstance(argv, list) and argv:
        cmd = " ".join(str(x) for x in argv[:4])[:60]
        return f" ({cmd})"
    if repo and task_id:
        return f" ({repo} · {task_id})"
    label = repo or task_id or str(parameters.get("session_id") or "")[:8]
    return f" ({label})" if label else ""


def _consume_sandbox_grant(
    db: Any,
    workspace_id: Any,
    action_def: ActionDefinition,
    tool_name: str,
    parameters: Dict[str, Any],
) -> Optional[Any]:
    if not action_def.requires_confirmation or workspace_id is None or db is None:
        return None
    from modules.tools.execution import tool_grants

    return tool_grants.consume_tool_grant(
        db, workspace_id, action=tool_name, params=parameters,
        permission_level=action_def.permission_level,
    )


def _attach_sandbox_approval_card(
    db: Any,
    workspace_id: Any,
    action_def: ActionDefinition,
    tool_name: str,
    parameters: Dict[str, Any],
    blocked: Dict[str, Any],
    caller_context: Any,
) -> Dict[str, Any]:
    if not blocked.get("requires_approval") or workspace_id is None or db is None:
        return blocked
    from modules.tools.execution import tool_grants

    ask = {
        **blocked,
        "requires_confirmation": True,
        "action": tool_name,
        "permission_level": action_def.permission_level,
        "message": blocked.get("error") or f"Action '{tool_name}' requires confirmation.",
        "params": parameters,
    }
    return tool_grants.attach_ask_grant(
        db, workspace_id, action=tool_name, params=parameters, ask=ask,
        permission_level=action_def.permission_level,
        description=action_def.description,
        caller_context=caller_context if isinstance(caller_context, dict) else None,
        subject=_sandbox_card_subject(parameters),
    )


def _edition_refusal(tool_name: str, db: Any = None, workspace_id: Any = None) -> Optional[Dict[str, Any]]:
    caps = editions.current()
    if caps.allows_coding_sandboxes:
        return None
    if getattr(caps, "allows_byo_sandboxes", False) and db is not None and workspace_id is not None:
        from services.sandbox.byo_credentials import list_configured_byo_drivers

        try:
            ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        except (TypeError, ValueError):
            ws_uuid = None
        if ws_uuid is not None:
            if list_configured_byo_drivers(db, ws_uuid):
                return None
            if tool_name in ("sandbox_list", "sandbox_destroy"):
                from core.models.sandbox_sessions import STATUS_DESTROYED, STATUS_EXPIRED, SandboxSession
                from services.sandbox.byo_credentials import BYO_DRIVER_CREDENTIAL_TYPES

                has_session = (
                    db.query(SandboxSession.id)
                    .filter(
                        SandboxSession.workspace_id == ws_uuid,
                        SandboxSession.driver.in_(tuple(BYO_DRIVER_CREDENTIAL_TYPES)),
                        SandboxSession.status.notin_((STATUS_DESTROYED, STATUS_EXPIRED)),
                    )
                    .first()
                    is not None
                )
                if has_session:
                    return None
    return {
        "success": False,
        "tool": tool_name,
        "error_code": "sandbox_disabled_in_edition",
        "error": SANDBOXES_OFF,
    }


def _check_sandbox_gates(
    executor: Any,
    action_def: ActionDefinition,
    tool_name: str,
    parameters: Dict[str, Any],
    call: Mapping[str, Any],
    trace: str,
) -> Optional[Dict[str, Any]]:
    ws_id = call.get("workspace_id")
    off = _edition_refusal(tool_name, getattr(executor, "db", None), ws_id)
    if off is not None:
        return off
    caller_ctx = call.get("caller_context")
    with scoped_action_definition(action_def):
        widget = executor._widget_gate(tool_name, parameters, trace)
        if widget is not None:
            return widget
        grant = _consume_sandbox_grant(executor.db, ws_id, action_def, tool_name, parameters)
        if grant is not None:
            base_ctx = dict(caller_ctx) if isinstance(caller_ctx, Mapping) else {}
            approved_ctx = {**base_ctx, "actor_type": "user_direct", "approved_via_grant_id": getattr(grant, "id", None)}
            return executor._policy_gate_check(
                tool_name, parameters,
                agent_id=call.get("agent_id"), workspace_id=ws_id,
                caller_context=approved_ctx, trace=trace,
            )
        blocked = (
            _confirmation_block_if_plane_inactive(action_def, call)
            or executor._policy_gate_check(
                tool_name, parameters,
                agent_id=call.get("agent_id"), workspace_id=ws_id,
                caller_context=caller_ctx, trace=trace,
            )
        )
        if blocked is None:
            return None
        return _attach_sandbox_approval_card(
            executor.db, ws_id, action_def, tool_name, parameters, blocked, caller_ctx,
        )


async def _sandbox_gates(
    executor: Any,
    action_def: ActionDefinition,
    tool_name: str,
    parameters: Dict[str, Any],
    call: Mapping[str, Any],
    trace: str,
) -> Optional[Dict[str, Any]]:
    """The gates a sandbox call clears: None when it may run, else its answer. On a server key's turn (PRD-299
    section 5.5), after the edition and the key's scopes, every call waits for a person at the platform's own
    gate (``sandbox_key_gate``); every other turn clears this lane's gates as before."""
    from core.security.surface import server_key_turn

    if not server_key_turn():
        return _check_sandbox_gates(executor, action_def, tool_name, parameters, call, trace)
    off = _edition_refusal(tool_name, getattr(executor, "db", None), call.get("workspace_id"))
    if off is not None:
        return off
    with scoped_action_definition(action_def):
        refused = executor._widget_gate(tool_name, parameters, trace)
    if refused is not None:
        return refused
    from modules.tools.execution.action_rows import note_start
    from modules.tools.execution.sandbox_key_gate import cleared_for_the_key

    waits = await cleared_for_the_key(
        executor.db, call.get("workspace_id"), tool_name, parameters, call.get("caller_context"),
    )
    if waits is None:
        note_start(executor.db, tool_name, workspace_id=call.get("workspace_id"), risk=action_def.permission_level,
                   trace=trace, caller_context=call.get("caller_context"))
    return waits


def _recorded_for(caller_ctx: Mapping[str, Any]) -> Optional[str]:
    """Who a session the call makes is recorded for: the person driving the call; on a server key's turn
    (PRD-299), whose call has no person, the key's principal (``sdk:<id>``), server-set."""
    from core.security.surface import server_key_principal, server_key_turn

    if server_key_turn():
        return server_key_principal()
    user_id = caller_ctx.get("driving_user_id") or caller_ctx.get("user_id")
    return str(user_id) if user_id is not None else None


async def _run_gated_sandbox_tool(
    executor: Any,
    tool_name: str,
    call: Mapping[str, Any],
    manager: Optional[SandboxManager] = None,
) -> Dict[str, Any]:
    action_def = _ACTION_SPECS[tool_name]
    parameters = call.get("parameters") if isinstance(call.get("parameters"), dict) else {}
    caller_ctx = call.get("caller_context") if isinstance(call.get("caller_context"), Mapping) else {}
    user_id = _recorded_for(caller_ctx)
    trace = call.get("trace_id") or "no-trace"
    started = time.monotonic()
    result: Dict[str, Any] = {"success": False, "error": "Sandbox tool did not run.", "tool": tool_name}
    bound = _active_workflow_sandbox()
    try:
        if bound is not None:
            blocked = _edition_refusal(tool_name, getattr(executor, "db", None), call.get("workspace_id"))
        else:
            blocked = await _sandbox_gates(executor, action_def, tool_name, parameters, call, trace)
        if blocked is not None:
            result = blocked
            return result
        result = await _dispatch_sandbox_op(
            manager or SandboxManager(), executor.db, tool_name, parameters,
            workspace_id=call.get("workspace_id"), agent_id=call.get("agent_id"),
            user_id=user_id, bound=bound,
        )
        return result
    except (SandboxPolicyError, SandboxPathError, SandboxError, ValueError) as exc:
        result = {
            "success": False,
            "tool": tool_name,
            "error": redact_secrets(str(exc)),
            "error_code": type(exc).__name__,
        }
        return result
    except Exception as exc:  # noqa: BLE001 — keep executor loop and DB session intact
        logger.exception("[sandbox] unexpected failure running %s", tool_name)
        result = {"success": False, "tool": tool_name, "error": f"Sandbox failure: {type(exc).__name__}", "error_code": "SandboxInternalError"}
        return result
    finally:
        rollback_if_aborted(getattr(executor, "db", None), tool_name)
        _record_sandbox_observability(tool_name, parameters, call, result, started)


def normalize_platform_execute_params(raw: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Mirror ``UnifiedToolExecutor.execute_tool`` platform_execute normalisation.

    Treats empty ``params`` as missing and merges any top-level keys not already
    present in ``params`` without mutating the caller's dict.
    """
    action = str(raw.get("action") or "").strip()
    nested = raw.get("params")
    action_params = dict(nested) if isinstance(nested, dict) and nested else {}
    for key, val in raw.items():
        if key not in ("action", "params") and key not in action_params:
            action_params[key] = val
    return action, action_params


def _unwrap_sandbox_call(
    tool_name: Any, arguments: Dict[str, Any],
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Match direct ``sandbox_*`` calls and ``platform_execute(action='sandbox_*')`` wrappers."""
    if tool_name in SANDBOX_TOOL_NAMES:
        return str(tool_name), arguments
    if tool_name == "platform_execute" and isinstance(arguments.get("parameters"), dict):
        action, inner = normalize_platform_execute_params(arguments["parameters"])
        if action in SANDBOX_TOOL_NAMES:
            return action, {**arguments, "tool_name": action, "parameters": inner}
    return None


def runs_sandbox_tools(execute: Execute) -> Execute:
    """Wrap ``UnifiedToolExecutor.execute_tool`` so PRD-296 coding sandbox tools run here."""
    sig = inspect.signature(execute)

    @functools.wraps(execute)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        unwrapped = _unwrap_sandbox_call(bound.arguments.get("tool_name"), bound.arguments)
        if unwrapped is None:
            return await execute(self, *args, **kwargs)
        resolved_name, resolved_args = unwrapped
        return await _run_gated_sandbox_tool(self, resolved_name, resolved_args)

    return wrapped


__all__ = [
    "MAX_TOOL_ARTIFACT_CHARS",
    "SANDBOXES_OFF",
    "SANDBOX_TOOL_NAMES",
    "register_sandbox_actions",
    "runs_sandbox_tools",
    "should_hide_legacy_workspace_exec",
]
