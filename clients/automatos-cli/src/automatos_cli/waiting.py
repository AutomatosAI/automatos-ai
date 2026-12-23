"""Human-in-the-loop approval waiting loop and ``--wait`` orchestration (PRD-302 US-302-06, D7)."""
from __future__ import annotations

import math
import sys
import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from automatos_cli.client import McpClient
from automatos_cli.config import redact_secret
from automatos_cli.context import AppContext
from automatos_cli.errors import (
    ConfigError,
    PermissionDeniedError,
    ToolResult,
    TransientError,
    WaitTimeoutError,
)
from automatos_cli.exit_codes import ExitCode
from automatos_cli.output import OutputMode, emit_data, emit_tool_result, emit_waiting

DEFAULT_WAIT_TIMEOUT = 600.0
DEFAULT_WAIT_INTERVAL = 3.0
MAX_POLL_INTERVAL = 10.0
CHAT_ACTION_TIMEOUT = 120.0
CHAT_TURN_WAIT_SECONDS = 90.0
DEFAULT_ACTION_TIMEOUT = 30.0
FEED_ACTION_TIMEOUT = 120.0  # a call that runs a dashboard's feeds waits for the apps they read


def warn_if_short_chat_timeout(timeout: Optional[float]) -> None:
    """Warn when an explicit ``--timeout`` is at or below the server's 90s chat turn wait."""
    if timeout is not None and timeout <= CHAT_TURN_WAIT_SECONDS:
        sys.stderr.write(
            f"Warning: --timeout {timeout:g}s is <= 90s; server chat turns wait up to 90s before returning.\n"
        )


def validate_wait_options(timeout: float, interval: float) -> None:
    """Reject NaN, infinity, zero, or negative wait bounds before any action executes."""
    if not (math.isfinite(timeout) and timeout > 0):
        raise ConfigError("--wait-timeout must be a finite positive number of seconds.")
    if not (math.isfinite(interval) and interval > 0):
        raise ConfigError("--interval / --wait-interval must be a finite positive number of seconds.")


def ensure_can_wait(client: McpClient) -> None:
    """Verify the active server key holds ``approvals:read`` (``get_approval``) BEFORE running ``--wait``."""
    tools = client.list_tools(all_tools=False)
    if not any(t.get("name") == "get_approval" for t in tools):
        raise PermissionDeniedError(
            "This server key does not hold 'approvals:read' (get_approval is unavailable) and cannot --wait."
        )


def _evaluate_approved_view(view: Mapping[str, Any], approval_id: int) -> Optional[Tuple[ExitCode, Optional[str]]]:
    """Evaluate a ``key_view`` whose status is ``approved``; return None to keep polling for outcome/answer."""
    yours = view.get("yours")
    if yours is not True:
        return (
            ExitCode.OK,
            f"Approval #{approval_id} approved (outcome is hidden for approvals raised by another caller).",
        )
    if view.get("kind") == "question":
        return (ExitCode.OK, None) if view.get("answer") is not None else None
    outcome = view.get("outcome")
    if outcome is None:
        return None  # Person clicked Approve; resumed execution has not finished writing outcome yet
    if isinstance(outcome, Mapping) and outcome.get("success") is True:
        return ExitCode.OK, None
    err_msg = (outcome.get("message") if isinstance(outcome, Mapping) else None) or "Approved action failed."
    return ExitCode.ACTION_ERROR, str(err_msg)


def _evaluate_view(view: Mapping[str, Any], approval_id: int) -> Optional[Tuple[ExitCode, Optional[str]]]:
    status = str(view.get("status") or "pending").lower()
    if status == "pending":
        return None
    if status == "approved":
        return _evaluate_approved_view(view, approval_id)
    if status in ("denied", "revoked"):
        return ExitCode.APPROVAL_DENIED, f"Approval #{approval_id} was {status}."
    if status == "expired":
        return ExitCode.APPROVAL_EXPIRED, f"Approval #{approval_id} expired."
    return ExitCode.ACTION_ERROR, f"Unexpected approval status '{status}' for #{approval_id}."


def _unwrap_approval_view(data: Any) -> Dict[str, Any]:
    """``get_approval`` returns ``{"approval": <key_view>}`` on the wire; unwrap cleanly."""
    if isinstance(data, Mapping):
        inner = data.get("approval")
        if isinstance(inner, Mapping):
            return dict(inner)
        return dict(data)
    return {"raw": data}


def wait_for_approval(
    client: McpClient,
    approval_id: int,
    *,
    timeout: float = DEFAULT_WAIT_TIMEOUT,
    interval: float = DEFAULT_WAIT_INTERVAL,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> Tuple[Dict[str, Any], Dict[str, Any], ExitCode, Optional[str]]:
    """Poll ``get_approval`` with capped backoff until terminal decision and recorded outcome.

    Never accepts a truncated response while polling (raises exit 8 instead of misreading pending as decided),
    and tolerates brief transient poll errors by retrying on the next tick until ``timeout`` expires.
    """
    validate_wait_options(timeout, interval)
    deadline = clock_fn() + timeout
    delay = interval
    max_delay = max(MAX_POLL_INTERVAL, interval)
    while True:
        try:
            res = client.call_tool("get_approval", {"approval_id": approval_id}, allow_truncated=False)
        except TransientError:
            remaining = deadline - clock_fn()
            if remaining <= 0:
                raise
            sleep_fn(min(delay, remaining))
            delay = min(delay * 1.5, max_delay)
            continue
        view = _unwrap_approval_view(res.data)
        decision = _evaluate_view(view, approval_id)
        if decision is not None:
            code, note = decision
            return view, res.raw_rpc, code, note
        remaining = deadline - clock_fn()
        if remaining <= 0:
            raise WaitTimeoutError(f"Timed out after {timeout:g}s waiting on approval #{approval_id}.")
        sleep_fn(min(delay, remaining))
        delay = min(delay * 1.5, max_delay)


def emit_wait_outcome(
    view: Dict[str, Any],
    raw_rpc: Dict[str, Any],
    code: ExitCode,
    note: Optional[str],
    mode: OutputMode,
    *,
    secret: Optional[str] = None,
) -> None:
    """Emit waited approval output (preserving ``--raw`` envelope) and exit non-zero when needed."""
    if note:
        sys.stderr.write(f"{redact_secret(note, secret)}\n")
    emit_data(view, mode, raw_payload=raw_rpc)
    if code != ExitCode.OK:
        raise SystemExit(int(code))


def execute_action_with_wait(
    ctx: AppContext,
    action: str,
    params: Mapping[str, Any],
    *,
    wait: bool = False,
    wait_timeout: float = DEFAULT_WAIT_TIMEOUT,
    wait_interval: float = DEFAULT_WAIT_INTERVAL,
    default_timeout: float = DEFAULT_ACTION_TIMEOUT,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> ToolResult:
    """Run an action and either pause (exit 3) or poll ``get_approval`` when ``--wait`` is set."""
    if wait:
        validate_wait_options(wait_timeout, wait_interval)
    allow_trunc = ctx.output_mode == OutputMode.RAW
    is_chat = action == "chat_with_agent"
    default_t = CHAT_ACTION_TIMEOUT if is_chat else default_timeout
    min_env_t = CHAT_ACTION_TIMEOUT if is_chat else None
    with ctx.make_client(default_timeout=default_t, min_env_timeout=min_env_t) as client:
        if wait:
            ensure_can_wait(client)
        if is_chat:
            warn_if_short_chat_timeout(ctx.timeout)
        res = client.run_action(action, params, allow_truncated=allow_trunc)
        if res.waiting is None:
            return res
        if not wait:
            emit_waiting(res.waiting, ctx.output_mode, raw_rpc=res.raw_rpc)
            raise SystemExit(int(ExitCode.WAITING_APPROVAL))
        sys.stderr.write(
            f"Approval #{res.waiting.approval_id} ({res.waiting.action}) is waiting for a person in Studio...\n"
        )
        view, raw_rpc, code, note = wait_for_approval(
            client, res.waiting.approval_id,
            timeout=wait_timeout, interval=wait_interval,
            sleep_fn=sleep_fn, clock_fn=clock_fn,
        )
    emit_wait_outcome(view, raw_rpc, code, note, ctx.output_mode, secret=ctx.active_secret)
    raise SystemExit(int(ExitCode.OK))


def run_and_emit(
    ctx: AppContext,
    action: str,
    params: Mapping[str, Any],
    *,
    wait: bool = False,
    wait_timeout: float = DEFAULT_WAIT_TIMEOUT,
    wait_interval: float = DEFAULT_WAIT_INTERVAL,
    default_timeout: float = DEFAULT_ACTION_TIMEOUT,
    table_renderer: Optional[Callable[[Any], Tuple[Tuple[str, ...], list[Tuple[Any, ...]]]]] = None,
    reword: Optional[Callable[[Any], Any]] = None,
) -> None:
    """Shared helper for curated verbs: run action, handle optional wait, and emit formatted output. ``reword`` puts
    the answer's sentences in the command line's words; ``--raw`` is always the answer as the server sent it."""
    res = execute_action_with_wait(
        ctx, action, params, wait=wait, wait_timeout=wait_timeout, wait_interval=wait_interval,
        default_timeout=default_timeout,
    )
    if ctx.output_mode == OutputMode.TABLE and table_renderer is not None:
        headers, rows = table_renderer(res.data)
        emit_data(res.data, ctx.output_mode, table_headers=headers, table_rows=rows)
        return
    if reword is not None and ctx.output_mode != OutputMode.RAW:
        emit_data(reword(res.data), ctx.output_mode)
        return
    emit_tool_result(res, ctx.output_mode)


__all__ = [
    "CHAT_ACTION_TIMEOUT",
    "DEFAULT_ACTION_TIMEOUT",
    "DEFAULT_WAIT_INTERVAL",
    "DEFAULT_WAIT_TIMEOUT",
    "FEED_ACTION_TIMEOUT",
    "emit_wait_outcome",
    "ensure_can_wait",
    "execute_action_with_wait",
    "run_and_emit",
    "validate_wait_options",
    "wait_for_approval",
    "warn_if_short_chat_timeout",
]
