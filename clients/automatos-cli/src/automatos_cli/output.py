"""Output rendering with strict stdout/stderr separation (PRD-302 §5.5, D10)."""
from __future__ import annotations

import json
import os
import sys
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, TextIO

from automatos_cli.config import ENV_OUTPUT, redact_secret
from automatos_cli.errors import CliError, ToolResult, WaitingApproval


class OutputMode(str, Enum):
    TABLE = "table"
    JSON = "json"
    QUIET = "quiet"
    RAW = "raw"


def resolve_output_mode(
    *,
    as_json: bool = False,
    quiet: bool = False,
    raw: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> OutputMode:
    if raw:
        return OutputMode.RAW
    if as_json:
        return OutputMode.JSON
    if quiet:
        return OutputMode.QUIET
    environ = env if env is not None else os.environ
    env_mode = (environ.get(ENV_OUTPUT) or "").strip().lower()
    return {
        "json": OutputMode.JSON,
        "quiet": OutputMode.QUIET,
        "raw": OutputMode.RAW,
    }.get(env_mode, OutputMode.TABLE)


def _format_cell(val: Any, max_width: int = 60) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (dict, list)):
        text = json.dumps(val, separators=(",", ":"), ensure_ascii=False)
    else:
        text = str(val).replace("\r", " ").replace("\n", " ")
    return text if len(text) <= max_width else f"{text[:max_width - 1]}…"


def _column_widths(headers: Sequence[str], matrix: List[List[str]]) -> List[int]:
    widths = [len(h) for h in headers]
    for row in matrix:
        for i, cell in enumerate(row[: len(widths)]):
            widths[i] = max(widths[i], len(cell))
    return widths


def _format_row(row: Sequence[str], widths: Sequence[int]) -> str:
    cells = [(row[i] if i < len(row) else "").ljust(widths[i]) for i in range(len(widths))]
    return "  ".join(cells).rstrip()


def render_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Render a clean plain-text aligned table (no ANSI escape sequences)."""
    matrix: List[List[str]] = [[_format_cell(cell) for cell in row] for row in rows]
    widths = _column_widths(headers, matrix)
    header_line = _format_row(headers, widths)
    sep_line = "  ".join("-" * w for w in widths).rstrip()
    body = [_format_row(row, widths) for row in matrix]
    return "\n".join([header_line, sep_line, *body]) if body else f"{header_line}\n{sep_line}"


_QUIET_ID_KEYS = (
    "approval_id", "number", "id", "target_id", "run_id", "link_id", "release_id", "task_id", "public_id",
    "chat_id", "execution_id", "mission_id", "slug", "name",
)
_QUIET_NESTED_KEYS = ("approval", "task", "agent", "playbook", "mission", "document", "deliverable", "dashboard", "link", "app")
_QUIET_LIST_KEYS = (
    "items", "targets", "runs", "connections", "tasks", "agents", "matches", "playbooks",
    "missions", "approvals", "documents", "deliverables", "profiles", "memories", "results", "alerts", "dashboards",
)


def _extract_mapping_ids(data: Mapping[str, Any]) -> List[str]:
    for key in _QUIET_ID_KEYS:
        if data.get(key) is not None:
            return [str(data[key])]
    for nested_key in _QUIET_NESTED_KEYS:
        nested = data.get(nested_key)
        if isinstance(nested, Mapping):
            ids = _extract_quiet_ids(nested)
            if ids:
                return ids
    for list_key in _QUIET_LIST_KEYS:
        if isinstance(data.get(list_key), list):
            return _extract_quiet_ids(data[list_key])
    return []


def _extract_quiet_ids(data: Any) -> List[str]:
    if isinstance(data, Mapping):
        return _extract_mapping_ids(data)
    if isinstance(data, list):
        out: List[str] = []
        for item in data:
            out.extend(_extract_quiet_ids(item))
        return out
    return [str(data)] if data is not None else []


def emit_json(data: Any, *, stream: Optional[TextIO] = None) -> None:
    out = stream or sys.stdout
    out.write(json.dumps(data, indent=2, default=str, ensure_ascii=False) + "\n")


def _emit_table_or_text(
    data: Any,
    table_headers: Optional[Sequence[str]],
    table_rows: Optional[Iterable[Sequence[Any]]],
    out: TextIO,
) -> None:
    if table_headers is not None and table_rows is not None:
        out.write(render_table(table_headers, table_rows) + "\n")
        return
    if isinstance(data, str):
        out.write(data + ("\n" if not data.endswith("\n") else ""))
        return
    emit_json(data, stream=out)


def emit_data(
    data: Any,
    mode: OutputMode,
    *,
    raw_payload: Any = None,
    table_headers: Optional[Sequence[str]] = None,
    table_rows: Optional[Iterable[Sequence[Any]]] = None,
    stdout: Optional[TextIO] = None,
) -> None:
    """Write primary command output strictly to stdout."""
    out = stdout or sys.stdout
    if mode == OutputMode.RAW:
        payload = raw_payload if raw_payload is not None else data
        text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, default=str, ensure_ascii=False)
        out.write(text + "\n")
        return
    if mode == OutputMode.JSON:
        emit_json(data, stream=out)
        return
    if mode == OutputMode.QUIET:
        ids = _extract_quiet_ids(data)
        if ids:
            out.write("\n".join(ids) + "\n")
        return
    _emit_table_or_text(data, table_headers, table_rows, out)


def emit_tool_result(result: ToolResult, mode: OutputMode, *, stdout: Optional[TextIO] = None) -> None:
    """Emit a ``ToolResult`` according to the selected output mode."""
    raw_val = result.raw_rpc if mode == OutputMode.RAW else None
    emit_data(result.data, mode, raw_payload=raw_val, stdout=stdout)


def emit_waiting(
    waiting: WaitingApproval,
    mode: OutputMode,
    *,
    raw_rpc: Optional[Mapping[str, Any]] = None,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> None:
    """Emit a ``waiting_on_a_person`` payload to stdout and actionable guidance to stderr."""
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    if mode == OutputMode.QUIET:
        out.write(f"{waiting.approval_id}\n")
    else:
        emit_data(waiting.payload, mode, raw_payload=raw_rpc, stdout=out)
    err.write(
        f"Approval #{waiting.approval_id} ({waiting.action}) is waiting for a person in Studio. "
        f"Run 'automatos approvals wait {waiting.approval_id}' to wait for the decision.\n"
    )


def _redact_extra_value(val: Any, secret: Optional[str]) -> Any:
    """Recursively scrub secrets from any structured or non-primitive ``error.extra`` value."""
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return redact_secret(val, secret)
    if isinstance(val, Mapping):
        return {
            redact_secret(str(k), secret): _redact_extra_value(v, secret)
            for k, v in val.items()
        }
    if isinstance(val, (list, tuple)):
        return [_redact_extra_value(item, secret) for item in val]
    return redact_secret(str(val), secret)


def emit_error(
    error: CliError,
    mode: OutputMode,
    *,
    secret: Optional[str] = None,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> None:
    """Emit an error cleanly: JSON error envelope on stdout in --json mode, message on stderr."""
    msg = redact_secret(str(error), secret)
    err = stderr or sys.stderr
    if mode == OutputMode.JSON:
        safe_code = redact_secret(str(error.code), secret)
        envelope: Dict[str, Any] = {"error": msg, "code": safe_code, "exit_code": int(error.exit_code)}
        for key, val in (error.extra or {}).items():
            safe_key = redact_secret(str(key), secret)
            if safe_key in ("error", "code", "exit_code"):
                continue
            envelope[safe_key] = _redact_extra_value(val, secret)
        emit_json(envelope, stream=stdout or sys.stdout)
    err.write(f"Error: {msg}\n")


__all__ = [
    "OutputMode",
    "emit_data",
    "emit_error",
    "emit_json",
    "emit_tool_result",
    "emit_waiting",
    "render_table",
    "resolve_output_mode",
]
