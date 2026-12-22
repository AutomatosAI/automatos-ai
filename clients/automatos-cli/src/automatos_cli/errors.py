"""Typed exceptions and waiting-approval result for the Automatos CLI (PRD-302 §5.1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from automatos_cli.exit_codes import ExitCode


class CliError(Exception):
    """Base error carrying a deterministic exit code and machine-readable code."""

    exit_code: ExitCode = ExitCode.ACTION_ERROR
    code: str = "cli_error"

    def __init__(
        self,
        message: str,
        *,
        exit_code: Optional[ExitCode] = None,
        code: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code
        if code is not None:
            self.code = code
        self.extra: Dict[str, Any] = dict(extra or {})


class ConfigError(CliError):
    exit_code = ExitCode.AUTH_OR_USAGE
    code = "config_error"


class AuthError(CliError):
    exit_code = ExitCode.AUTH_OR_USAGE
    code = "auth_error"


class PermissionDeniedError(CliError):
    exit_code = ExitCode.AUTH_OR_USAGE
    code = "permission_denied"


class RouteUnavailableError(CliError):
    exit_code = ExitCode.AUTH_OR_USAGE
    code = "route_unavailable"


class ActionError(CliError):
    exit_code = ExitCode.ACTION_ERROR
    code = "action_error"


class PayloadTooLargeError(CliError):
    exit_code = ExitCode.ACTION_ERROR
    code = "payload_too_large"


class TransientError(CliError):
    exit_code = ExitCode.TRANSIENT_ERROR
    code = "transient_error"


class TruncatedResponseError(CliError):
    exit_code = ExitCode.TRUNCATED_RESPONSE
    code = "truncated_response"


class WaitTimeoutError(CliError):
    exit_code = ExitCode.TIMEOUT
    code = "timeout"


@dataclass(frozen=True)
class WaitingApproval:
    """Typed representation of a server-key call paused for human approval in Studio."""

    approval_id: int
    status: str
    action: str
    message: str
    payload: Dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """Parsed MCP tools/call result."""

    data: Any
    raw_text: str
    raw_rpc: Dict[str, Any]
    waiting: Optional[WaitingApproval] = None


__all__ = [
    "ActionError",
    "AuthError",
    "CliError",
    "ConfigError",
    "PayloadTooLargeError",
    "PermissionDeniedError",
    "RouteUnavailableError",
    "ToolResult",
    "TransientError",
    "TruncatedResponseError",
    "WaitTimeoutError",
    "WaitingApproval",
]
