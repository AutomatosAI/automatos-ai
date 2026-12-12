"""Canonical exit codes for the Automatos CLI (PRD-302 §5.5, D11)."""
from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    """Deterministic exit codes for shell scripts and CI pipelines."""

    OK = 0
    ACTION_ERROR = 1
    AUTH_OR_USAGE = 2
    WAITING_APPROVAL = 3
    APPROVAL_DENIED = 4
    APPROVAL_EXPIRED = 5
    TIMEOUT = 6
    TRANSIENT_ERROR = 7
    TRUNCATED_RESPONSE = 8
    INTERRUPTED = 130


__all__ = ["ExitCode"]
