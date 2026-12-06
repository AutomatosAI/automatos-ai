"""PRD-295 S0.1 (D1): single-source-of-truth gate for Composio calls.

Enforces ``editions.current().calls_composio`` (off by default in ``enterprise``,
opt-in via ``ENTERPRISE_CALLS_COMPOSIO=true``) plus an optional per-workspace
``settings["composio_enabled"]`` toggle where the edition permits Composio.

Checked at BOTH routes (``api/composio.py``, ``api/tools.py``) AND execution /
background entry points (``ComposioToolExecutor``, ``exec_composio``,
``ComposioToolRouter``, ``ComposioSyncScheduler``, ``recipe_executor``).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from fastapi import HTTPException

from core import editions

COMPOSIO_DISABLED_MESSAGE = (
    "Composio is disabled on this install (calls_composio is off). "
    "Use in-boundary connectors or enable ENTERPRISE_CALLS_COMPOSIO=true."
)
WORKSPACE_COMPOSIO_DISABLED_MESSAGE = (
    "Composio is disabled for this workspace in Settings. "
    "Enable Composio in workspace settings or use in-boundary connectors."
)


def _workspace_composio_enabled(workspace: Any) -> bool:
    """True unless ``workspace.settings`` explicitly sets ``composio_enabled`` to False."""
    if workspace is None:
        return True
    settings = getattr(workspace, "settings", None)
    if not isinstance(settings, Mapping):
        return True
    val = settings.get("composio_enabled")
    return val is not False


def composio_allowed(workspace: Any = None) -> bool:
    """Whether Composio routes, tool calls, and sync jobs may run."""
    if not editions.current().calls_composio:
        return False
    return _workspace_composio_enabled(workspace)


def composio_disabled_reason(workspace: Any = None) -> Optional[str]:
    """Plain refusal reason when Composio is disabled, else None."""
    if not editions.current().calls_composio:
        return COMPOSIO_DISABLED_MESSAGE
    if not _workspace_composio_enabled(workspace):
        return WORKSPACE_COMPOSIO_DISABLED_MESSAGE
    return None


def require_composio_allowed(workspace: Any = None) -> None:
    """Raise HTTP 403 when Composio is disabled for this edition or workspace."""
    reason = composio_disabled_reason(workspace)
    if reason is not None:
        raise HTTPException(status_code=403, detail=reason)


__all__ = [
    "COMPOSIO_DISABLED_MESSAGE",
    "WORKSPACE_COMPOSIO_DISABLED_MESSAGE",
    "composio_allowed",
    "composio_disabled_reason",
    "require_composio_allowed",
]
