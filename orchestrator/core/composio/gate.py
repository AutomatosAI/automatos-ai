"""PRD-295 S0.1 (D1): single-source-of-truth gate for Composio calls.

Enforces ``editions.current().calls_composio`` (off by default in ``enterprise``,
opt-in via ``ENTERPRISE_CALLS_COMPOSIO=true``).

Checked at BOTH routes (``api/composio.py``, ``api/composio_agent_features.py``)
AND the single availability/client seam (``core/composio/client.py``:
``composio_available()`` and ``get_composio_client()``), as well as execution /
background entry points (``ComposioToolExecutor``, ``exec_composio``,
``ComposioToolRouter``, ``ComposioSyncScheduler``).
"""
from __future__ import annotations

from typing import Optional

from fastapi import HTTPException

from core import editions

COMPOSIO_DISABLED_MESSAGE = (
    "Composio is disabled on this install (calls_composio is off). "
    "Use in-boundary connectors or enable ENTERPRISE_CALLS_COMPOSIO=true."
)


def composio_allowed() -> bool:
    """Whether Composio routes, tool calls, and sync jobs may run."""
    return bool(editions.current().calls_composio)


def composio_disabled_reason() -> Optional[str]:
    """Plain refusal reason when Composio is disabled, else None."""
    if not editions.current().calls_composio:
        return COMPOSIO_DISABLED_MESSAGE
    return None


def require_composio_allowed() -> None:
    """Raise HTTP 403 when Composio is disabled for this edition."""
    reason = composio_disabled_reason()
    if reason is not None:
        raise HTTPException(status_code=403, detail=reason)


__all__ = [
    "COMPOSIO_DISABLED_MESSAGE",
    "composio_allowed",
    "composio_disabled_reason",
    "require_composio_allowed",
]
