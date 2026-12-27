"""PRD-322 Wave 1 (US-103) — Unified read-only workspace connections projection."""
from core.connections.registry import (
    ConnectionRecord,
    ConnectionSuggestion,
    ConnectionsListResponse,
    list_workspace_connections,
)

__all__ = [
    "ConnectionRecord",
    "ConnectionSuggestion",
    "ConnectionsListResponse",
    "list_workspace_connections",
]
