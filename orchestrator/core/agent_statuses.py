"""The agent statuses that mean "not in use": the agent factory refuses to run work for an agent
in one of them, and a workspace's app lists (``core/composio/workspace_apps.py``) leave such an
agent out, so an app only it needs is not shown as needing a connection (PRD-286 §4.2).
"""
from __future__ import annotations

INACTIVE_AGENT_STATUSES = frozenset({"inactive", "disabled", "paused", "archived", "suspended"})

__all__ = ["INACTIVE_AGENT_STATUSES"]
