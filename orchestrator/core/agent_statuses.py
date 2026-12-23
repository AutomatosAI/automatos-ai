"""The agent statuses that mean "not in use": the agent factory refuses to run work for an agent
in one of them, and a workspace's app lists (``core/composio/workspace_apps.py``) leave such an
agent out, so an app only it needs is not shown as needing a connection (PRD-286 §4.2).
"""
from __future__ import annotations

# PRD-290 D4: the status a module sets on its agents while it is off (one of the statuses above).
MODULE_PAUSED_STATUS = "paused"
INACTIVE_AGENT_STATUSES = frozenset({"inactive", "disabled", MODULE_PAUSED_STATUS, "archived", "suspended"})

__all__ = ["INACTIVE_AGENT_STATUSES", "MODULE_PAUSED_STATUS"]
