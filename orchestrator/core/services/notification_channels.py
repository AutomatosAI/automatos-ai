"""PRD-293 US-113: which outside destinations can deliver in a workspace.

A platform can deliver when the channel sender finds a route for it (``channels.sender.route_for``): a channel
connection of that platform in the workspace or, for Telegram and Slack, the workspace's older integration
settings. It is the rule the send itself follows, so Settings → Notifications never calls a destination
connected when a send to it would find nowhere to go.
"""

from __future__ import annotations

from typing import Any, Iterable


def connected_platforms(db: Any, workspace_id: str, platforms: Iterable[str]) -> frozenset[str]:
    """The ``platforms`` the workspace's notices can be sent to; reads only, never sends."""
    from channels.sender import route_for

    return frozenset(
        platform for platform in platforms
        if route_for(db, workspace_id, platform, None) is not None
    )


__all__ = ["connected_platforms"]
