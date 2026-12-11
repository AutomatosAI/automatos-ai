"""The workspace's channel message counts (``GET /api/channels/analytics``, ``platform_list_channels``).

* ``messages_today_by_source``: the workspace's routing decisions since midnight UTC, counted by their source
  (lower-cased): a messaging channel's (``slack``, ``telegram``...), the chat's (``chatbot``), ``api``,
  ``workflow`` and the rest of ``core.models.routing.ChannelSource``.
* ``messages_by_platform``: each platform's channel connections, their messages summed and their last
  activity.

Both are read-only and scoped to the workspace by a bound parameter. Errors are the caller's to handle.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from sqlalchemy import text
from sqlalchemy.orm import Session

_TODAY_BY_SOURCE = text("""
    SELECT LOWER(source) AS source, COUNT(*) AS count
    FROM routing_decisions
    WHERE workspace_id = :ws_id AND created_at >= :start
    GROUP BY LOWER(source)
""")
_BY_PLATFORM = text("""
    SELECT LOWER(platform) AS platform, SUM(message_count) AS total, MAX(last_activity_at) AS last_activity
    FROM channel_connections
    WHERE workspace_id = :ws_id
    GROUP BY LOWER(platform)
""")


def today_started() -> datetime:
    """Midnight UTC today, as the routing decisions' naive UTC times are stored."""
    return datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)


def messages_today_by_source(db: Session, workspace_id: Any) -> Dict[str, int]:
    """The workspace's routing decisions since midnight UTC, counted by their lower-cased source."""
    rows = db.execute(_TODAY_BY_SOURCE, {"ws_id": str(workspace_id), "start": today_started()}).fetchall()
    return {row.source: int(row.count) for row in rows}


def messages_by_platform(db: Session, workspace_id: Any) -> List[Dict[str, Any]]:
    """Each platform's channel connections: the messages they hold and their last activity."""
    rows = db.execute(_BY_PLATFORM, {"ws_id": str(workspace_id)}).fetchall()
    return [
        {
            "platform": row.platform,
            "total_messages": row.total or 0,
            "last_activity": row.last_activity.isoformat() if row.last_activity else None,
        }
        for row in rows
    ]


__all__ = ["messages_by_platform", "messages_today_by_source", "today_started"]
