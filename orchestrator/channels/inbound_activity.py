"""A message that arrives at the workspace webhook counts on its channel (PRD-293 US-209).

``POST /api/webhooks/ws/{key}`` (``api.webhooks.general_workspace_webhook``) counts a message once it has
accepted it, as a polled message is counted (``channels.base.record_channel_activity``, the one write of
``message_count`` and ``last_activity_at``). Only a message with text a person wrote counts, not a status or
delivery callback. It counts on the workspace's oldest channel of the platform, the row the sender sends
through and the channel list names first (``channels.sender._load_connection``); a platform with no channel
row (the older integration settings) has nothing to count on.

The handler is ``async``: the count runs in a worker thread, on its own short-lived session, never the
request's. A count that fails is logged and rolled back on that session alone, and never stops the message.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from channels.base import record_channel_activity
from core.routing.ingestors.webhook import extract_inbound_text

logger = logging.getLogger(__name__)

_OLDEST_CHANNEL = text(
    "SELECT id FROM channel_connections WHERE workspace_id = :ws AND platform = :platform "
    "ORDER BY created_at ASC LIMIT 1"
)


def _open_session() -> Session:
    from core.database.database import SessionLocal

    return SessionLocal()


def oldest_channel_id(db: Session, workspace_id: Any, platform: str) -> Optional[str]:
    """The id of the workspace's oldest channel of ``platform``; None when it has none."""
    row = db.execute(_OLDEST_CHANNEL, {"ws": str(workspace_id), "platform": platform}).fetchone()
    return str(row.id) if row is not None else None


def count_inbound(workspace_id: Any, platform: str, channel_id: Optional[str] = None) -> None:
    """Count one message on ``channel_id``, or the workspace's oldest channel for ``platform``, on a session of its own, closed after.
    Best effort: a failure is logged and never raised."""
    db: Optional[Session] = None
    try:
        db = _open_session()
        channel_id = channel_id or oldest_channel_id(db, workspace_id, platform)
        if channel_id is not None:
            record_channel_activity(db, channel_id)
    except Exception:  # noqa: BLE001 — the count is best effort; the message goes on
        logger.exception("[webhook/ws] counting an inbound %s message failed for ws=%s", platform, workspace_id)
    finally:
        if db is not None:
            db.close()


async def record_inbound_activity(workspace_id: Any, platform: Optional[str], body: Any,
                                  channel_id: Optional[str] = None) -> None:
    """Count an accepted inbound message with text on its channel, off the event loop: ``channel_id`` when the
    message names its connection (PRD-314's shared Slack app), else the platform's oldest."""
    if not platform or not isinstance(body, dict) or not extract_inbound_text(body).strip():
        return
    named = (channel_id,) if channel_id else ()
    await asyncio.to_thread(count_inbound, workspace_id, platform, *named)


__all__ = ["count_inbound", "oldest_channel_id", "record_inbound_activity"]
