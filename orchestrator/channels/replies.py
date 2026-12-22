"""Sending a reply back to the chat its message came from, through the unified sender (``channels.sender``).

``send_platform_reply`` answers the sender's whole result, so a caller can tell a failure worth trying again
from one that is not (``SendResult.retryable``).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional

from channels.drivers import SendResult

logger = logging.getLogger(__name__)


def _not_sent(error: str) -> SendResult:
    return SendResult(ok=False, latency_ms=0, error=error, retryable=False)


def _reply_route(platform: str, reply_ctx: Mapping[str, Any]) -> Dict[str, Any]:
    """The sender's ``via`` for a Slack reply (PRD-314): a message of the shared app goes back through its own
    connection, for its own team, in its thread; one that came to the workspace address never goes out with
    the shared app's token."""
    if platform != "slack":
        return {}
    from channels.sender import ReplyVia

    connection_id = reply_ctx.get("connection_id")
    if not connection_id:
        return {"via": ReplyVia(own_app_only=True)}
    return {"via": ReplyVia(connection_id=connection_id, team_id=reply_ctx.get("team_id"),
                            thread_ts=reply_ctx.get("thread_ts"))}


async def send_platform_reply(
    reply_text: str, reply_ctx: Mapping[str, Any], *, workspace_id: Optional[Any],
) -> SendResult:
    """Sends ``reply_text`` to where ``reply_ctx`` says, on a database session of its own, so it is safe to
    call after the request's session is closed."""
    platform = reply_ctx.get("platform")
    if not platform:
        logger.debug("[reply] No platform in reply_ctx")
        return _not_sent("no platform to reply on")
    if workspace_id is None:
        logger.warning("[reply] a reply needs a workspace_id")
        return _not_sent("no workspace to reply for")

    target = reply_ctx.get("chat_id") or reply_ctx.get("channel") or reply_ctx.get("from_phone")

    from channels.sender import send_to_channel
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        result = await send_to_channel(
            db=db, workspace_id=workspace_id, platform=platform, text=reply_text,
            target=None if target is None else str(target), in_reply_to=reply_ctx.get("inbound_text"),
            **_reply_route(platform, reply_ctx),
        )
    finally:
        db.close()

    if not result.ok:
        logger.warning("[reply] platform=%s send failed: %s", platform, result.error)
    return result


__all__ = ["send_platform_reply"]
