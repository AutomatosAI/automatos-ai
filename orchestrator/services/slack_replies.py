"""Sending a reply of the shared Slack app, and sending it again when that fails (PRD-314 §4.3).

``send_reply`` sends now. A reply that fails in a way worth trying again (``SendResult.retryable``: a
timeout, a network error, Slack being unable to take it just then) is saved as a durable job (PRD-276) that only sends:
the agent that wrote the reply is never run again, because it may already have acted. The attempts are
bounded, and the reply's words, with the message they answer, are removed from the job's row when it ends,
sent or not. A reply Slack will not take at all (the bot is not in the channel, the token is no good, the row
is another team's) is logged and dropped.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from channels import replies
from channels.drivers import SendResult
from channels.slack_app.connections import working_connection
from core.jobs.queue import Job, enqueue_now
from core.jobs.registry import job_handler
from core.models.workspaces import Workspace

logger = logging.getLogger(__name__)

SLACK_REPLY_JOB = "slack.reply"
#: The wait before the first of the job's attempts; the later waits are the job's ``backoff``.
FIRST_RETRY_SECONDS = 30


class SlackReplyNotSent(RuntimeError):
    """Slack did not take the reply, this time. It carries no words of it: a job's error is kept."""


async def _send(said: str, reply_ctx: Dict[str, Any], workspace_id: Any) -> SendResult:
    try:
        return await replies.send_platform_reply(said, reply_ctx, workspace_id=workspace_id)
    except Exception as exc:  # noqa: BLE001 — logged; the reply counts as not sent and is sent again
        # The type alone: an error's message and traceback can carry the reply's words.
        logger.error("[slack-app] a reply could not be sent for ws=%s (%s)", workspace_id, type(exc).__name__)
        return SendResult(ok=False, latency_ms=0, error=type(exc).__name__, retryable=True)


async def _send_later(said: str, reply_ctx: Dict[str, Any], workspace_id: Any) -> None:
    payload = {"channel_id": reply_ctx.get("connection_id"), "team_id": reply_ctx.get("team_id"),
               "reply": {"text": said, "context": dict(reply_ctx)}}
    run_at = datetime.now(timezone.utc) + timedelta(seconds=FIRST_RETRY_SECONDS)
    try:
        await asyncio.to_thread(enqueue_now, SLACK_REPLY_JOB, payload, workspace_id=workspace_id, run_at=run_at)
    except Exception as exc:  # noqa: BLE001 — logged; raising here would run the agent again
        # The type alone: a database error's message holds its parameters, the reply's words among them.
        logger.error("[slack-app] a reply that failed could not be saved to be sent again, ws=%s (%s)",
                     workspace_id, type(exc).__name__)


async def send_reply(said: str, reply_ctx: Dict[str, Any], *, workspace_id: Any) -> bool:
    """Sends ``said`` through the connection and thread ``reply_ctx`` names. True when Slack took it; False
    when it did not: then it was saved to be sent again, or dropped when trying again cannot help. Never
    raises for a failed send."""
    result = await _send(said, reply_ctx, workspace_id)
    if result.ok:
        return True
    if result.retryable:
        await _send_later(said, reply_ctx, workspace_id)
    else:
        logger.warning("[slack-app] a reply Slack will not take was dropped, ws=%s", workspace_id)
    return False


def _still_connected(job: Job) -> bool:
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        row = working_connection(db, job.workspace_id, job.payload.get("channel_id"),
                                 str(job.payload.get("team_id") or ""))
        workspace = db.query(Workspace.id).filter(
            Workspace.id == job.workspace_id, Workspace.is_active.is_(True)).first()
        return row is not None and workspace is not None
    finally:
        db.close()


@job_handler(SLACK_REPLY_JOB, max_attempts=4, backoff=(120, 600, 1800), scrub=("reply",))
async def run_slack_reply(job: Job) -> None:
    """Sends one saved reply; raises while it is worth trying again, so the queue retries or gives up."""
    reply = job.payload.get("reply") or {}
    if not reply or not _still_connected(job):
        logger.info("[slack-app] job %s has no live connection to send through; the reply was dropped", job.id)
        return
    result = await _send(reply["text"], dict(reply["context"]), job.workspace_id)
    if result.ok:
        return
    if result.retryable:
        raise SlackReplyNotSent("Slack did not take the reply")
    logger.warning("[slack-app] job %s: Slack will not take the reply; it was dropped", job.id)


__all__ = ["FIRST_RETRY_SECONDS", "SLACK_REPLY_JOB", "SlackReplyNotSent", "run_slack_reply", "send_reply"]
