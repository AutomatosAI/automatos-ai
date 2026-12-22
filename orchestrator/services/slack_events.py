"""What happens to a signed event of the shared Slack app (PRD-314 §4.3, §4.5).

``accept_event`` runs before Slack is answered and does only short database work: it finds the connection by
Slack team, then either marks it disconnected (the app was removed in Slack) or queues the message as a
durable job (PRD-276), keyed by Slack's ``event_id`` so a retry queues nothing.

``run_slack_event`` is that job, on a session of its own. It takes the path every inbound message takes
(``api.webhooks.process_inbound_message``): trust gate, routing, the reply in the thread.

**When the process restarts.** A message still queued is run by the next worker. One being worked on is not
run a second time, because its agent may already have acted: the job's second attempt only asks the person,
in the thread, to send it again. The message's text is removed from the job's row when the job ends. A reply
Slack does not take, this one included, is sent again by ``services.slack_replies``, which runs no agent.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping

from sqlalchemy.orm import Session

from channels.slack_app.audit import record_removed_in_slack
from channels.slack_app.connections import (
    INACTIVE,
    INSTALLED_AT_KEY,
    SLACK,
    connection_for_team,
    lock_for_removal,
    release,
    working_connection,
)
from channels.slack_app.events import SlackEvent, is_from_a_person, job_body, read_event, removes_the_app
from core.jobs.queue import Job, enqueue
from core.jobs.registry import job_handler
from core.models.channels import ChannelConnection
from core.models.workspaces import Workspace
from services.slack_replies import send_reply

logger = logging.getLogger(__name__)

SLACK_EVENT_JOB = "slack.event"
QUEUED = "queued"
DUPLICATE = "duplicate"
IGNORED = "ignored"
DISCONNECTED = "disconnected"
INTERRUPTED_REPLY = "I was interrupted while working on this and did not finish. Please send it again."


def _metadata(row: ChannelConnection) -> Mapping[str, Any]:
    return row.metadata_ if isinstance(row.metadata_, dict) else {}


def accept_event(db: Session, body: Mapping[str, Any]) -> str:
    """Decides what a signed event does and saves it; answers the decision, for the log and the tests."""
    event = read_event(body)
    row = connection_for_team(db, event.team_id) if event is not None else None
    if event is None or row is None or _metadata(row).get("app_id") != event.app_id:
        logger.info("[slack-app] an event was ignored: no connection for it")
        return IGNORED
    if removes_the_app(event):
        return _disconnect(db, row, event)
    bot_user_id = _metadata(row).get("user_id")
    if row.status == INACTIVE or not is_from_a_person(event.event, bot_user_id):
        return IGNORED
    message = job_body(event, bot_user_id)
    if message is None:
        logger.info("[slack-app] an event was ignored: it has no words and no file")
        return IGNORED
    queued = enqueue(db, SLACK_EVENT_JOB, {"channel_id": str(row.id), "team_id": event.team_id, "body": message},
                     workspace_id=row.workspace_id, key=event.event_id)
    db.commit()
    return QUEUED if queued is not None else DUPLICATE


def _is_older_than_the_connection(row: ChannelConnection, event: SlackEvent) -> bool:
    """Slack does not order its events: one from before this install is about a token replaced since then. A row
    with no install time (connected before it was kept) takes the removal: reconnecting mends a wrong one,
    nothing mends a missed one."""
    installed_at = _metadata(row).get(INSTALLED_AT_KEY)
    return installed_at is not None and 0 < event.event_time < installed_at


def _disconnect(db: Session, row: ChannelConnection, event: SlackEvent) -> str:
    held = lock_for_removal(db, row, event.team_id)
    if held is None or _is_older_than_the_connection(held, event):
        db.rollback()  # lets the row go
        return IGNORED
    channel_id, workspace_id = held.id, held.workspace_id
    release(held)
    record_removed_in_slack(db, workspace_id, channel_id, team_id=event.team_id, event=event.kind)
    db.commit()
    logger.info("[slack-app] channel %s was disconnected in Slack (%s)", channel_id, event.kind)
    return DISCONNECTED


@job_handler(SLACK_EVENT_JOB, max_attempts=2, backoff=(1,), lease_seconds=120, concurrency=8,
             workspace_concurrency=4, scrub=("body",))
async def run_slack_event(job: Job) -> None:
    """Works on one message; on a second attempt only says it was interrupted."""
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        await _work_on(db, job)
    finally:
        db.close()


def _team_of_job(job: Job) -> str:
    """The Slack team the message was queued for. A job queued before the team was kept with it has only the
    body's ``team_id``: in a channel shared between companies that can be the other company's, and then the
    job is discarded rather than answered through a team it may not be for."""
    body = job.payload.get("body") or {}
    return str(job.payload.get("team_id") or body.get("team_id") or "")


async def _work_on(db: Session, job: Job) -> None:
    # Imported here: api.webhooks loads the whole routing chain, which the worker's start must not wait for.
    from api import webhooks

    body: Dict[str, Any] = job.payload.get("body") or {}
    team_id = _team_of_job(job)
    row = working_connection(db, job.workspace_id, job.payload.get("channel_id"), team_id)
    workspace = db.query(Workspace).filter(
        Workspace.id == job.workspace_id, Workspace.is_active.is_(True)).first()
    if row is None or workspace is None or not body:
        logger.info("[slack-app] job %s has no live connection to answer through; nothing was run", job.id)
        return
    reply_ctx = {**webhooks._extract_reply_context(body, SLACK), "connection_id": str(row.id), "team_id": team_id}
    integrations = (workspace.settings or {}).get("integrations", {})
    if job.attempts > 1:
        await send_reply(INTERRUPTED_REPLY, reply_ctx, integrations, workspace_id=workspace.id)
        return
    answer = await webhooks.process_inbound_message(db, workspace, body, SLACK, reply_ctx, integrations)
    logger.info("[slack-app] job %s ended: status=%s", job.id, answer.get("status"))


__all__ = ["INTERRUPTED_REPLY", "SLACK_EVENT_JOB", "accept_event", "run_slack_event"]
