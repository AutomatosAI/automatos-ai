"""The shared Slack app's one address for events (PRD-314 §4.3).

``POST /api/webhooks/slack/events``: Slack's signature is checked with ``SLACK_SIGNING_SECRET`` over the raw
body before the body is parsed, Slack's address check included. With no signing secret set, everything is
refused. A signed event is then handed to ``services.slack_events.accept_event``, which finds the connection
by Slack team and queues the work, and Slack is answered at once. An event that could not be queued is a
500, so Slack sends it again.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from api.webhook_signatures import _verify_slack_signature
from channels.slack_app.events import ADDRESS_CHECK
from config import config
from core.database.database import get_db
from services.slack_events import accept_event

logger = logging.getLogger(__name__)

SLACK_EVENTS_ROUTE = "/api/webhooks/slack/events"
NOT_SAVED = "The event could not be saved"

router = APIRouter(tags=["webhooks"])


def _parsed(raw: bytes) -> Dict[str, Any]:
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The body must be a JSON object")
    return body


@router.post(SLACK_EVENTS_ROUTE)
async def receive_slack_event(request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Checks the signature, then acknowledges; the work runs in a job."""
    if not config.SLACK_SIGNING_SECRET:
        logger.warning("[slack-app] an event was refused: SLACK_SIGNING_SECRET is not set")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid webhook signature")
    await _verify_slack_signature(request, config.SLACK_SIGNING_SECRET)
    body = _parsed(await request.body())
    if body.get("type") == ADDRESS_CHECK:
        return {"challenge": str(body.get("challenge") or "")}
    try:
        await asyncio.to_thread(accept_event, db, body)
    except SQLAlchemyError as exc:
        # The type alone: the error's own text holds its parameters, the message's words among them.
        logger.error("[slack-app] an event could not be saved (%s); Slack sends it again", type(exc).__name__)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=NOT_SAVED) from None
    return {"ok": True}
