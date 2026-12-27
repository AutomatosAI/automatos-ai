"""PRD-286 Wave 5 (US-501): Composio's ``composio.connected_account.expired`` event.

``POST /api/composio/webhook`` (``api/composio.py``) hands each event that has passed its signature
and replay checks to ``account_event_answer`` before it routes triggers. This module answers only
the expiry event; any other body is the route's, as before (None).

Composio's body: top level ``id`` (the event id, also the ``webhook-id`` header), ``timestamp``,
``type``, ``metadata.project_id``, and ``data`` with ``id`` (the connected account, ``ca_...``),
``toolkit.slug``, ``auth_config.id``, ``status`` and ``status_reason``. ``data.user_id`` is
deprecated and not read. The row is found by its account id (``connection_id == data.id``) in any
workspace, on purpose: the account id is the key, and Composio names no workspace. The row then goes
through the one function (``core.composio.expired_connections.mark_expired``), which asks Composio
first, so an event for an app that still has a live account changes nothing.

Every answer is a 2xx acknowledgement, in the route's shape (``status`` and why): an unknown account,
a malformed body or a failure here changes nothing and is logged, never a 500. The work is
synchronous (the database and the Composio SDK), so it runs in the threadpool, off the event loop.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

EXPIRED_EVENT = "composio.connected_account.expired"
ACCOUNT_ID_MAX_CHARS = 200

# The answer's ``status``; ``reason`` says why nothing changed.
MARKED = "expired"
UNCHANGED = "unchanged"
IGNORED = "ignored"
FAILED = "failed"
MALFORMED = "The event's body is not Composio's expiry event shape."
UNKNOWN_ACCOUNT = "No connection holds this account."
STILL_CONNECTED = "The app still has a live account, or its connection was not active."
NOT_HANDLED = "The event could not be handled; nothing changed."


class _Named(BaseModel):
    model_config = ConfigDict(extra="ignore")

    slug: Optional[str] = None


class _Account(BaseModel):
    """``data``: the connected account whose sign-in ended."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=ACCOUNT_ID_MAX_CHARS)
    toolkit: Optional[_Named] = None
    status: Optional[str] = None
    status_reason: Optional[str] = None


class ExpiredEvent(BaseModel):
    """Composio's ``composio.connected_account.expired`` body (only what is read)."""

    model_config = ConfigDict(extra="ignore")

    id: Optional[str] = None
    timestamp: Optional[Any] = None
    type: str
    data: _Account


def _answer(status: str, **said: Any) -> Dict[str, Any]:
    return {"status": status, "event_type": EXPIRED_EVENT, **said}


def _row_by_account(db: Session, account_id: str) -> Optional[tuple]:
    """(the row, its workspace's entity) holding the account, in any workspace; None when none does."""
    from core.models.composio import ComposioConnection, ComposioEntity

    return (
        db.query(ComposioConnection, ComposioEntity)
        .join(ComposioEntity, ComposioConnection.entity_id == ComposioEntity.id)
        .filter(ComposioConnection.connection_id == account_id)
        .order_by(ComposioConnection.id)
        .first()
    )


def _client() -> Any:
    from core.composio.client import composio_available, get_composio_client

    return get_composio_client() if composio_available() else None


def _mark(db: Session, event: ExpiredEvent) -> Dict[str, Any]:
    """Find the account's row and mark it through the one function."""
    from core.composio.expired_connections import mark_expired

    found = _row_by_account(db, event.data.id)
    if found is None:
        logger.info("[EXPIRED] Expiry event %s names an account no connection holds", event.id)
        return _answer(IGNORED, reason=UNKNOWN_ACCOUNT)
    row, entity = found
    app = (row.app_name or "").upper()
    owner = {"id": entity.id, "composio_entity_id": entity.composio_entity_id, "workspace_id": entity.workspace_id}
    row_alias = getattr(row, "alias", None) or "default"
    row_cid = getattr(row, "connection_id", None)
    try:
        expired = mark_expired(db, _client(), owner, app, alias=row_alias, connection_id=row_cid)
    except TypeError:
        expired = mark_expired(db, _client(), owner, app)
    if expired:
        return _answer(MARKED, app_name=app)
    return _answer(UNCHANGED, app_name=app, reason=STILL_CONNECTED)


def _handle(db: Session, payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        event = ExpiredEvent.model_validate(payload)
    except ValidationError:
        logger.warning("[EXPIRED] A malformed expiry event was acknowledged and ignored (id %r)",
                       str(payload.get("id"))[:ACCOUNT_ID_MAX_CHARS])
        return _answer(IGNORED, reason=MALFORMED)
    try:
        return _mark(db, event)
    except Exception:
        logger.exception("[EXPIRED] Expiry event %s could not be handled", event.id)
        db.rollback()
        return _answer(FAILED, reason=NOT_HANDLED)


async def account_event_answer(db: Session, payload: Any) -> Optional[Dict[str, Any]]:
    """The webhook's answer to Composio's expiry event, worked in the threadpool; None for any other
    body (the route handles it as before)."""
    if not isinstance(payload, dict) or payload.get("type") != EXPIRED_EVENT:
        return None
    return await run_in_threadpool(_handle, db, payload)


__all__ = ["EXPIRED_EVENT", "ExpiredEvent", "account_event_answer"]
