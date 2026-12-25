"""An event the router fails on is kept, or refused with a 503; it is never answered as "no route".

The failure used to be answered 200 "No route found" and stored nowhere, so the event was
gone. Composio sends an event answered 503 again, and that delivery is worked like a first
one. Pure: a signed delivery into the route, the router and the session faked.
"""
from __future__ import annotations

import json
import time
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import OperationalError

from core.models.routing import ChannelSource, RequestEnvelope, UnroutedEvent
from tests.test_p2w2_webhook_dedup import (  # noqa: F401 — fake_redis is a fixture
    _COMPOSIO_SECRET_B64, _make_request, _run, _signed_v3, composio_api, fake_redis,
)

WORKSPACE = uuid4()
LOST = OperationalError("SELECT 1", {}, Exception("connection lost"))


@pytest.fixture
def deliver(monkeypatch, fake_redis):  # noqa: F811
    """Deliver one event with this session, to a router that fails."""
    monkeypatch.setattr(composio_api.config, "COMPOSIO_WEBHOOK_SECRET", _COMPOSIO_SECRET_B64)
    monkeypatch.setattr(composio_api, "request_for", lambda event, db: RequestEnvelope(
        source=ChannelSource.WEBHOOK, content="New mail", workspace_id=WORKSPACE))
    router = MagicMock(route=AsyncMock(side_effect=LOST))
    monkeypatch.setattr(composio_api, "UniversalRouter", lambda db, cache: router)
    monkeypatch.setattr(composio_api, "get_routing_cache", lambda: None)
    fake_redis.delete = lambda key: fake_redis.store.pop(key, None)

    def send(db, webhook_id=None):
        body = json.dumps({"trigger_name": "GMAIL_NEW_GMAIL_MESSAGE", "entity_id": "e-1", "event_data": {"n": 1}}).encode()
        headers = _signed_v3({"webhook-id": webhook_id or uuid4().hex, "webhook-timestamp": str(int(time.time()))}, body)
        return _run(composio_api.handle_webhook(request=_make_request(headers, body), x_composio_signature=None, db=db))

    return send


def test_the_event_is_kept_with_the_reason(deliver):
    db = MagicMock(name="db")

    answer = deliver(db)

    assert (answer["status"], answer["reason"]) == ("unrouted", composio_api.ROUTING_FAILED)
    (kept,) = db.add.call_args.args
    assert isinstance(kept, UnroutedEvent)
    assert (kept.workspace_id, kept.reason) == (WORKSPACE, composio_api.ROUTING_FAILED)
    assert [call[0] for call in db.method_calls] == ["rollback", "add", "commit"]


def test_an_event_that_cannot_be_kept_either_is_a_503(deliver):
    db = MagicMock(name="db")
    db.commit.side_effect = LOST

    with pytest.raises(HTTPException) as refused:
        deliver(db)
    assert refused.value.status_code == 503


def test_an_event_answered_503_is_worked_when_it_is_sent_again(deliver):
    lost = MagicMock(name="db")
    lost.commit.side_effect = LOST
    with pytest.raises(HTTPException):
        deliver(lost, webhook_id="wh-again")

    assert deliver(MagicMock(name="db"), webhook_id="wh-again")["status"] == "unrouted"
    assert deliver(MagicMock(name="db"), webhook_id="wh-again")["status"] == "duplicate"  # kept by then


def test_an_event_whose_connection_cannot_be_read_can_be_sent_again(deliver, monkeypatch):
    def unreadable(payload, db, event_id):
        raise LOST

    with monkeypatch.context() as broken:
        broken.setattr(composio_api, "read_trigger_event", unreadable)
        with pytest.raises(HTTPException) as refused:
            deliver(MagicMock(name="db"), webhook_id="wh-unread")
    assert refused.value.status_code == 503

    assert deliver(MagicMock(name="db"), webhook_id="wh-unread")["status"] == "unrouted"
