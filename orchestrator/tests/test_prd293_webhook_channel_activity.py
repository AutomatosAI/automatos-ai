"""PRD-293 US-209: a message that arrives by webhook counts on its channel, as a polled one does.

* ``channels.base.record_channel_activity`` is the one write of ``message_count`` and ``last_activity_at``:
  the polling adapter and the workspace webhook both write through it, and it writes one row only.
* A webhook message with text counts on the workspace's oldest channel for its platform; a status callback
  with no text, or a platform with no channel row, counts nothing.
* The count runs in a worker thread on a session of its own, closed after; a failure there is logged and
  never stops the message, and the request's session is never handed to it.
* The handler counts a message only once it accepts it: a platform's retry (the duplicate check) and a
  message the ingress trust gate holds count nothing.
* A failed write is rolled back and never stops the message.

Fake sessions: no database, no Redis, no platform.
"""
from __future__ import annotations

import asyncio
import inspect
import os
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import tests.conftest as _conftest  # noqa: E402

_conftest._restore_real_app_modules()

from starlette.requests import Request  # noqa: E402

from api import webhooks as webhooks_api  # noqa: E402
from channels import base as channels_base  # noqa: E402
from channels import inbound_activity  # noqa: E402
from services import webhook_dedup  # noqa: E402

CHANNEL_ID = uuid4()
WS = uuid4()
MESSAGE = {"update_id": 11, "message": {"chat": {"id": 7}, "text": "hello"}}
STATUS_ONLY = {"update_id": 12}


class _DB:
    """Records each statement; ``fail`` makes every execute raise; ``channel`` is the row a SELECT finds."""

    def __init__(self, fail: bool = False, channel=None):
        self.fail, self.channel = fail, channel
        self.calls: list = []
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def execute(self, clause, params=None):
        if self.fail:
            raise RuntimeError("database unavailable")
        sql = " ".join(str(clause).split())
        self.calls.append((sql, dict(params or {})))
        return SimpleNamespace(fetchone=lambda: self.channel)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True

    def updates(self):
        return [(sql, params) for sql, params in self.calls if sql.startswith("UPDATE")]


def _sessions(monkeypatch, db):
    """Every session the count opens is ``db``; each thread that opened one is recorded."""
    opened = []

    def open_session():
        opened.append(threading.get_ident())
        return db

    monkeypatch.setattr(inbound_activity, "_open_session", open_session)
    return opened


# --------------------------------------------------------------------------- the one write


def test_the_one_write_counts_a_message_on_one_row():
    db = _DB()

    channels_base.record_channel_activity(db, CHANNEL_ID)

    ((sql, params),) = db.calls
    assert "message_count = COALESCE(message_count, 0) + 1" in sql
    assert "last_activity_at = :now" in sql and "WHERE id = :conn_id" in sql
    assert params["conn_id"] == str(CHANNEL_ID) and params["now"] is not None
    assert db.commits == 1


def test_a_failed_write_is_rolled_back_and_does_not_raise():
    db = _DB(fail=True)

    channels_base.record_channel_activity(db, CHANNEL_ID)

    assert db.rollbacks == 1 and db.commits == 0


def test_the_webhook_writes_through_the_same_function_as_the_poller():
    assert inbound_activity.record_channel_activity is channels_base.record_channel_activity
    assert webhooks_api.record_inbound_activity is inbound_activity.record_inbound_activity


# --------------------------------------------------------------------------- the count


def test_a_webhook_message_counts_on_the_workspaces_oldest_channel_for_its_platform(monkeypatch):
    db = _DB(channel=SimpleNamespace(id=CHANNEL_ID))
    _sessions(monkeypatch, db)

    asyncio.run(inbound_activity.record_inbound_activity(WS, "telegram", MESSAGE))

    lookup_sql, lookup_params = db.calls[0]
    assert "ORDER BY created_at ASC LIMIT 1" in lookup_sql
    assert lookup_params == {"ws": str(WS), "platform": "telegram"}
    ((_sql, params),) = db.updates()
    assert params["conn_id"] == str(CHANNEL_ID)
    assert db.closed


def test_the_count_runs_off_the_event_loop_on_a_session_of_its_own(monkeypatch):
    db = _DB(channel=SimpleNamespace(id=CHANNEL_ID))
    opened = _sessions(monkeypatch, db)
    loop_thread = []

    async def deliver():
        loop_thread.append(threading.get_ident())
        await inbound_activity.record_inbound_activity(WS, "telegram", MESSAGE)

    asyncio.run(deliver())

    assert len(opened) == 1 and opened[0] != loop_thread[0]
    assert db.closed
    assert list(inspect.signature(inbound_activity.record_inbound_activity).parameters) == [
        "workspace_id", "platform", "body", "channel_id"], "the request's session is never handed to the count"


def test_a_status_callback_with_no_text_counts_nothing(monkeypatch):
    monkeypatch.setattr(inbound_activity, "_open_session", lambda: pytest.fail("no session for a callback"))

    asyncio.run(inbound_activity.record_inbound_activity(WS, "telegram", STATUS_ONLY))
    asyncio.run(inbound_activity.record_inbound_activity(WS, None, MESSAGE))


def test_a_platform_with_no_channel_row_counts_nothing(monkeypatch):
    db = _DB(channel=None)
    _sessions(monkeypatch, db)

    asyncio.run(inbound_activity.record_inbound_activity(WS, "telegram", MESSAGE))

    assert db.updates() == [] and db.closed


def test_a_failed_count_never_stops_the_message_and_closes_its_session(monkeypatch):
    db = _DB(fail=True)
    _sessions(monkeypatch, db)

    asyncio.run(inbound_activity.record_inbound_activity(WS, "telegram", MESSAGE))

    assert db.closed


# --------------------------------------------------------------------------- only an accepted message counts


class _Accepted(Exception):
    """Raised where the handler starts routing: the message got past every check."""


class _FakeRedis:
    def __init__(self, seen=()):
        self.store = {key: "1" for key in seen}

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True


class _Query:
    def __init__(self, found):
        self._found = found

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self._found

    def all(self):
        return []


def _deliver(monkeypatch, *, held=None, seen=()):
    """Post ``MESSAGE`` to the workspace webhook; answers the handler's result and each count it asked for."""
    workspace = SimpleNamespace(id=WS, is_active=True, settings={"integrations": {"telegram_default_chat_id": "7"}})
    counted = []

    async def count(workspace_id, platform, body):
        counted.append((workspace_id, platform))

    async def gate(*args, **kwargs):
        return held

    async def no_answer(*args, **kwargs):
        return None

    def routing(*args, **kwargs):
        raise _Accepted()

    monkeypatch.setattr(webhooks_api.config, "WEBHOOK_SECRET", None)
    monkeypatch.setattr(webhook_dedup, "_get_redis", lambda: _FakeRedis(seen))
    monkeypatch.setattr(webhooks_api, "record_inbound_activity", count)
    monkeypatch.setattr(webhooks_api, "_apply_trust_gate", gate)
    monkeypatch.setattr(webhooks_api, "_maybe_answer_question", no_answer)
    monkeypatch.setattr(webhooks_api, "WebhookIngestor", routing)
    body = b'{"update_id": 11, "message": {"chat": {"id": 7}, "text": "hello"}}'

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request({"type": "http", "method": "POST", "path": "/api/webhooks/ws/k", "query_string": b"",
                       "headers": [(b"content-type", b"application/json")]}, receive)
    db = SimpleNamespace(query=lambda *a, **k: _Query(workspace), commit=lambda: None)
    try:
        result = asyncio.run(webhooks_api.general_workspace_webhook(workspace_key="k", request=request, db=db))
    except _Accepted:
        result = "accepted"
    return result, counted


def test_an_accepted_message_counts_once(monkeypatch):
    result, counted = _deliver(monkeypatch)

    assert result == "accepted" and counted == [(WS, "telegram")]


def test_a_platforms_retry_counts_nothing(monkeypatch):
    result, counted = _deliver(monkeypatch, seen=[f"webhook:dedup:ws:{WS}:11"])

    assert result["status"] == "duplicate_ignored" and counted == []


def test_a_message_the_trust_gate_holds_counts_nothing(monkeypatch):
    held = {"status": "held", "routed": False, "reason": "trust_gate_hold"}

    result, counted = _deliver(monkeypatch, held=held)

    assert result == held and counted == []
