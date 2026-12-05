"""PRD-293 US-209: a message that arrives by webhook counts on its channel, as a polled one does.

* ``channels.base.record_channel_activity`` is the one write of ``message_count`` and ``last_activity_at``:
  the polling adapter and the workspace webhook both write through it, and it writes one row only.
* A webhook message with text counts on the workspace's channel for its platform; a status callback with
  no text, or a platform with no channel row, counts nothing.
* A failed write is rolled back and never stops the message.

Fake sessions: no database, no Redis, no platform.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from uuid import uuid4

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import tests.conftest as _conftest  # noqa: E402

_conftest._restore_real_app_modules()

from api import webhooks as webhooks_api  # noqa: E402
from channels import base as channels_base  # noqa: E402

CHANNEL_ID = uuid4()
MESSAGE = {"update_id": 11, "message": {"chat": {"id": 7}, "text": "hello"}}
STATUS_ONLY = {"update_id": 12}


class _DB:
    """Records each statement; ``fail`` makes every execute raise."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls: list = []
        self.commits = 0
        self.rollbacks = 0

    def execute(self, clause, params=None):
        if self.fail:
            raise RuntimeError("database unavailable")
        self.calls.append((" ".join(str(clause).split()), dict(params or {})))

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _workspace():
    return SimpleNamespace(id=uuid4(), settings={})


def _channel_found(monkeypatch, channel):
    seen = []

    def lookup(db, workspace_id, platform):
        seen.append((workspace_id, platform))
        return channel

    monkeypatch.setattr(webhooks_api, "_channel_for_platform", lookup)
    return seen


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
    assert webhooks_api.record_channel_activity is channels_base.record_channel_activity


def test_a_webhook_message_counts_on_the_workspaces_channel_for_its_platform(monkeypatch):
    workspace = _workspace()
    seen = _channel_found(monkeypatch, SimpleNamespace(id=CHANNEL_ID))
    db = _DB()

    webhooks_api._record_inbound_activity(db, workspace, "telegram", MESSAGE)

    assert seen == [(workspace.id, "telegram")]
    ((_sql, params),) = db.calls
    assert params["conn_id"] == str(CHANNEL_ID)


def test_a_status_callback_with_no_text_counts_nothing(monkeypatch):
    seen = _channel_found(monkeypatch, SimpleNamespace(id=CHANNEL_ID))
    db = _DB()

    webhooks_api._record_inbound_activity(db, _workspace(), "telegram", STATUS_ONLY)

    assert seen == [] and db.calls == []


def test_a_platform_with_no_channel_row_counts_nothing(monkeypatch):
    _channel_found(monkeypatch, None)
    db = _DB()

    webhooks_api._record_inbound_activity(db, _workspace(), "telegram", MESSAGE)

    assert db.calls == []


def test_a_failed_channel_lookup_never_stops_the_message(monkeypatch):
    def lookup(db, workspace_id, platform):
        raise RuntimeError("lookup failed")

    monkeypatch.setattr(webhooks_api, "_channel_for_platform", lookup)
    db = _DB()

    webhooks_api._record_inbound_activity(db, _workspace(), "telegram", MESSAGE)

    assert db.calls == []
