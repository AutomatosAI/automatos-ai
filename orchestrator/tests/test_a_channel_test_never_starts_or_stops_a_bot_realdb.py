"""What a channel's Test and a failed webhook install do to its status, against Postgres.

A Test checks the credentials: it never starts a channel a person stopped, and one failed check never stops a
polling bot that runs. A connect whose webhook the platform refused answers "active", and so does the row.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

import api.channels as channels_api
from channels.drivers import ConnectivityMode, VerifyResult

TOKEN = "stored-credential-placeholder"


@pytest.fixture
def db_session(test_engine):
    """A session whose commit releases a savepoint and whose rollback returns to one."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


class _Driver:
    """A platform that takes the credentials or not, and never the webhook address."""

    required_config = (("bot_token", "Bot Token", ""),)
    ok = True

    def default_mode(self):
        return ConnectivityMode.WEBHOOK

    def supports(self, _mode):
        return True

    async def verify(self, *, workspace_id, config):
        return VerifyResult(ok=self.ok, error=None if self.ok else "timed out")

    async def install_webhook(self, *, workspace_id, config, webhook_url):
        return VerifyResult(ok=False, error="the address was refused")


@pytest.fixture
def driver(monkeypatch):
    made = type("Driver", (_Driver,), {})
    monkeypatch.setattr(channels_api, "get_driver", lambda _platform: made)
    return made


def _channel(db, workspace_id, *, status="active", mode="polling") -> str:
    channel_id = str(uuid.uuid4())
    db.execute(text(
        "INSERT INTO channel_connections (id, workspace_id, platform, config, status, mode) "
        "VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), 'telegram', CAST(:c AS json), :s, :m)"),
        {"id": channel_id, "ws": workspace_id, "c": f'{{"bot_token": "{TOKEN}"}}', "s": status, "m": mode})
    return channel_id


def _row(db, channel_id):
    return db.execute(text("SELECT status, last_error, last_test_ok FROM channel_connections "
                           "WHERE id = CAST(:id AS uuid)"), {"id": channel_id}).one()


@pytest.mark.parametrize("mode, status, passes, after", [
    ("polling", "inactive", True, "inactive"),
    ("polling", "inactive", False, "inactive"),
    ("polling", "active", False, "active"),
    ("polling", "error", True, "active"),
    ("webhook", "inactive", True, "inactive"),
    ("webhook", "active", False, "error"),
    ("webhook", "error", True, "active"),
])
def test_a_test_leaves_a_stopped_channel_stopped_and_a_running_bot_running(
        db_session, seed_workspace, driver, mode, status, passes, after):
    workspace_id = seed_workspace()
    channel_id = _channel(db_session, workspace_id, status=status, mode=mode)
    driver.ok = passes

    asyncio.run(channels_api.test_channel(channel_id, ctx=SimpleNamespace(workspace_id=workspace_id), db=db_session))

    row = _row(db_session, channel_id)
    assert (row.status, row.last_test_ok) == (after, passes)
    assert row.last_error == (None if passes else "timed out")


def test_a_connect_whose_webhook_is_refused_is_active_in_its_row_too(db_session, seed_workspace, driver, monkeypatch):
    workspace_id = seed_workspace()
    monkeypatch.setattr(channels_api, "_webhook_url_for", lambda _db, _ws: "https://api.example.test/hook")

    answer = asyncio.run(channels_api.connect_channel_for_workspace(
        db_session, workspace_id, "telegram", {"bot_token": TOKEN}, mode="webhook"))

    row = _row(db_session, answer["id"])
    assert (answer["status"], row.status) == ("active", "active")
    assert "the address was refused" in row.last_error
