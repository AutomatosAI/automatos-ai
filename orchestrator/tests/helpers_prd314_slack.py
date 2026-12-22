"""Shared stand-ins for the PRD-314 tests (``test_prd314_*``): the shared Slack app, over real Postgres.

``slack_db`` is a session whose commit releases a savepoint, rolled back at the end. ``slack_app`` sets the
app's three settings and an encryption key made for the test. ``slack`` answers for Slack: every call the
code makes to it is recorded, and nothing leaves the machine. No value here is shaped like a real token.

Not run locally: CI is the first run.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from types import SimpleNamespace
from typing import Any, Dict, Optional

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import text

from channels.slack_app.connections import SavedConnection, save_connection
from channels.slack_app.oauth import EXCHANGE_URL, REVOKE_URL, SCOPES, SlackInstall
from config import config
from core.credentials.encryption import reset_encryption_service
from core.models.channels import ChannelConnection

SIGNING = "placeholder-signing-value"
CLIENT_SECRET = "placeholder-client-value"
BOT_TOKEN = "placeholder-bot-value"
SITE = "https://app.example.test"
TEAM, OTHER_TEAM = "T0EXAMPLE1", "T0EXAMPLE2"
APP, BOT_USER, INSTALLER, WRITER = "A0EXAMPLE1", "U0EXAMPLEB", "U0EXAMPLEI", "U0EXAMPLEW"
DM = "D0EXAMPLE1"


@pytest.fixture(scope="module")
def slack_tables(test_engine):
    """The column, the index and the jobs table, in a test database that predates them."""
    from core.models.jobs import Job

    with test_engine.begin() as conn:
        conn.execute(text("ALTER TABLE channel_connections ADD COLUMN IF NOT EXISTS slack_team_id VARCHAR(64)"))
        conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS uq_channel_connections_slack_team "
                          "ON channel_connections (slack_team_id) WHERE slack_team_id IS NOT NULL"))
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS jobs"))
    Job.__table__.create(test_engine, checkfirst=True)


@pytest.fixture
def slack_db(test_engine, slack_tables):
    """A session whose commit releases a savepoint and whose rollback returns to one."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def slack_app(monkeypatch):
    """The shared app is set up on this install."""
    monkeypatch.setattr(config, "SLACK_CLIENT_ID", "placeholder-client-id")
    monkeypatch.setattr(config, "SLACK_CLIENT_SECRET", CLIENT_SECRET)
    monkeypatch.setattr(config, "SLACK_SIGNING_SECRET", SIGNING)
    monkeypatch.setattr(config, "FRONTEND_URL", SITE)
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode("utf-8"), raising=False)
    reset_encryption_service()
    yield
    reset_encryption_service()


def exchanged(**changes: Any) -> Dict[str, Any]:
    """What ``oauth.v2.access`` answers for a good install, with ``changes``."""
    return {
        "ok": True, "access_token": BOT_TOKEN, "token_type": "bot", "scope": ",".join(SCOPES),
        "bot_user_id": BOT_USER, "app_id": APP, "team": {"id": TEAM, "name": "Example Bakery"},
        "authed_user": {"id": INSTALLER}, "is_enterprise_install": False, **changes,
    }


class _Client:
    """``httpx.AsyncClient`` answering from ``Slack.answers``."""

    def __init__(self, slack: SimpleNamespace) -> None:
        self._slack = slack

    async def __aenter__(self) -> "_Client":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    async def post(self, url: str, **sent: Any) -> httpx.Response:
        self._slack.calls.append((url, sent))
        answer = self._slack.answers.get(url, {"ok": True})
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(200, json=answer)


@pytest.fixture
def slack(monkeypatch, slack_app):
    """Slack: ``answers`` by address, and the ``calls`` made to it."""
    state = SimpleNamespace(calls=[], answers={EXCHANGE_URL: exchanged(), REVOKE_URL: {"ok": True, "revoked": True}})
    monkeypatch.setattr(httpx, "AsyncClient", lambda *args, **kwargs: _Client(state))
    return state


def new_workspace(db: Any, settings: Optional[dict] = None) -> uuid.UUID:
    ws = uuid.uuid4()
    db.execute(text(
        "INSERT INTO workspaces (id, name, is_active, webhook_key, settings) "
        "VALUES (CAST(:id AS uuid), 'prd314-ws', true, :key, CAST(:s AS jsonb))"),
        {"id": str(ws), "key": uuid.uuid4().hex, "s": json.dumps(settings or {})})
    db.commit()
    return ws


def an_install(**changes: Any) -> SlackInstall:
    return SlackInstall(**{"team_id": TEAM, "team_name": "Example Bakery", "app_id": APP, "bot_user_id": BOT_USER,
                           "installer_id": INSTALLER, "token": BOT_TOKEN, **changes})


def connect(db: Any, ws: Any, **changes: Any) -> SavedConnection:
    """The workspace's Slack connection, made the way the callback makes it."""
    return save_connection(db, ws, an_install(**changes), None)


def row_of(db: Any, channel_id: Any) -> ChannelConnection:
    db.expire_all()
    return db.query(ChannelConnection).filter(ChannelConnection.id == uuid.UUID(str(channel_id))).one()


def set_config(db: Any, channel_id: Any, **values: Any) -> None:
    row = row_of(db, channel_id)
    row.config = {**row.config, **values}
    db.commit()


def direct_message(text_: Optional[str] = "Hello", **event: Any) -> Dict[str, Any]:
    """A signed body's content: a direct message to the bot."""
    return {
        "type": "event_callback", "team_id": TEAM, "api_app_id": APP, "event_id": f"Ev{uuid.uuid4().hex[:10]}",
        "event_time": int(time.time()), "token": "placeholder-old-style-value",
        "event": {"type": "message", "channel_type": "im", "channel": DM, "user": WRITER,
                  "ts": "1700000000.000100", "text": text_, **event},
    }


def signed(body: Any, *, secret: str = SIGNING, at: Optional[float] = None) -> Dict[str, Any]:
    """``content`` and ``headers`` for a request Slack signed."""
    raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    ts = str(int(at if at is not None else time.time()))
    digest = hmac.new(secret.encode("utf-8"), f"v0:{ts}:".encode("utf-8") + raw, hashlib.sha256).hexdigest()
    return {"content": raw, "headers": {"content-type": "application/json", "x-slack-request-timestamp": ts,
                                        "x-slack-signature": f"v0={digest}"}}
