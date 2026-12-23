"""PRD-293 US-409 (D22) against Postgres: replacing a workspace's webhook address.

* The preview lists each connected webhook-mode channel whose platform posts to the address, says which
  are given the new address by Automatos, and changes nothing.
* Replace saves a new key; the inbound route answers the old address as it answers an unknown one, and
  the new address works. Every stored channel address of the workspace becomes the new one; another
  workspace's rows are untouched.
* A channel whose driver registers again is ``re_registered``; one whose driver cannot is
  ``must_reconnect``; one whose re-registration raises is ``failed``, and the replace stands.
* One audit record names who and the outcomes, never a key; no line this code logs carries a key.

Each test runs in a transaction rolled back at the end (``commit`` releases a savepoint).
"""
from __future__ import annotations

import asyncio
import itertools
import json
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import text

import api.webhooks as webhooks_api
from channels.drivers import VerifyResult
from channels.drivers.telegram import TelegramDriver
from config import config
from services import workspace_webhook_address as webhook_address

HOST = "api.example.test"
TOKEN_OK = "placeholder-bot-a"
TOKEN_RAISES = "placeholder-bot-b"
FIRST_CONNECTED = datetime(2026, 9, 3, 10, 0)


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


def _workspace(db, key, settings=None) -> uuid.UUID:
    ws = uuid.uuid4()
    db.execute(text(
        "INSERT INTO workspaces (id, name, is_active, webhook_key, settings) "
        "VALUES (CAST(:id AS uuid), 'test-ws', true, :key, CAST(:s AS jsonb))"),
        {"id": str(ws), "key": key, "s": json.dumps(settings or {})})
    return ws


_CONNECTED_AT = itertools.count()


def _channel(db, ws, platform, token, *, status="active", mode="webhook", address=None) -> str:
    """A channel row, connected a minute after the one before, so the oldest-first order is the order made."""
    channel_id = str(uuid.uuid4())
    db.execute(text(
        "INSERT INTO channel_connections (id, workspace_id, platform, config, status, mode, webhook_url, created_at) "
        "VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), :p, CAST(:c AS json), :s, :m, :u, :at)"),
        {"id": channel_id, "ws": str(ws), "p": platform, "c": json.dumps({"bot_token": token}),
         "s": status, "m": mode, "u": address, "at": FIRST_CONNECTED + timedelta(minutes=next(_CONNECTED_AT))})
    return channel_id


@pytest.fixture
def world(db_session, monkeypatch):
    """A workspace with a key and its channels, another workspace, a person; Telegram answered by a fake."""
    monkeypatch.setattr(config, "PUBLIC_API_HOST", HOST)
    db, old = db_session, uuid.uuid4().hex
    old_address = webhook_address.channel_webhook_address(old)
    ws, other = _workspace(db, old), _workspace(db, uuid.uuid4().hex)
    tag = uuid.uuid4().hex[:8]
    pk = db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                    {"u": f"person-{tag}", "e": f"person-{tag}@example.com"}).scalar_one()
    w = SimpleNamespace(
        db=db, ws=ws, other=other, old=old, old_address=old_address, pk=pk, registered=[],
        ctx=SimpleNamespace(auth_type="clerk", workspace_id=ws, user=SimpleNamespace(id=pk)),
        tg_ok=_channel(db, ws, "telegram", TOKEN_OK, address=old_address),
        tg_raises=_channel(db, ws, "telegram", TOKEN_RAISES, address=old_address),
        slack=_channel(db, ws, "slack", "placeholder-slack", address=old_address),
        polling=_channel(db, ws, "telegram", "placeholder-poll", mode="polling"),
        discord=_channel(db, ws, "discord", "placeholder-discord", address=old_address),
        idle=_channel(db, ws, "slack", "placeholder-idle", status="inactive", address=old_address),
        elsewhere=_channel(db, other, "telegram", TOKEN_OK, address=old_address),
    )

    async def reregister(self, *, workspace_id, config, webhook_url):
        w.registered.append((workspace_id, dict(config), webhook_url))
        if config.get("bot_token") == TOKEN_RAISES:
            raise RuntimeError(f"refused {webhook_url}")
        return VerifyResult(ok=True, identity=webhook_url)

    monkeypatch.setattr(TelegramDriver, "reregister_webhook", reregister)
    return w


def _run(fn, *args):
    return asyncio.run(fn(*args))


def _key(db, ws):
    return db.execute(text("SELECT webhook_key FROM workspaces WHERE id = CAST(:id AS uuid)"),
                      {"id": str(ws)}).scalar_one()


def _addresses(db, ws):
    return dict(db.execute(text("SELECT CAST(id AS text), webhook_url FROM channel_connections "
                                "WHERE workspace_id = CAST(:ws AS uuid)"), {"ws": str(ws)}).fetchall())


def _audits(db, ws):
    return db.execute(text("SELECT action, user_id, resource_id, resource_name, details FROM audit_logs "
                           "WHERE workspace_id = CAST(:ws AS uuid)"), {"ws": str(ws)}).fetchall()


def _inbound_refusal(call):
    with pytest.raises(HTTPException) as refused:
        call()
    return refused.value.status_code, refused.value.detail


def _post(db, key):
    async def body():
        return {"message": "hello"}

    request = SimpleNamespace(headers={"content-type": "application/json"}, json=body)
    return asyncio.run(webhooks_api.general_workspace_webhook(key, request, db))


def _get(db, key):
    return webhooks_api.workspace_webhook_verify(key, SimpleNamespace(query_params={}), db)


# ---------------------------------------------------------------------------
# The preview
# ---------------------------------------------------------------------------


def test_the_preview_lists_the_receiving_channels_and_changes_nothing(world):
    db = world.db
    before = (_key(db, world.ws), _addresses(db, world.ws))

    answer = webhook_address.preview(db, world.ws)

    assert [(c["id"], c["re_registers"], c["step"]) for c in answer["channels"]] == [
        (world.tg_ok, True, None), (world.tg_raises, True, None),
        (world.slack, False, "Copy its new address from Channels into your Slack app's Event Subscriptions."),
    ]
    assert answer["elsewhere"] == [] and answer["outside"] == webhook_address.OUTSIDE_NOTE
    assert (_key(db, world.ws), _addresses(db, world.ws)) == before
    assert _audits(db, world.ws) == [] and world.registered == []


def test_the_preview_names_a_bot_kept_in_the_older_integration_settings(db_session, monkeypatch):
    monkeypatch.setattr(config, "PUBLIC_API_HOST", HOST)
    ws = _workspace(db_session, uuid.uuid4().hex, {"integrations": {"whatsapp_access_token": "placeholder"}})

    answer = webhook_address.preview(db_session, ws)

    assert answer["channels"] == []
    assert answer["elsewhere"] == [webhook_address.LEGACY_NOTE.format(name="WhatsApp")]


# ---------------------------------------------------------------------------
# Replace
# ---------------------------------------------------------------------------


def test_replace_refuses_the_old_address_as_an_unknown_one_and_the_new_one_works(world):
    db = world.db

    new_key, _outcomes = webhook_address.replace(db, world.ctx, _run)

    assert _key(db, world.ws) == new_key and new_key != world.old
    unknown = uuid.uuid4().hex
    assert _inbound_refusal(lambda: _get(db, world.old)) == _inbound_refusal(lambda: _get(db, unknown)) == (
        404, "Unknown webhook")
    assert _inbound_refusal(lambda: _post(db, world.old)) == _inbound_refusal(lambda: _post(db, unknown))
    assert _get(db, new_key) == {"status": "ok"}


def test_each_channel_is_given_the_new_address_where_its_driver_can(world):
    db = world.db

    new_key, outcomes = webhook_address.replace(db, world.ctx, _run)

    new_address = webhook_address.channel_webhook_address(new_key)
    assert [(o["id"], o["outcome"]) for o in outcomes] == [
        (world.tg_ok, "re_registered"), (world.tg_raises, "failed"), (world.slack, "must_reconnect")]
    assert outcomes[1]["note"] == "Telegram could not be given the new address. Reconnect it in Channels."
    assert [(ws, cfg["bot_token"], url) for ws, cfg, url in world.registered] == [
        (str(world.ws), TOKEN_OK, new_address), (str(world.ws), TOKEN_RAISES, new_address)]
    addresses = _addresses(db, world.ws)
    assert addresses.pop(world.polling) is None
    assert set(addresses.values()) == {new_address}, "every stored address of the workspace is the new one"
    assert _addresses(db, world.other)[world.elsewhere] == world.old_address


def test_one_audit_record_names_who_and_no_key(world):
    db = world.db

    new_key, _outcomes = webhook_address.replace(db, world.ctx, _run)

    rows = _audits(db, world.ws)
    ((action, user_id, resource_id, resource_name, details),) = [r for r in rows if r.action == webhook_address.AUDIT_ACTION]
    assert (action, user_id, resource_id) == (webhook_address.AUDIT_ACTION, world.pk, str(world.ws))
    assert {k: details[k] for k in ("re_registered", "must_reconnect", "failed")} == {
        "re_registered": 1, "must_reconnect": 1, "failed": 1}
    written = json.dumps([[r.resource_id, r.resource_name, r.details] for r in rows])  # the channels' rows too (PRD-313)
    assert world.old not in written and new_key not in written


def test_no_line_this_code_logs_carries_a_key(world, monkeypatch):
    lines = []

    def keep(level):
        return lambda msg, *args, **_kw: lines.append((level, msg % args))

    monkeypatch.setattr(webhook_address, "logger", SimpleNamespace(
        info=keep("info"), warning=keep("warning"), error=keep("error")))

    new_key, _outcomes = webhook_address.replace(world.db, world.ctx, _run)

    assert [level for level, _ in lines] == ["warning", "info"], "the failed channel, then the replace"
    assert world.tg_raises in lines[0][1]
    for _level, line in lines:
        assert world.old not in line and new_key not in line
