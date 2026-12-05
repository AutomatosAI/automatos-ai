"""PRD-293 US-209 and US-210 against Postgres: a channel's facts, and who set a secret and when.

* ``GET /api/channels`` names the account, the state, the last Test, what uses the channel (Auto's questions,
  the notification events delivered through it, its default agent) and the person who set its credentials,
  from the rows those facts already live in; nothing of another workspace reaches it.
* ``GET /api/channels/platforms`` says connected only for this workspace's connected channels.
* A channel's credentials and a model key saved by a person record who and when, and the reads name the
  person; a write with no person behind it records neither.

Each test runs in a transaction rolled back at the end (``commit`` releases a savepoint).
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text

import api.channels as channels_api
import api.user_api_keys as uak
from channels import facts
from channels.drivers import VerifyResult
from core.llm.key_check import ApiKeyValidation
from modules.tools.discovery import handlers_channels

PERSON = "Ana Operator"
AGENT = "Front desk"
STORED = "stored-credential-placeholder"
NEW_STORED = "replacement-credential-placeholder"
RAW_KEY = "sk-placeholder-0000000000"
PREFERENCES_REVISION = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd128_notifications.py"
CONNECTED = datetime(2026, 9, 3, 10, 0)
LAST_MESSAGE = datetime(2026, 12, 5, 14, 2)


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


def _revision_statements(path: Path) -> list:
    spec = importlib.util.spec_from_file_location(f"revision_{path.stem}", path)
    revision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(revision)
    statements: list = []
    revision.op = SimpleNamespace(execute=statements.append)
    revision.upgrade()
    return statements


@pytest.fixture(autouse=True)
def quiet(monkeypatch, db_session):
    """Production's notification settings table (a ``create_all`` database has none: prd128's DDL), each
    row's own status, every caller shown the address, the keys decrypted as stored."""
    for statement in _revision_statements(PREFERENCES_REVISION):
        db_session.execute(text(statement))
    monkeypatch.setattr(facts, "status_reader", lambda: (lambda row: row.status))
    monkeypatch.setattr(channels_api, "status_reader", lambda: (lambda row: row.status))
    monkeypatch.setattr(channels_api, "may_see_webhook_address", lambda db, ctx: True)
    monkeypatch.setattr(uak, "get_encryption_service", lambda: _PlainText())
    monkeypatch.setattr(uak, "workspace_permission_granted", lambda db, ctx, permission: True)


class _PlainText:
    def encrypt(self, raw):
        return raw

    def decrypt(self, stored):
        return stored


@pytest.fixture
def world(db_session, seed_workspace):
    """Two workspaces, a named person, and an agent in each."""
    tag = uuid.uuid4().hex[:8]
    pk = db_session.execute(text(
        "INSERT INTO users (username, email, name, is_active) VALUES (:u, :e, :n, true) RETURNING id"),
        {"u": f"person-{tag}", "e": f"person-{tag}@example.com", "n": PERSON}).scalar_one()
    home, other = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    for workspace, chosen in ((home, "telegram"), (other, "slack")):  # where each sends Auto's questions
        db_session.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:id AS uuid)"),
                           {"s": json.dumps({"orchestrator": {"preferred_channel": chosen}}), "id": str(workspace)})
    return SimpleNamespace(
        home=home, other=other, pk=pk,
        person=SimpleNamespace(auth_type="clerk", workspace_id=home, user=SimpleNamespace(id=pk, email=None)),
        system=SimpleNamespace(auth_type="api_key", workspace_id=home, user=None),
        home_agent=_agent(db_session, home, AGENT), other_agent=_agent(db_session, other, "Elsewhere"),
    )


def _agent(db, workspace_id, name) -> int:
    return db.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
        "VALUES (:n, 'custom', CAST(:w AS uuid), 'active', CAST('{}' AS json)) RETURNING id"),
        {"n": name, "w": str(workspace_id)}).scalar_one()


def _channel(db, workspace_id, platform, *, status="active", created_at=CONNECTED, agent=None,
             metadata=None, last_error=None) -> str:
    channel_id = str(uuid.uuid4())
    db.execute(text(
        "INSERT INTO channel_connections (id, workspace_id, platform, config, status, mode, metadata, "
        "default_agent_id, last_error, message_count, last_activity_at, created_at) "
        "VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), :p, CAST(:c AS json), :s, 'webhook', CAST(:m AS json), "
        ":a, :e, 3, :last, :created)"),
        {"id": channel_id, "ws": str(workspace_id), "p": platform, "c": json.dumps({"bot_token": STORED}),
         "s": status, "m": json.dumps(metadata or {}), "a": agent, "e": last_error, "last": LAST_MESSAGE,
         "created": created_at})
    return channel_id


def _notify(db, workspace_id, event_type, destination, channel_id=None) -> None:
    db.execute(text(
        "INSERT INTO notification_preferences (workspace_id, event_type, destination, channel_connection_id) "
        "VALUES (CAST(:ws AS uuid), :e, :d, CAST(:c AS uuid))"),
        {"ws": str(workspace_id), "e": event_type, "d": destination, "c": channel_id})


def _stamp(db, channel_id) -> tuple:
    return tuple(db.execute(text("SELECT set_at, set_by FROM channel_connections WHERE id = CAST(:id AS uuid)"),
                            {"id": channel_id}).one())


def _view(db, ctx, channel_id) -> dict:
    (view,) = [v for v in channels_api.list_channels(ctx=ctx, db=db) if v["id"] == channel_id]
    return view


# --------------------------------------------------------------------------- the list


def test_a_connected_channel_answers_each_fact_from_where_it_lives(db_session, world):
    channel = _channel(db_session, world.home, "telegram", agent=world.home_agent,
                       metadata={"username": "harbour_bot"})
    _notify(db_session, world.home, "heartbeat_complete", "telegram")
    _notify(db_session, world.home, "task_failed", "channel", channel)
    channels_api.update_channel(channel, {"config": {"bot_token": NEW_STORED}}, ctx=world.person, db=db_session)

    view = _view(db_session, world.person, channel)

    assert (view["state"], view["connected_as"], view["mode"]) == ("connected", "@harbour_bot", "webhook")
    assert (view["created_at"], view["last_activity_at"]) == (
        CONNECTED.replace(tzinfo=timezone.utc).isoformat(), LAST_MESSAGE.replace(tzinfo=timezone.utc).isoformat())
    assert view["used_by"] == [
        {"use": "auto_questions"},
        {"use": "notifications", "events": ["heartbeat_complete", "task_failed"]},
        {"use": "agent", "agent_id": world.home_agent, "name": AGENT},
    ]
    assert view["set_by_name"] == PERSON and view["set_at"] is not None
    assert view["last_test"] is None
    assert STORED not in json.dumps(view) and NEW_STORED not in json.dumps(view)


def test_a_test_records_its_outcome_and_the_list_answers_it_without_the_credentials(db_session, world, monkeypatch):
    class _Refusing:
        async def verify(self, *, workspace_id, config):
            return VerifyResult(ok=False, error=f"refused key {config['bot_token']}")

    monkeypatch.setattr(channels_api, "get_driver", lambda platform: _Refusing)
    channel = _channel(db_session, world.home, "telegram")

    answer = asyncio.run(channels_api.test_channel(channel, ctx=world.person, db=db_session))

    view = _view(db_session, world.person, channel)
    assert answer["status"] == "error" and STORED not in answer["detail"]
    assert view["state"] == "error" and view["last_test"]["ok"] is False and view["last_test"]["at"]
    assert "refused key" in view["last_error"] and STORED not in json.dumps(view)


def test_nothing_of_another_workspace_reaches_the_list_or_the_platforms(db_session, world):
    _channel(db_session, world.other, "telegram", created_at=datetime(2020, 1, 1))  # older than the home one
    _channel(db_session, world.other, "slack")
    _notify(db_session, world.other, "heartbeat_complete", "telegram")
    channel = _channel(db_session, world.home, "telegram", agent=world.other_agent)

    views = channels_api.list_channels(ctx=world.person, db=db_session)
    platforms = channels_api.list_supported_platforms(ctx=world.person, db=db_session)

    assert [view["id"] for view in views] == [channel]
    assert views[0]["used_by"] == [{"use": "auto_questions"}], "no other workspace's settings or agent"
    assert {entry["platform"]: entry["connected"] for entry in platforms}["slack"] is False
    assert {entry["platform"]: entry["connected"] for entry in platforms}["telegram"] is True


def test_a_channel_with_nothing_recorded_answers_null(db_session, world):
    channel = _channel(db_session, world.home, "webhook", status="inactive")

    view = _view(db_session, world.person, channel)

    assert (view["state"], view["connected_as"], view["last_test"], view["last_error"]) == (
        "not_connected", None, None, None)
    assert (view["used_by"], view["set_at"], view["set_by_name"]) == ([], None, None)


# --------------------------------------------------------------------------- who set a channel's credentials


def test_credentials_saved_with_no_person_behind_them_record_neither(db_session, world):
    channel = _channel(db_session, world.home, "telegram")
    channels_api.update_channel(channel, {"config": {"bot_token": NEW_STORED}}, ctx=world.person, db=db_session)
    assert _stamp(db_session, channel)[1] == world.pk

    channels_api.update_channel(channel, {"config": {"bot_token": STORED}}, ctx=world.system, db=db_session)
    assert _stamp(db_session, channel) == (None, None)

    channels_api.update_channel(channel, {"config": {"bot_token": NEW_STORED}}, ctx=world.person, db=db_session)
    asyncio.run(handlers_channels.configure_channel(
        db_session, world.home, {"channel_id": channel, "config": {"bot_token": STORED}}))
    assert _stamp(db_session, channel) == (None, None)


# --------------------------------------------------------------------------- who set a model key


def _save_key(db, ctx, workspace_id):
    fields = {"workspace_id": workspace_id, "provider": "openai", "base_url": None, "provider_workspace_id": None,
              "key_fingerprint": None, "display_name": "My Openai Key"}
    validation = ApiKeyValidation(valid=False, message="refused", tested_at=None)
    return uak._store_checked_key(db, fields, RAW_KEY, _PlainText(), validation, ctx)


def test_a_model_key_saved_by_a_person_is_listed_with_their_name(db_session, world):
    row = _save_key(db_session, world.person, world.home)
    _save_key(db_session, SimpleNamespace(workspace_id=world.other, user=SimpleNamespace(id=world.pk)), world.other)

    (listed,) = uak.list_api_keys(ctx=world.person, db=db_session)

    assert (row.set_by, listed.id, listed.set_by_name) == (world.pk, row.id, PERSON)
    assert listed.set_at is not None and RAW_KEY not in listed.model_dump_json()


def test_a_model_key_saved_with_no_person_behind_it_records_neither(db_session, world):
    row = _save_key(db_session, world.system, world.home)

    (listed,) = uak.list_api_keys(ctx=world.system, db=db_session)

    assert (row.set_at, row.set_by) == (None, None)
    assert (listed.set_at, listed.set_by_name) == (None, None)
