"""PRD-293 US-209 and US-210 without a database: a channel's facts, and who set a secret and when.

* ``GET /api/channels`` answers, for each channel, the account it is connected as, its state in words, the
  error's text with nothing secret in it, its mode, when it was connected, its last message, the last Test,
  what uses it, and when and by whom its credentials were set. A fact nothing records is null.
* ``GET /api/channels/platforms`` says, for each platform, whether the workspace has a connected channel.
* A Test records its outcome and time; a failed one answers its error without the channel's credentials.
* A channel's credentials and a workspace's model key saved by a person record who and when; a write with
  no person behind it records neither.

Fake sessions and drivers: no database, no Redis, no platform.
"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import api.channels as channels_api  # noqa: E402
import api.user_api_keys as uak  # noqa: E402
from channels import facts  # noqa: E402
from channels.drivers import VerifyResult, get_driver  # noqa: E402
from core.llm.key_check import ApiKeyValidation  # noqa: E402
from modules.tools.discovery import handlers_channels  # noqa: E402

WS = "00000000-0000-0000-0000-0000000000aa"
CHANNEL = "11111111-2222-3333-4444-555555555555"
PERSON = "Ana Operator"
PERSON_PK = 42
# Built at run time: placeholders shaped like a platform's tokens, never a real one.
BOT_TOKEN = ":".join(("1234567", "z" * 30))
SLACK_TOKEN = "-".join(("xoxb", "0000", "placeholder"))
STORED_SECRET = "stored-credential-placeholder"
SET_AT = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
TESTED_AT = datetime(2026, 12, 5, 9, 12, tzinfo=timezone.utc)
LAST_MESSAGE = datetime(2026, 12, 5, 14, 2)
CONNECTED = datetime(2026, 9, 3, 10, 0)


def _row(**over):
    base = dict(
        id=CHANNEL, platform="telegram", status="active", mode="webhook", webhook_url=None, last_verified=None,
        last_error=None, metadata={}, config={"bot_token": BOT_TOKEN, "trigger_mode": "strict"},
        default_agent_id=None, message_count=0, last_activity_at=None, created_at=None, last_test_at=None,
        last_test_ok=None, set_at=None, default_agent_name=None, set_by_name=None, first_of_platform=True,
    )
    return SimpleNamespace(**{**base, **over})


# The workspace's settings: Auto's questions go to Telegram.
QUESTIONS_TO_TELEGRAM = {"orchestrator": {"preferred_channel": "telegram"}}


class _ScriptedDB:
    """Answers the list's reads by their text: the rows, whether the notification settings table exists,
    the notification settings, and the workspace's settings."""

    def __init__(self, rows=(), prefs=(), present=True, settings=None):
        self.rows, self.prefs, self.present = list(rows), list(prefs), present
        self.settings = QUESTIONS_TO_TELEGRAM if settings is None else settings
        self.calls: list = []
        self.commits = 0

    def execute(self, clause, params=None):
        sql = " ".join(str(clause).split())
        self.calls.append((sql, dict(params or {})))
        if "to_regclass" in sql:
            return SimpleNamespace(fetchone=lambda: (self.present,))
        if "FROM notification_preferences" in sql:
            return SimpleNamespace(fetchall=lambda: self.prefs)
        if "SELECT settings FROM workspaces" in sql:
            return SimpleNamespace(fetchone=lambda: SimpleNamespace(settings=self.settings))
        return SimpleNamespace(fetchall=lambda: self.rows, fetchone=lambda: self.rows[0] if self.rows else None)

    def commit(self):
        self.commits += 1

    def rollback(self):
        pass

    def updates(self):
        return [(sql, params) for sql, params in self.calls if sql.startswith("UPDATE")]


@pytest.fixture
def listed(monkeypatch):
    """The list, its rows' own status and every role shown the address."""
    monkeypatch.setattr(facts, "status_reader", lambda: (lambda row: row.status))
    monkeypatch.setattr(channels_api, "may_see_webhook_address", lambda db, ctx: True)

    def _list(rows, prefs=(), present=True, settings=None):
        return channels_api.list_channels(ctx=SimpleNamespace(workspace_id=WS),
                                          db=_ScriptedDB(rows, prefs, present, settings))

    return _list


def _pref(event_type, destination, channel_platform=None):
    return SimpleNamespace(event_type=event_type, destination=destination, channel_platform=channel_platform)


# --------------------------------------------------------------------------- the list


def test_a_connected_channel_answers_each_fact(listed):
    row = _row(metadata={"username": "harbour_bot", "bot_id": 1}, last_test_at=TESTED_AT, last_test_ok=True,
               set_at=SET_AT, set_by_name=PERSON, default_agent_id=7, default_agent_name="Front desk",
               last_activity_at=LAST_MESSAGE, created_at=CONNECTED, message_count=3)
    prefs = [_pref("heartbeat_complete", "telegram"), _pref("task_failed", "channel", "telegram"),
             _pref("mission_done", "whatsapp"), _pref("mission_done", "in_app")]

    (view,) = listed([row], prefs)

    assert (view["state"], view["connected_as"], view["mode"]) == ("connected", "@harbour_bot", "webhook")
    assert view["last_test"] == {"ok": True, "at": TESTED_AT.isoformat()}
    assert view["used_by"] == [
        {"use": "auto_questions"},
        {"use": "notifications", "events": ["heartbeat_complete", "task_failed"]},
        {"use": "agent", "agent_id": 7, "name": "Front desk"},
    ]
    assert (view["set_at"], view["set_by_name"]) == (SET_AT.isoformat(), PERSON)
    assert (view["last_activity_at"], view["created_at"]) == ("2026-12-05T14:02:00+00:00", "2026-09-03T10:00:00+00:00")
    assert BOT_TOKEN not in json.dumps(view)


def test_every_time_carries_utc_explicitly(listed):
    an_hour_ahead = timezone(timedelta(hours=1))
    row = _row(created_at=CONNECTED, last_activity_at=LAST_MESSAGE, last_verified=datetime(2026, 7, 1, 9, 0),
               last_test_at=datetime(2026, 7, 1, 10, 0, tzinfo=an_hour_ahead), last_test_ok=True,
               set_at=datetime(2026, 7, 1, 11, 0, tzinfo=an_hour_ahead))

    (view,) = listed([row])

    times = [view["created_at"], view["last_activity_at"], view["last_verified"], view["last_test"]["at"],
             view["set_at"]]
    assert all(moment.endswith("+00:00") for moment in times), times
    assert (view["last_test"]["at"], view["set_at"]) == ("2026-07-01T09:00:00+00:00", "2026-07-01T10:00:00+00:00")


@pytest.mark.parametrize("settings, uses_questions", [
    ({"orchestrator": {"preferred_channel": "telegram"}}, {"telegram"}),
    ({"orchestrator": {"preferred_channel": "slack"}}, {"slack"}),
    ({"default_notification_channel": "slack"}, {"slack"}),
    ({}, set()),
    ({"orchestrator": {"preferred_channel": "in_app"}}, set()),
], ids=["telegram", "slack", "default-slack", "nothing-set", "in-app"])
def test_auto_s_questions_mark_the_channel_the_readiness_item_resolves(listed, settings, uses_questions):
    from services.readiness.questions_channel import question_platform

    rows = [_row(id="t", platform="telegram"), _row(id="s", platform="slack", config={"bot_token": SLACK_TOKEN})]

    views = listed(rows, settings=settings)

    marked = {view["platform"] for view in views if {"use": "auto_questions"} in view["used_by"]}
    assert marked == uses_questions
    assert marked == ({question_platform(settings)} - {None})


def test_a_fact_nothing_records_is_null(listed):
    (view,) = listed([_row(platform="webhook", status="inactive", config={"webhook_url": "https://hooks.example.test/x"})])

    assert (view["state"], view["connected_as"], view["last_test"], view["last_error"]) == (
        "not_connected", None, None, None)
    assert (view["used_by"], view["set_at"], view["set_by_name"], view["last_activity_at"]) == ([], None, None, None)


def test_only_the_first_channel_of_a_platform_carries_auto_s_questions_and_notifications(listed):
    second = _row(first_of_platform=False)

    (view,) = listed([second], [_pref("heartbeat_complete", "telegram")])

    assert view["used_by"] == []


def test_an_install_with_no_notification_settings_table_is_notified_of_nothing(listed):
    db_rows = [_row()]

    (view,) = listed(db_rows, [_pref("heartbeat_complete", "telegram")], present=False)

    assert view["used_by"] == [{"use": "auto_questions"}]


def test_an_errored_channel_says_so_and_its_text_carries_no_secret(listed):
    error = (f"network error: GET https://api.telegram.org/bot{BOT_TOKEN}/getMe refused; "
             f"key {STORED_SECRET}; Authorization: Bearer {STORED_SECRET}x; {SLACK_TOKEN}")
    row = _row(status="error", last_error=error, config={"bot_token": BOT_TOKEN, "other": STORED_SECRET})

    (view,) = listed([row])

    assert view["state"] == "error" and "api.telegram.org" in view["last_error"]
    answer = json.dumps(view)
    assert BOT_TOKEN not in answer and STORED_SECRET not in answer and SLACK_TOKEN not in answer


def test_clean_error_keeps_no_token_even_without_the_config():
    cleaned = facts.clean_error(f"refused {BOT_TOKEN} and {SLACK_TOKEN}", {})

    assert BOT_TOKEN not in cleaned and SLACK_TOKEN not in cleaned
    assert facts.clean_error(None, {}) is None and facts.clean_error("", {}) is None


@pytest.mark.parametrize("platform, metadata, account", [
    ("telegram", {"username": "harbour_bot"}, "@harbour_bot"),
    ("slack", {"team": "Harbourline", "user": "bot"}, "Harbourline"),
    ("slack", {"user": "bot"}, "bot"),
    ("discord", {"username": "harbour"}, "harbour"),
    ("whatsapp", {"verified_name": None, "display_phone_number": "+351 900 000 000"}, "+351 900 000 000"),
    ("webhook", {"username": "ignored"}, None),
    ("telegram", {}, None),
    ("teams", {"username": "gone"}, None),
])
def test_each_platform_names_the_account_from_its_stored_metadata(platform, metadata, account):
    assert facts.connected_as(platform, metadata) == account


# --------------------------------------------------------------------------- the platforms


def test_the_platforms_say_which_have_a_connected_channel(monkeypatch):
    rows = [SimpleNamespace(id="a", platform="telegram", status="active"),
            SimpleNamespace(id="b", platform="slack", status="inactive"),
            SimpleNamespace(id="c", platform="whatsapp", status="error"),
            SimpleNamespace(id="d", platform="discord", status="inactive")]
    polling = {"d"}  # its poller runs on the polling worker
    monkeypatch.setattr(channels_api, "status_reader",
                        lambda: (lambda row: "active" if row.id in polling else row.status))
    db = _ScriptedDB(rows)

    answer = channels_api.list_supported_platforms(ctx=SimpleNamespace(workspace_id=WS), db=db)

    assert {entry["platform"]: entry["connected"] for entry in answer} == {
        "discord": True, "slack": False, "telegram": True, "webhook": False, "whatsapp": False}
    assert db.calls[0][1] == {"ws_id": WS}


def test_without_a_workspace_every_platform_is_not_connected(monkeypatch):
    monkeypatch.setattr(channels_api, "status_reader", lambda: (lambda row: row.status))

    class _NoRead:
        def execute(self, *_args, **_kwargs):
            raise AssertionError("no channel read without a workspace")

    answer = channels_api.list_supported_platforms(ctx=SimpleNamespace(workspace_id=None), db=_NoRead())

    assert answer and not any(entry["connected"] for entry in answer)


# --------------------------------------------------------------------------- Test


class _RefusingDriver:
    async def verify(self, *, workspace_id, config):
        return VerifyResult(ok=False, error=f"GET https://api.telegram.org/bot{config['bot_token']}/getMe: 401")


def test_a_test_records_its_outcome_and_answers_without_the_credentials(monkeypatch):
    monkeypatch.setattr(channels_api, "get_driver", lambda platform: _RefusingDriver)
    db = _ScriptedDB([SimpleNamespace(platform="telegram", config={"bot_token": BOT_TOKEN}, metadata={})])

    answer = asyncio.run(channels_api.test_channel(CHANNEL, ctx=SimpleNamespace(workspace_id=WS), db=db))

    assert answer["status"] == "error" and BOT_TOKEN not in json.dumps(answer)
    ((sql, params),) = db.updates()
    assert "last_test_at = CASE WHEN :tested" in sql and "last_test_ok = CASE WHEN :tested" in sql
    assert (params["tested"], params["ok"]) == (True, False)


# --------------------------------------------------------------------------- who set a channel's credentials


def _person():
    return SimpleNamespace(workspace_id=WS, user=SimpleNamespace(id=PERSON_PK))


def _system():
    return SimpleNamespace(workspace_id=WS, auth_type="api_key", user=None)


def _put(ctx, payload):
    db = _ScriptedDB([SimpleNamespace(id=CHANNEL, config={"trigger_mode": "allow_all"})])
    assert channels_api.update_channel(CHANNEL, payload, ctx=ctx, db=db) == {"status": "updated"}
    ((sql, params),) = db.updates()
    return sql, params


def test_new_credentials_saved_by_a_person_record_who_and_when():
    sql, params = _put(_person(), {"config": {"bot_token": BOT_TOKEN}})

    assert "set_at = :set_at" in sql and "set_by = :set_by" in sql
    assert params["set_by"] == PERSON_PK and params["set_at"] is not None


def test_new_credentials_with_no_person_behind_them_record_neither():
    sql, params = _put(_system(), {"config": {"bot_token": BOT_TOKEN}})

    assert "set_at = :set_at" in sql and (params["set_at"], params["set_by"]) == (None, None)


def test_a_trigger_mode_change_is_no_credential_change():
    sql, params = _put(_person(), {"trigger_mode": "communication_only"})

    assert "set_at" not in sql and "set_by" not in params


def test_a_config_that_changes_no_credential_records_nothing():
    db = _ScriptedDB([SimpleNamespace(id=CHANNEL, config={"bot_token": BOT_TOKEN, "trigger_mode": "strict"})])

    channels_api.update_channel(CHANNEL, {"config": {"bot_token": BOT_TOKEN}}, ctx=_person(), db=db)

    ((sql, params),) = db.updates()
    assert "config = :config" in sql
    assert "set_at" not in sql and "set_by" not in params


def test_autos_config_that_changes_no_credential_records_nothing():
    db = _ScriptedDB([SimpleNamespace(id=CHANNEL, config={"bot_token": BOT_TOKEN, "trigger_mode": "strict"})])
    params = {"channel_id": CHANNEL, "config": {"bot_token": BOT_TOKEN}, "_driving_user_id": PERSON_PK}

    assert asyncio.run(handlers_channels.configure_channel(db, WS, params))["success"] is True

    ((sql, written),) = db.updates()
    assert "set_at" not in sql and "set_by" not in written


@pytest.mark.parametrize("stored, written, recorded", [
    ({"bot_token": BOT_TOKEN}, {"bot_token": BOT_TOKEN, "trigger_mode": "allow_all"}, False),
    ({"bot_token": BOT_TOKEN, "trigger_mode": "strict"}, {"bot_token": BOT_TOKEN}, False),
    ({"bot_token": BOT_TOKEN}, {"bot_token": "-".join(("other", "placeholder"))}, True),
    ({"bot_token": BOT_TOKEN}, {}, True),
    ("{\"bot_token\": \"" + BOT_TOKEN + "\"}", {"bot_token": BOT_TOKEN}, False),
], ids=["mode-added", "mode-dropped", "token-replaced", "token-removed", "stored-as-text"])
def test_one_rule_says_when_a_config_write_records_who_and_when(stored, written, recorded):
    stamp = facts.credential_set_values(stored, written, PERSON_PK)

    assert bool(stamp) is recorded
    if recorded:
        assert stamp["set_by"] == PERSON_PK and stamp["set_at"] is not None


@pytest.mark.parametrize("set_by, recorded", [(PERSON_PK, True), (None, False)])
def test_a_connect_records_who_set_the_credentials_only_for_a_person(set_by, recorded):
    db = _ScriptedDB()

    channels_api._insert_inactive_connection(db, WS, "telegram", {"bot_token": BOT_TOKEN}, None, set_by)

    ((_sql, params),) = [call for call in db.calls if call[0].startswith("INSERT")]
    assert params["set_by"] == set_by and (params["set_at"] is not None) is recorded


@pytest.mark.parametrize("config, cleared", [({"bot_token": BOT_TOKEN}, True), ({"trigger_mode": "allow_all"}, False)])
def test_autos_credential_change_records_neither(config, cleared):
    db = _ScriptedDB([SimpleNamespace(id=CHANNEL, config={"trigger_mode": "strict"})])

    reply = asyncio.run(handlers_channels.configure_channel(db, WS, {"channel_id": CHANNEL, "config": config}))

    assert reply["success"] is True
    ((sql, params),) = db.updates()
    assert ("set_at = :set_at" in sql) is cleared
    if cleared:
        assert (params["set_at"], params["set_by"]) == (None, None)


def test_the_channel_tools_are_told_who_the_call_is_made_for():
    from modules.tools.discovery.platform_executor import _DRIVER_AWARE_ACTIONS

    assert {"platform_connect_channel", "platform_configure_channel"} <= set(_DRIVER_AWARE_ACTIONS)


def test_autos_credential_change_for_a_person_records_who_and_when():
    db = _ScriptedDB([SimpleNamespace(id=CHANNEL, config={"trigger_mode": "strict"})])
    params = {"channel_id": CHANNEL, "config": {"bot_token": BOT_TOKEN}, "_driving_user_id": PERSON_PK}

    reply = asyncio.run(handlers_channels.configure_channel(db, WS, params))

    assert reply["success"] is True
    ((sql, written),) = db.updates()
    assert "set_by = :set_by" in sql
    assert written["set_by"] == PERSON_PK and written["set_at"] is not None


def test_autos_connect_for_a_person_records_who_set_the_credentials(monkeypatch):
    seen = {}

    async def connect(db, **kwargs):
        seen.update(kwargs)
        return {"id": CHANNEL, "status": "active"}

    monkeypatch.setattr(channels_api, "connect_channel_for_workspace", connect)
    params = {"platform": "telegram", "config": {"bot_token": BOT_TOKEN}, "_driving_user_id": PERSON_PK}

    reply = asyncio.run(handlers_channels.connect_channel(object(), WS, params))

    assert reply["success"] is True and seen["set_by"] == PERSON_PK


# --------------------------------------------------------------------------- who set a model key


class _KeyDB:
    def __init__(self):
        self.added = []

    def add(self, row):
        self.added.append(row)

    def commit(self):
        pass

    def refresh(self, row):
        pass


def _stored_key(ctx):
    db = _KeyDB()
    validation = ApiKeyValidation(valid=False, message="refused", tested_at=None)
    fields = {"workspace_id": WS, "provider": "openai", "base_url": None, "provider_workspace_id": None,
              "key_fingerprint": None, "display_name": "My Openai Key"}
    encryption = SimpleNamespace(encrypt=lambda raw: f"enc::{raw}")
    return uak._store_checked_key(db, fields, "sk-placeholder-000000", encryption, validation, ctx)


def test_a_model_key_saved_by_a_person_records_who_and_when():
    row = _stored_key(_person())

    assert row.set_by == PERSON_PK and row.set_at is not None


def test_a_model_key_saved_with_no_person_behind_it_records_neither():
    row = _stored_key(_system())

    assert (row.set_at, row.set_by) == (None, None)


def test_a_model_key_is_answered_with_the_name_of_who_set_it():
    stamp = datetime(2026, 12, 1, tzinfo=timezone.utc)
    row = SimpleNamespace(id=1, provider="openai", display_name=None, encrypted_key="sk-placeholder-000000",
                          is_active=True, last_used_at=None, usage_count=0, created_at=stamp,
                          set_at=stamp, set_by=PERSON_PK)

    out = uak._row_to_out(row, SimpleNamespace(decrypt=lambda stored: stored), setters={PERSON_PK: PERSON})

    assert (out.set_at, out.set_by_name) == (stamp, PERSON)
    assert "sk-placeholder-000000" not in out.model_dump_json()
    unset = uak._row_to_out(SimpleNamespace(**{**vars(row), "set_at": None, "set_by": None}),
                            SimpleNamespace(decrypt=lambda stored: stored), setters={PERSON_PK: PERSON})
    assert (unset.set_at, unset.set_by_name) == (None, None)


def test_get_driver_is_the_registry_the_facts_read():
    """The facts name an account through the same registry connect validates against."""
    assert get_driver("telegram").account_of({"username": "@harbour_bot"}) == "@harbour_bot"
