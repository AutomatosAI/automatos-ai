"""A saved model key, channel, setting or push answer drops the held readiness check once it is
committed, so the mark in Settings goes on the person's next read.

A workspace's own save drops its own check and no other workspace's; a save for the whole install drops every
workspace's. Fake sessions and drivers: no database, no Redis, no platform, no provider.
"""
from __future__ import annotations

import asyncio
import inspect
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest
from fastapi import HTTPException

from api import channels as channels_api
from api import mobile_push, slack_connect, system_settings
from api import user_api_keys as keys_api
from channels import polling
from channels.drivers import ConnectivityMode, VerifyResult
from channels.slack_app.connections import SavedConnection
from core.llm import auto_model_sync
from core.llm.key_check import ApiKeyValidation
from modules.tools.discovery import handlers_channels, handlers_workspace
from services.push import consent
from services.readiness import service

WS, OTHER_WS = uuid.uuid4(), uuid.uuid4()
CHANNEL = str(uuid.uuid4())
STAMP = datetime(2026, 12, 5, tzinfo=timezone.utc)
CTX = NS(workspace_id=WS, auth_type="clerk", user=NS(system_role="admin"))
RAW_KEY = "placeholder-key"
WORKS = ApiKeyValidation(valid=True, message="ok", tested_at=STAMP)
CHANNEL_CONFIG = {"bot_token": "placeholder"}
NEW_TRUST = {"trigger_mode": "communication_only"}


def _hold(*workspace_ids) -> None:
    for workspace_id in workspace_ids:
        service.held.put(workspace_id, service.Checked(datetime.now(timezone.utc), ()))


def _is_held(workspace_id) -> bool:
    return service.held.get(workspace_id) is not None


class _Db:
    """A session that answers every read with ``row`` and notes, at each commit, whether the check was still held."""

    def __init__(self, row=None):
        self.row, self.held_at_commit = row, []

    def execute(self, *_args, **_kwargs):
        return NS(fetchone=lambda: self.row)

    def query(self, *_entities):
        return self

    def filter(self, *_criteria):
        return self

    def first(self):
        return self.row

    def all(self):
        return [self.row]

    def commit(self):
        self.held_at_commit.append(_is_held(WS))

    def add(self, _row):
        pass

    delete = refresh = add

    def rollback(self):
        pass


class _Driver:
    """A bot whose credentials work, on a platform that takes no webhook address from us."""

    required_config = (("bot_token", "Bot token", ""),)
    verified = VerifyResult(ok=True, identity="bot")

    def default_mode(self):
        return ConnectivityMode.POLLING

    def supports(self, _mode):
        return True

    async def verify(self, **_kwargs):
        return self.verified

    async def install_webhook(self, **_kwargs):
        _hold(WS)  # somebody opened Settings while the platform was asked
        return VerifyResult(ok=False, error="the address was refused")


@pytest.fixture(autouse=True)
def both_held(monkeypatch):
    monkeypatch.setattr(service, "held", service.HeldChecks(service.check_window()))
    _hold(WS, OTHER_WS)


@pytest.fixture(autouse=True)
def nothing_outside(monkeypatch):
    """No platform driver, polling worker, Slack, key store or audit row is reached."""
    async def _applied(_channel_id):
        return False

    async def _exchanged(_code):
        return NS()

    monkeypatch.setattr(channels_api, "get_driver", lambda _platform: _Driver)
    monkeypatch.setattr(channels_api, "apply_polling_change", _applied)
    monkeypatch.setattr(polling, "apply_polling_change", _applied)
    monkeypatch.setattr(slack_connect, "consume_state", lambda *_args: None)
    monkeypatch.setattr(slack_connect, "resolve_user_pk", lambda *_args: None)
    monkeypatch.setattr(slack_connect.oauth, "exchange_code", _exchanged)
    monkeypatch.setattr(slack_connect, "save_connection",
                        lambda db, *_args: db.commit() or SavedConnection(CHANNEL, "T1", "Team", False))
    encryption = NS(encrypt=lambda raw: raw, encrypt_dict=lambda _values: "sealed")
    monkeypatch.setattr(keys_api, "get_encryption_service", lambda: encryption)
    monkeypatch.setattr(keys_api, "_install_workspace", lambda: WS)
    monkeypatch.setattr(keys_api, "_audit_install_key", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(keys_api, "_store_install_key", lambda db, *_args: db.commit() or "created")
    monkeypatch.setattr(keys_api.install_credentials, "install_key_rows",
                        lambda _db, _slug, _ws: [NS(id=1, workspace_id=WS)])
    monkeypatch.setattr(consent, "set_push_consent",
                        lambda _db, agreed, _by: consent.ConsentState(agreed, True, STAMP.isoformat()))
    monkeypatch.setattr(mobile_push, "_record_push_decision", lambda *_args: None)


def _run(outcome):
    return asyncio.run(outcome) if inspect.iscoroutine(outcome) else outcome


# ── a workspace's own save ───────────────────────────────────────────────────


def _channel():
    return NS(id=CHANNEL, platform="telegram", mode="polling", config=CHANNEL_CONFIG, metadata={},
              settings={})  # the workspace's own, for the tool that changes one


def _save_key(db):
    fields = {"workspace_id": WS, "provider": "openai", "display_name": "Team key"}
    refused = ApiKeyValidation(valid=False, message="refused")
    return keys_api._store_checked_key(db, fields, RAW_KEY, keys_api.get_encryption_service(), refused, CTX)


def _test_key(db):
    key = keys_api._KeyUnderTest(row=NS(id=1), raw_key=RAW_KEY, provider="openai", base_url=None,
                                 provider_workspace_id=None, was_active=True)
    return keys_api._record_test(db, key, WORKS, WS)


def _add_to_slack(db):
    ctx = NS(workspace_id=WS, auth_type="clerk", user=NS(id="person"))
    callback = slack_connect.SlackCallback(code="placeholder", state="placeholder-state")
    return slack_connect.finish_slack_connect(callback, ctx=ctx, db=db)


def _connect(db, mode="polling"):
    return channels_api.connect_channel_for_workspace(db, str(WS), "telegram", CHANNEL_CONFIG, mode=mode)


WORKSPACE_SAVES = {
    "key-saved": _save_key,
    "key-tested": _test_key,
    "key-removed": lambda db: keys_api.delete_api_key(1, ctx=CTX, db=db),
    "channel-connected": _connect,
    "slack-added": _add_to_slack,
    "channel-changed": lambda db: channels_api.update_channel(CHANNEL, NEW_TRUST, ctx=CTX, db=db),
    "channel-removed": lambda db: channels_api.delete_channel(CHANNEL, ctx=CTX, db=db),
    "channel-tested": lambda db: channels_api.test_channel(CHANNEL, ctx=CTX, db=db),
    "channel-started": lambda db: channels_api.start_channel(CHANNEL, ctx=CTX, db=db),
    "channel-stopped": lambda db: channels_api.stop_channel(CHANNEL, ctx=CTX, db=db),
    "tool-changes-channel": lambda db: handlers_channels.configure_channel(
        db, WS, {"channel_id": CHANNEL, "config": NEW_TRUST}),
    "tool-starts-channel": lambda db: handlers_channels.start_channel(db, WS, {"channel_id": CHANNEL}),
    "tool-stops-channel": lambda db: handlers_channels.stop_channel(db, WS, {"channel_id": CHANNEL}),
    "tool-changes-workspace-setting": lambda db: handlers_workspace.update_workspace_settings(
        db, WS, {"key": "default_notification_channel", "value": "telegram"}),
}


@pytest.mark.parametrize("save", WORKSPACE_SAVES.values(), ids=WORKSPACE_SAVES)
def test_a_workspaces_save_drops_its_own_check_once_it_is_committed(save):
    db = _Db(_channel())

    _run(save(db))

    assert db.held_at_commit and all(db.held_at_commit), "dropped before the save was committed"
    assert not _is_held(WS) and _is_held(OTHER_WS)


def test_a_channel_whose_credentials_are_refused_drops_the_check_too(monkeypatch):
    monkeypatch.setattr(_Driver, "verified", VerifyResult(ok=False, error="refused"))

    assert _run(_connect(_Db(_channel())))["status"] == "error"

    assert not _is_held(WS)


def test_a_webhook_that_could_not_be_set_drops_the_check_made_meanwhile(monkeypatch):
    monkeypatch.setattr(channels_api, "_webhook_url_for", lambda _db, _ws: "https://example.test/hook")

    _run(_connect(_Db(_channel()), mode="webhook"))

    assert not _is_held(WS)


# ── a save for the whole install ─────────────────────────────────────────────


def _setting(key="temperature", value="0.5", default="0.7"):
    return NS(id=7, category="orchestrator_llm", key=key, value=value, default_value=default, description=None,
              is_sensitive=False, value_type="string", is_required=False, validation_rules=None, created_at=STAMP,
              updated_at=STAMP, created_by="system", set_at=STAMP, set_by=None)


def _change_setting(db, value="0.2"):
    updates = [system_settings.BulkUpdateItem(id=7, value=value)]
    return system_settings.bulk_update_settings(request=None, updates=updates, db=db, ctx=CTX)


def _change_setting_by_tool(db, key="temperature", value="0.2"):
    change = {"category": "orchestrator_llm", "key": key, "value": value}
    return _run(handlers_workspace.update_system_setting(db, WS, change))


INSTALL_SAVES = {
    "setting-changed": _change_setting,
    "tool-changes-setting": _change_setting_by_tool,
    "settings-reset": lambda db: system_settings.reset_settings_to_defaults(
        category="orchestrator_llm", db=db, ctx=CTX),
    "key-saved": lambda db: keys_api.set_platform_key(
        keys_api.PlatformKeyCreate(provider="openai", api_key=RAW_KEY), NS(client=None), ctx=CTX, db=db),
    "key-removed": lambda db: keys_api.remove_platform_key("openai", NS(client=None), ctx=CTX, db=db),
    "push-answered": lambda db: mobile_push.put_push_consent(
        mobile_push.PushConsentRequest(agreed=True), NS(), ctx=CTX, _fresh=CTX, db=db),
}


@pytest.mark.parametrize("save", INSTALL_SAVES.values(), ids=INSTALL_SAVES)
def test_an_install_wide_save_drops_every_workspaces_check_once_it_is_committed(save):
    db = _Db(_setting())

    save(db)

    assert db.held_at_commit == [True]
    assert not _is_held(WS) and not _is_held(OTHER_WS)


@pytest.fixture
def the_move_fails(monkeypatch):
    def _fails(_db):
        _hold(WS)  # somebody opened Settings while the new model was saved
        raise RuntimeError("the rows could not be moved")

    monkeypatch.setattr(auto_model_sync, "restamp_inheriting_auto_agents", _fails)


def test_settings_put_back_after_a_failed_move_drop_the_check_made_meanwhile(the_move_fails):
    model = _setting("model", "claude-haiku-5-5", "claude-haiku-5-5")

    with pytest.raises(HTTPException):
        _change_setting(_Db(model), "claude-sonnet-5-5")

    assert model.value == "claude-haiku-5-5" and not _is_held(WS)


def test_a_setting_the_tool_puts_back_after_a_failed_move_drops_the_check_made_meanwhile(the_move_fails):
    model = _setting("model", "claude-haiku-5-5", "claude-haiku-5-5")

    answer = _change_setting_by_tool(_Db(model), "model", "claude-sonnet-5-5")

    assert answer["success"] is False
    assert model.value == "claude-haiku-5-5" and not _is_held(WS)
