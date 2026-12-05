"""PRD-293 US-112: the channel drivers are the one list of platforms.

``GET /api/channels/platforms`` lists exactly the platforms that have a
driver, each with the fields its driver declares; connecting validates
against those same fields; a stored channel whose platform has no driver is
still listed and can be deleted.

Fake sessions and drivers: no database, no Redis, no platform.
"""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import api.channels as channels_api  # noqa: E402
import channels.drivers as drivers  # noqa: E402
from channels import polling_status  # noqa: E402
from channels.drivers import ChannelDriver, ConnectivityMode, SendResult, VerifyResult  # noqa: E402

WS = "00000000-0000-0000-0000-0000000000aa"
CHANNEL = "11111111-2222-3333-4444-555555555555"
CTX = SimpleNamespace(workspace_id=WS)

DRIVEN = {"discord", "slack", "telegram", "webhook", "whatsapp"}
DRIVERLESS = ("teams", "google_chat", "signal", "imessage", "irc", "matrix", "line")


class _PagerDriver(ChannelDriver):
    """A driver that exists only in these tests, with its own declared fields."""

    display_name = "Pager"
    supported_modes = (ConnectivityMode.WEBHOOK,)
    required_config = (("api_key", "API Key", "pk-..."),)
    optional_config = (("room", "Room", "#ops"),)

    async def verify(self, *, workspace_id, config):
        return VerifyResult(ok=True, identity="pager")

    async def send(self, *, workspace_id, config, target, text):
        return SendResult(ok=True, latency_ms=0)


class _DB:
    """Records db.execute(text(...), params); fetchone/fetchall are scripted."""

    def __init__(self, row=None, rows=()):
        self.calls: list = []
        self._row, self._rows = row, list(rows)
        self.commits = 0

    def execute(self, clause, params=None):
        self.calls.append((" ".join(str(clause).split()), dict(params or {})))
        return SimpleNamespace(fetchone=lambda: self._row, fetchall=lambda: self._rows)

    def commit(self):
        self.commits += 1

    def rollback(self):
        pass


def _platforms():
    return channels_api.list_supported_platforms(ctx=CTX, db=_DB())


def _keys(fields):
    return [field["key"] for field in fields]


def test_the_platforms_answer_lists_exactly_the_platforms_with_a_driver():
    served = {entry["platform"] for entry in _platforms()}

    assert served == set(drivers.list_platforms()) == DRIVEN
    assert not served & set(DRIVERLESS)


def test_each_served_platform_carries_its_drivers_label_and_fields():
    for entry in _platforms():
        driver = drivers.get_driver(entry["platform"])
        assert entry["display_name"] == driver.display_name
        assert _keys(entry["required_config"]) == [key for key, _, _ in driver.required_config]
        assert _keys(entry["optional_config"]) == [key for key, _, _ in driver.optional_config]
        assert entry["default_mode"] in entry["modes"]


def test_the_webhook_url_channel_is_served_with_its_field():
    (webhook,) = [entry for entry in _platforms() if entry["platform"] == "webhook"]

    assert webhook["display_name"] == "Webhook URL"
    assert _keys(webhook["required_config"]) == ["webhook_url"]


def test_a_new_driver_is_served_and_validated_by_its_own_fields(monkeypatch):
    monkeypatch.setitem(drivers._REGISTRY, "pager", _PagerDriver)

    (pager,) = [entry for entry in _platforms() if entry["platform"] == "pager"]
    assert (_keys(pager["required_config"]), _keys(pager["optional_config"])) == (["api_key"], ["room"])

    with pytest.raises(ValueError, match="api_key"):
        channels_api._validate_connect_request(None, WS, "pager", {"room": "#ops"}, None)
    channels_api._validate_connect_request(None, WS, "pager", {"api_key": "pk-1"}, None)


def test_connect_refuses_a_field_the_driver_requires():
    with pytest.raises(ValueError, match="signing_secret"):
        channels_api._validate_connect_request(None, WS, "slack", {"bot_token": "xoxb-1"}, None)
    channels_api._validate_connect_request(
        None, WS, "slack", {"bot_token": "xoxb-1", "signing_secret": "s"}, None,
    )


@pytest.mark.parametrize("platform", DRIVERLESS)
def test_connect_refuses_a_platform_with_no_driver_and_saves_nothing(platform):
    db = _DB()

    with pytest.raises(ValueError, match="Platform must be one of"):
        asyncio.run(channels_api.connect_channel_for_workspace(db, WS, platform, {"any": "value"}))

    assert db.calls == [] and db.commits == 0


def _stored_row(platform):
    return SimpleNamespace(
        id=CHANNEL, platform=platform, status="inactive", mode="webhook", webhook_url=None,
        last_verified=None, last_error=None, metadata={}, config={}, default_agent_id=None,
        message_count=0, last_activity_at=None, created_at=None, last_test_at=None, last_test_ok=None,
        set_at=None, default_agent_name=None, set_by_name=None, first_of_platform=True,
    )


def test_a_stored_channel_of_a_removed_platform_is_still_listed(monkeypatch):
    monkeypatch.setattr(drivers, "list_platforms", lambda: [])
    monkeypatch.setattr(polling_status, "is_running", lambda connection_id: False)
    monkeypatch.setattr(channels_api, "may_see_webhook_address", lambda db, ctx: False)

    (channel,) = channels_api.list_channels(ctx=CTX, db=_DB(rows=[_stored_row("teams")]))

    assert (channel["id"], channel["platform"], channel["status"]) == (CHANNEL, "teams", "inactive")


def test_a_stored_channel_of_a_removed_platform_can_be_deleted(monkeypatch):
    applied = []

    async def _apply(channel_id):
        applied.append(channel_id)
        return False

    monkeypatch.setattr(channels_api, "apply_polling_change", _apply)
    db = _DB(row=SimpleNamespace(id=CHANNEL, platform="teams", mode="webhook", config={}))

    assert asyncio.run(channels_api.delete_channel(CHANNEL, ctx=CTX, db=db)) == {"status": "deleted"}

    assert db.calls[-1] == ("DELETE FROM channel_connections WHERE id = :id", {"id": CHANNEL})
    assert db.commits == 1 and applied == [CHANNEL]
