"""The workspace settings tools answer a fixed sentence when a read or a save fails, rolling the
session back, and the reporting preferences store only the keys a workspace has, each with a value
of the default's kind (a whole-object key set to null is refused too).

No database: a session stand-in either raises on every query or hands back one workspace.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from core.services.auto_reporting import DEFAULTS, update_auto_reporting_settings
from modules.tools.discovery.handlers_auto_reporting import (
    PREFS_READ_FAILED,
    PREFS_SAVE_FAILED,
    get_auto_reporting_prefs,
    update_auto_reporting_prefs,
)
from modules.tools.discovery.handlers_autonomy import (
    AUTONOMY_READ_FAILED,
    AUTONOMY_SAVE_FAILED,
    get_autonomy_level,
    set_autonomy_level,
)
from modules.tools.discovery.handlers_power import (
    POWER_MODE_READ_FAILED,
    POWER_MODE_SAVE_FAILED,
    get_power_mode,
    set_power_mode,
)

_DRIVER_TEXT = "connection to server at db-host failed"


class _Query:
    def __init__(self, row):
        self._row = row

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self._row


class _Session:
    def __init__(self, workspace=None, fail=False):
        self._workspace = workspace
        self._fail = fail
        self.flushes = 0
        self.committed = False
        self.rolled_back = False

    def query(self, *args, **kwargs):
        if self._fail:
            raise RuntimeError(_DRIVER_TEXT)
        return _Query(self._workspace)

    def flush(self):
        self.flushes += 1

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


class _Workspace:
    def __init__(self, settings):
        self.id = uuid.uuid4()
        self.settings = settings


@pytest.mark.parametrize("handler, sentence", [
    (get_power_mode, POWER_MODE_READ_FAILED),
    (get_autonomy_level, AUTONOMY_READ_FAILED),
    (get_auto_reporting_prefs, PREFS_READ_FAILED),
])
def test_a_failed_settings_read_answers_a_fixed_sentence(handler, sentence):
    db = _Session(fail=True)
    out = asyncio.run(handler(db, uuid.uuid4(), {}))
    assert out == {"success": False, "error": sentence}
    assert db.rolled_back is True


@pytest.mark.parametrize("handler, params, sentence", [
    (set_power_mode, {"power_mode": "max"}, POWER_MODE_SAVE_FAILED),
    (set_autonomy_level, {"level": "full"}, AUTONOMY_SAVE_FAILED),
    (update_auto_reporting_prefs, {"enabled": False}, PREFS_SAVE_FAILED),
])
def test_a_failed_settings_save_rolls_back_and_answers_a_fixed_sentence(handler, params, sentence):
    db = _Session(fail=True)
    out = asyncio.run(handler(db, uuid.uuid4(), params))
    assert out == {"success": False, "error": sentence}
    assert db.rolled_back is True and db.committed is False


@pytest.mark.parametrize("partial, problem", [
    ({"colour": "blue"}, "colour is not a reporting setting"),
    ({"enabled": "yes"}, "enabled must be true or false"),
    ({"primary_channel": 3}, "primary_channel must be text"),
    ({"quiet_hours": "22:00-08:00"}, "quiet_hours must be an object"),
    ({"quiet_hours": {"enabled": 1}}, "quiet_hours.enabled must be true or false"),
    ({"quiet_hours": {"window": "night"}}, "quiet_hours.window is not a reporting setting"),
    ({"routes": {"agent_error": ["telegram"]}}, "routes.agent_error must be text"),
    ({"routes": None}, "routes must be an object"),
])
def test_reporting_preferences_refuse_an_unknown_key_or_a_value_of_another_kind(partial, problem):
    ws = _Workspace({"branding": {"name": "X"}})
    db = _Session(ws)
    with pytest.raises(ValueError, match=f"^{problem}$"):
        update_auto_reporting_settings(db, ws.id, partial)
    assert ws.settings == {"branding": {"name": "X"}}
    assert db.flushes == 0


def test_reporting_preferences_store_known_keys_of_the_right_kind():
    ws = _Workspace({})
    db = _Session(ws)
    partial = {"enabled": False, "quiet_hours": {"enabled": True, "timezone": "Europe/Lisbon"},
               "routes": {"agent_error": "primary"}}

    merged = update_auto_reporting_settings(db, ws.id, partial)

    assert ws.settings["auto_reporting"] == partial
    assert merged["quiet_hours"]["start"] == DEFAULTS["quiet_hours"]["start"]
    assert merged["quiet_hours"]["timezone"] == "Europe/Lisbon"
    assert db.flushes == 1


def test_the_update_tool_refuses_an_unknown_preference_and_stores_nothing():
    ws = _Workspace({})
    db = _Session(ws)
    out = asyncio.run(update_auto_reporting_prefs(db, ws.id, {"colour": "blue", "_agent_id": 7}))
    assert out == {"success": False, "error": "colour is not a reporting setting"}
    assert ws.settings == {}
    assert db.committed is False
