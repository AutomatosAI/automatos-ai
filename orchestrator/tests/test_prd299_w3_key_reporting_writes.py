"""PRD-299 wave 3 (settings): a server key holding settings:write asks to change the workspace's reporting setting.

platform_update_auto_reporting_prefs asks for confirmation, so a key's call waits for a person. Through
POST /api/v1/mcp, with real keys:

- a change of what is left to a key (the quiet hours, the digest's frequency and time) answers
  ``waiting_on_a_person``, makes one approval and changes nothing;
- where the owner is reached is never a key's: the top-level switch, the primary and fallback channels and the
  routes are each refused by name, and nobody is asked;
- a name or a value outside the documented shape is refused by its name, and nobody is asked;
- a key without settings:write is refused.

The handler itself, entered on a server key's turn as the granted run enters it, changes only what the call names,
answers with the setting in its documented shape, holds the rule again, and changes no other workspace. Off a key's
turn the handler is as it was.
"""
from __future__ import annotations

import asyncio
import json
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.auto_reporting_key_writes import (
    NOTHING_TO_CHANGE,
    NOT_A_NAME,
    NOT_A_VALUE,
    OWNERS,
    OWNERS_NAMES,
    WHAT,
    refusal,
)
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

WRITER = ("mcp:connect", "settings:read", "settings:write")
UPDATE = "platform_update_auto_reporting_prefs"
TABLES = ("approval_grants", "tool_execution_logs", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
STORED = {"enabled": True, "primary_channel": "slack", "fallback_channel": "in_app",
          "routes": {"agent_error": "primary"}, "digest_frequency": "immediate", "kept_aside": "a name of its own"}
QUIET = {"enabled": True, "start": "22:00", "end": "07:00", "timezone": "Europe/Lisbon"}
A_KEY = "sdk:00000000-0000-4000-8000-000000000299"
OWNERS_CALLS = {"enabled": False, "primary_channel": "webhook", "fallback_channel": "webhook",
                "routes": {"approval_pending": "silent"}}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _store(new_session, ws):
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps({"auto_reporting": STORED}), "w": ws})
    s.commit()
    s.close()


@pytest.fixture
def office(new_session, monkeypatch):
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-reporting"), make_workspace(new_session, "prd299-reporting-other")
    for each in (ws, other):
        _store(new_session, each)
    key = mint_server_key(new_session, ws, WRITER)
    yield {"ws": ws, "other": other, "key": key["key"], "client": route_client(monkeypatch), "new_session": new_session}
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _stored(office, ws=None):
    s = office["new_session"]()
    try:
        row = s.execute(text("SELECT settings FROM workspaces WHERE id = CAST(:w AS uuid)"),
                        {"w": ws or office["ws"]}).scalar()
    finally:
        s.close()
    return (row or {}).get("auto_reporting")


def _grants(office):
    s = office["new_session"]()
    try:
        return s.execute(text(GRANTS), {"w": office["ws"]}).scalar()
    finally:
        s.close()


def _run(office, params, key=None):
    return call_tool(office["client"], key or office["key"], "run_action", {"action": UPDATE, "params": params})


def _refused(office, params):
    reply = _run(office, params)
    assert reply["isError"] is True, tool_text(reply)
    assert _grants(office) == 0 and _stored(office) == STORED
    return tool_text(reply)


def _on_the_keys_turn(office, params):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.handlers_auto_reporting import update_auto_reporting_prefs

    s = office["new_session"]()
    try:
        with turn_surface(SERVER_KEY, WRITER, key=A_KEY):
            return asyncio.run(update_auto_reporting_prefs(s, UUID(office["ws"]), params))
    finally:
        s.close()


def test_a_keys_change_of_quiet_hours_and_digest_waits_for_a_person_and_changes_nothing(office):
    reply = _run(office, {"quiet_hours": QUIET, "digest_frequency": "daily", "digest_time": "08:30"})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", UPDATE)
    assert _grants(office) == 1 and _stored(office) == STORED


@pytest.mark.parametrize("name", sorted(OWNERS_CALLS))
def test_where_the_owner_is_reached_is_refused_by_name_and_nobody_is_asked(office, name):
    said = _refused(office, {name: OWNERS_CALLS[name], "digest_frequency": "daily"})
    assert said == OWNERS.format(name=name, why=OWNERS_NAMES[name])


@pytest.mark.parametrize(("params", "said"), [
    ({"quiet_hours": {**QUIET, "colour": "red"}}, NOT_A_NAME.format(name="quiet_hours.colour")),
    ({"quiet_hours": {"start": "25:00"}}, NOT_A_VALUE.format(name="quiet_hours.start", what=WHAT["quiet_hours.start"])),
    ({"quiet_hours": {"timezone": "Mars/Olympus"}},
     NOT_A_VALUE.format(name="quiet_hours.timezone", what=WHAT["quiet_hours.timezone"])),
    ({"quiet_hours": "always"}, NOT_A_VALUE.format(name="quiet_hours", what=WHAT["quiet_hours"])),
    ({"digest_frequency": "hourly"}, NOT_A_VALUE.format(name="digest_frequency", what=WHAT["digest_frequency"])),
    ({"digest_time": "9am"}, NOT_A_VALUE.format(name="digest_time", what=WHAT["digest_time"])),
    ({}, NOTHING_TO_CHANGE),
], ids=["unknown-inner-name", "bad-start", "unknown-zone", "not-an-object", "bad-frequency", "bad-time", "nothing"])
def test_a_name_or_value_outside_the_documented_shape_is_refused_by_name_and_nobody_is_asked(office, params, said):
    assert _refused(office, params) == said


def test_a_name_the_setting_does_not_hold_is_refused_by_name():
    from core.security.surface import SERVER_KEY, turn_surface

    with turn_surface(SERVER_KEY, WRITER, key=A_KEY):
        assert refusal({"volume": 11}) == {"success": False, "error": NOT_A_NAME.format(name="volume")}
        assert refusal({"_agent_id": 4, "digest_time": "09:00"}) is None  # the executor's own names are left out


def test_a_key_without_settings_write_is_refused(office):
    key = mint_server_key(office["new_session"], office["ws"], ("mcp:connect", "settings:read"))["key"]
    reply = _run(office, {"digest_frequency": "daily"}, key=key)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert _grants(office) == 0 and _stored(office) == STORED


def test_granted_the_change_sets_only_what_it_names_and_answers_in_the_documented_shape(office):
    out = _on_the_keys_turn(office, {"quiet_hours": QUIET, "digest_frequency": "weekly"})
    assert out["success"] is True, out
    assert _stored(office) == {**STORED, "quiet_hours": QUIET, "digest_frequency": "weekly"}
    assert out["data"]["quiet_hours"] == QUIET and out["data"]["primary_channel"] == "slack"
    assert "kept_aside" not in out["data"]
    assert _stored(office, office["other"]) == STORED


def test_granted_the_rule_holds_again_and_nothing_changes(office):
    out = _on_the_keys_turn(office, {"primary_channel": "webhook"})
    assert out == {"success": False, "error": OWNERS.format(name="primary_channel",
                                                            why=OWNERS_NAMES["primary_channel"])}
    assert _stored(office) == STORED


def test_off_a_keys_turn_the_handler_is_as_it_was(office):
    from modules.tools.discovery.handlers_auto_reporting import update_auto_reporting_prefs

    s = office["new_session"]()
    try:
        out = asyncio.run(update_auto_reporting_prefs(s, UUID(office["ws"]), {"primary_channel": "webhook"}))
    finally:
        s.close()
    assert out["success"] is True and out["data"]["kept_aside"] == "a name of its own"
    assert _stored(office)["primary_channel"] == "webhook"
