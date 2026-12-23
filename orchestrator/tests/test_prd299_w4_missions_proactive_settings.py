"""PRD-299 wave 4 (missions-b): platform_get_autonomy_level gives Auto's proactive check-in settings too.

Through POST /api/v1/mcp, with real keys, on a workspace that switched its check-ins on:

- a key holding settings:read reads ``data.proactive`` beside the dial: ``enabled``, ``caps``, ``platform_caps`` and
  ``effective_mode``, and nothing else of the workspace's settings; it is what GET /api/proactive/settings answers;
- a key without settings:read is refused.

Settings that cannot be read answer ``proactive`` as None with one fixed sentence, and the dial is still read.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_autonomy import PROACTIVE_UNREAD, get_autonomy_level
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_missions import set_workspace_settings

READ = "platform_get_autonomy_level"
SETTINGS = ("mcp:connect", "settings:read")
TABLES = ("tool_execution_logs", "sdk_api_keys")
STORED = {"proactive": {"enabled": True}, "autonomy": {"level": "standard"}, "approval_policy": {"policy": "always"}}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def floor(new_session, monkeypatch):
    ws = make_workspace(new_session, "prd299-w4-proactive")
    set_workspace_settings(new_session, ws, STORED)
    yield NS(ws=ws, client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)


def _call(floor, scopes):
    key = mint_server_key(floor.new_session, floor.ws, scopes)["key"]
    return call_tool(floor.client, key, "run_action", {"action": READ, "params": {}})


def test_a_key_reads_the_check_in_settings_beside_the_dial(floor):
    reply = _call(floor, SETTINGS)
    assert reply["isError"] is False, tool_text(reply)
    data = tool_json(reply)["data"]
    assert data["level"] == "standard"
    assert set(data["proactive"]) == {"enabled", "caps", "platform_caps", "effective_mode"}
    assert data["proactive"]["enabled"] is True and isinstance(data["proactive"]["caps"], dict)
    assert "approval_policy" not in tool_text(reply)


def test_the_check_in_settings_are_what_the_rest_route_answers(floor):
    from api.proactive import get_settings

    data = tool_json(_call(floor, SETTINGS))["data"]
    s = floor.new_session()
    try:
        assert get_settings(None, NS(workspace_id=UUID(floor.ws)), s) == data["proactive"]
    finally:
        s.close()


def test_a_key_without_settings_read_is_refused(floor):
    reply = _call(floor, ("mcp:connect", "agents:read"))
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)


def test_settings_that_cannot_be_read_answer_one_sentence_and_the_dial_still_reads(floor, monkeypatch):
    from services.proactive import settings as proactive

    def wrong(db, workspace_id):
        raise proactive.CapsWrong("caps at 10.0.0.9 are wrong")

    monkeypatch.setattr(proactive, "read_workspace", wrong)
    s = floor.new_session()
    try:
        answer = asyncio.run(get_autonomy_level(s, UUID(floor.ws), {}))
    finally:
        s.close()
    data = answer["data"]
    assert (data["proactive"], data["proactive_note"], data["level"]) == (None, PROACTIVE_UNREAD, "standard")
    assert "10.0.0.9" not in str(answer)
