"""PRD-299 US-301 (settings, configuration, discovery, workspace): what a server key reads of its workspace.

Through POST /api/v1/mcp, with real keys, real handlers and the real database, beside a second workspace:

- settings:read: platform_get_autonomy_level answers the workspace's dial; platform_get_auto_reporting_prefs
  answers the setting's documented shape alone (core/services/auto_reporting.py), never a name stored beside
  it, and each channel, frequency, time and time zone only when it is a value the platform documents (else
  None), while every other caller reads the setting as before;
- configuration:read: platform_get_power_mode answers the workspace's power mode;
- discovery:read: platform_list_llms answers the models the workspace can call and never a key's stored value;
  platform_list_datasources counts only the documents a key can read (services/document_key_access.py) and
  names no connected database, while every other caller counts and lists as before;
- workspace:read: platform_list_workspace_plugins and platform_list_workspace_skills answer what the workspace
  enabled; platform_get_workspace_info counts only the documents a key can read, as before for any other caller;
- a key without each scope is listed none of its actions and is refused each.

The seeding follows tests/test_prd299_w1_key_reads_documents.py (documents), the PRD-256 tests (plugins,
skills) and tests/test_f155_a_widget_turns_prompt_carries_only_what_its_key_may_read.py (a connected
database). The other caller's side calls the handler itself, on a turn with no mark. Nothing is stood in for.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import call_tool, list_tools, make_workspace, mint_server_key, route_client, tool_text
from tests.helpers_prd299_w3_workspace import (
    ADDRESS,
    DATABASE_NAME,
    NOTE,
    OTHER_NAME,
    STORED_KEY,
    THEIR_PLUGIN,
    THEIR_SKILL,
    WORKSPACE_NAME,
    called,
    drop_all,
    seed_workspace,
    store_reporting,
)

SCOPES = ("mcp:connect", "settings:read", "configuration:read", "discovery:read", "workspace:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
OFFERED_BY_SCOPE = {
    "settings:read": {"platform_get_autonomy_level": {}, "platform_get_auto_reporting_prefs": {}},
    "configuration:read": {"platform_get_power_mode": {}},
    "discovery:read": {"platform_list_llms": {}, "platform_list_datasources": {"type": "all"}},
    "workspace:read": {"platform_get_workspace_info": {}, "platform_list_workspace_plugins": {},
                       "platform_list_workspace_skills": {}},
}
KEYS_PREFS = {
    "enabled": True, "primary_channel": "slack", "fallback_channel": "in_app", "digest_frequency": "daily",
    "quiet_hours": {"enabled": True, "start": "21:00", "end": "07:00", "timezone": "Europe/Lisbon"},
    "routes": {"approval_pending": "telegram"},
}
# Values the platform does not document, each where the reporting setting's shape names a single value.
UNDOCUMENTED_PREFS = {
    "enabled": NOTE, "primary_channel": ADDRESS, "fallback_channel": NOTE, "digest_frequency": "hourly",
    "digest_time": NOTE, "quiet_hours": {"enabled": "after-hours", "start": "25:00", "end": "9pm",
                                         "timezone": "Kitchen/Pass"},
}
KEYS_UNDOCUMENTED_PREFS = {
    "enabled": None, "primary_channel": None, "fallback_channel": None, "digest_frequency": None,
    "digest_time": None, "quiet_hours": {"enabled": None, "start": None, "end": None, "timezone": None}, "routes": {},
}
KEYS_DOCUMENTS = {"total_files": 1, "total_chunks": 2, "by_type": [{"type": "md", "count": 1, "size_bytes": 100}]}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def place(new_session, monkeypatch):
    ws, other = make_workspace(new_session, WORKSPACE_NAME), make_workspace(new_session, OTHER_NAME)
    plugins = [seed_workspace(new_session, ws, mine=True), seed_workspace(new_session, other, mine=False)]
    key = mint_server_key(new_session, ws, SCOPES)
    yield NS(ws=ws, other=other, key=key["key"], client=route_client(monkeypatch))
    drop_all(new_session, (ws, other), plugins)


def _call(place, name, arguments=None):
    return called(call_tool(place.client, place.key, name, arguments))


def _run(place, name, params=None):
    return _call(place, "run_action", {"action": name, "params": params or {}})


def _as_any_other_caller(new_session, ws, handler, params=None):
    """``handler``'s answer for ``ws`` on a turn with no mark (an agent's, a person's)."""
    s = new_session()
    try:
        return asyncio.run(handler(s, uuid.UUID(ws), params or {}))
    finally:
        s.close()


def test_a_key_is_listed_each_action_its_scopes_open(place):
    listed = {tool["name"] for tool in list_tools(place.client, place.key, list_all=True)}
    for scope, actions in OFFERED_BY_SCOPE.items():
        assert set(actions) <= listed, scope


def test_a_key_reads_its_own_workspaces_autonomy_level_and_power_mode(place):
    for autonomy in (_call(place, "platform_get_autonomy_level"), _run(place, "platform_get_autonomy_level")):
        assert autonomy["data"]["level"] == "full" and autonomy["data"]["meaning"]
    for power in (_call(place, "platform_get_power_mode"), _run(place, "platform_get_power_mode")):
        assert (power["power_mode"], power["source"]) == ("max", "workspace_setting")
        assert power["valid_modes"] == ["light", "standard", "max"]


def test_a_key_reads_the_reporting_settings_documented_shape_alone(place):
    for prefs in (_call(place, "platform_get_auto_reporting_prefs"), _run(place, "platform_get_auto_reporting_prefs")):
        assert prefs["data"] == KEYS_PREFS
        assert ADDRESS not in json.dumps(prefs) and NOTE not in json.dumps(prefs)


def test_any_other_caller_reads_the_reporting_setting_as_stored(new_session, place):
    from modules.tools.discovery.handlers_auto_reporting import get_auto_reporting_prefs

    prefs = _as_any_other_caller(new_session, place.ws, get_auto_reporting_prefs)["data"]
    assert prefs["webhook_url"] == ADDRESS and prefs["quiet_hours"]["note"] == NOTE
    assert prefs["routes"] == {"approval_pending": "telegram", "task_failed": ADDRESS, "mission_done": {"to": ADDRESS}}
    assert prefs["digest_time"] == {"at": "09:00", "to": ADDRESS} and prefs["primary_channel"] == "slack"


def test_a_key_reads_a_reporting_value_the_platform_does_not_document_as_none(new_session, place):
    store_reporting(new_session, place.ws, UNDOCUMENTED_PREFS)
    for prefs in (_call(place, "platform_get_auto_reporting_prefs"), _run(place, "platform_get_auto_reporting_prefs")):
        assert prefs["data"] == KEYS_UNDOCUMENTED_PREFS
        for stored in (ADDRESS, NOTE, "hourly", "after-hours", "25:00", "9pm", "Kitchen/Pass"):
            assert stored not in json.dumps(prefs), stored


def test_a_key_reads_every_documented_reporting_value_as_stored(new_session, place):
    stored = {"primary_channel": "webhook", "fallback_channel": None, "digest_frequency": "weekly",
              "digest_time": "23:59", "quiet_hours": {"enabled": False, "start": "00:00", "end": "06:30",
                                                       "timezone": "America/Sao_Paulo"}}
    store_reporting(new_session, place.ws, stored)
    prefs = _call(place, "platform_get_auto_reporting_prefs")["data"]
    assert prefs == {"enabled": True, **stored, "routes": {}}


def test_any_other_caller_reads_an_undocumented_reporting_value_as_stored(new_session, place):
    from modules.tools.discovery.handlers_auto_reporting import get_auto_reporting_prefs

    store_reporting(new_session, place.ws, UNDOCUMENTED_PREFS)
    prefs = _as_any_other_caller(new_session, place.ws, get_auto_reporting_prefs)["data"]
    assert {name: prefs[name] for name in UNDOCUMENTED_PREFS} == UNDOCUMENTED_PREFS


def test_a_key_lists_the_models_and_never_a_stored_key(place):
    for listed in (_call(place, "platform_list_llms"), _run(place, "platform_list_llms", {"what_a_key_would_add": True})):
        assert {"models", "count", "total", "limit", "chosen_for", "limited", "locked"} <= set(listed)
        assert listed["count"] == len(listed["models"])
        assert STORED_KEY not in json.dumps(listed) and "encrypted_key" not in json.dumps(listed)


def test_a_keys_data_sources_count_what_it_reads_and_name_no_database(place):
    for sources in (_call(place, "platform_list_datasources"), _run(place, "platform_list_datasources", {"type": "all"})):
        assert sources["documents"] == KEYS_DOCUMENTS and "databases" not in sources
        assert DATABASE_NAME not in json.dumps(sources)
    only_databases = _run(place, "platform_list_datasources", {"type": "databases"})
    assert "databases" not in only_databases and "documents" not in only_databases
    assert _run(place, "platform_list_datasources", {"type": "documents"})["documents"] == KEYS_DOCUMENTS


def test_any_other_caller_counts_every_document_and_lists_the_databases(new_session, place):
    from modules.tools.discovery.handlers_tools_llms import list_datasources

    sources = _as_any_other_caller(new_session, place.ws, list_datasources)
    documents = sources["documents"]
    assert (documents["total_files"], documents["total_chunks"]) == (3, 16)
    by_type = {row["type"]: (row["count"], row["size_bytes"]) for row in documents["by_type"]}
    assert by_type == {"md": (2, 1100), "pdf": (1, 5000)}
    assert [row["name"] for row in sources["databases"]] == [DATABASE_NAME]


def test_a_key_reads_its_own_workspace_counting_only_the_documents_it_reads(place):
    for info in (_call(place, "platform_get_workspace_info"), _run(place, "platform_get_workspace_info")):
        workspace = info["workspace"]
        assert (workspace["id"], workspace["name"]) == (place.ws, WORKSPACE_NAME)
        assert (workspace["agent_count"], workspace["document_count"]) == (1, 1)
        assert OTHER_NAME not in json.dumps(info)


def test_any_other_caller_counts_every_document_of_the_workspace(new_session, place):
    from modules.tools.discovery.handlers_workspace import get_workspace_info

    workspace = _as_any_other_caller(new_session, place.ws, get_workspace_info)["workspace"]
    assert (workspace["agent_count"], workspace["document_count"]) == (1, 3)


def test_a_key_lists_its_own_workspaces_plugins_and_skills_only(place):
    for plugins in (_call(place, "platform_list_workspace_plugins"), _run(place, "platform_list_workspace_plugins")):
        assert plugins["count"] == 1 and plugins["plugins"][0]["name"].startswith("Kitchen orders")
        assert THEIR_PLUGIN not in json.dumps(plugins)
    for skills in (_call(place, "platform_list_workspace_skills"), _run(place, "platform_list_workspace_skills")):
        assert skills["count"] == 1 and skills["skills"][0]["name"].startswith("menu-writer")
        assert THEIR_SKILL not in json.dumps(skills)


def test_a_key_without_each_scope_is_listed_none_of_its_actions_and_refused_each(new_session, place):
    board = mint_server_key(new_session, place.ws, BOARD_ONLY)["key"]
    listed = {tool["name"] for tool in list_tools(place.client, board, list_all=True)}
    for actions in OFFERED_BY_SCOPE.values():
        assert listed.isdisjoint(actions)
        for name, params in actions.items():
            for reply in (call_tool(place.client, board, name, params),
                          call_tool(place.client, board, "run_action", {"action": name, "params": params})):
                assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name


def test_each_scope_opens_its_own_actions_and_nothing_of_anothers(new_session, place):
    for scope, actions in OFFERED_BY_SCOPE.items():
        one = mint_server_key(new_session, place.ws, ("mcp:connect", scope))["key"]
        listed = {tool["name"] for tool in list_tools(place.client, one, list_all=True)}
        others = {name for other, names in OFFERED_BY_SCOPE.items() if other != scope for name in names}
        assert set(actions) <= listed and listed.isdisjoint(others), scope
        for name, params in actions.items():
            assert call_tool(place.client, one, name, params)["isError"] is False, name

