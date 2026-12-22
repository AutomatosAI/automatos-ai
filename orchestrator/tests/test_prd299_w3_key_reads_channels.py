"""PRD-299 US-301 (channels, shopify): a server key reads its workspace's channels and its catalog sync's state.

Through POST /api/v1/mcp, with real keys, the real handlers and the real database:

- channels:read: platform_list_channels lists the workspace's own channels as Auto's tool does, each with its
  platform, state, mode, times and counts; never a channel's settings, its inbound address or a credential. A
  channel's stored error is ``LAST_CHECK_FAILED`` to a key; Auto reads the stored error (credential and address
  paths taken out). A read that fails answers every caller the handler's fixed sentence (``CHANNELS_NOT_READ``);
- shopify:read: platform_shopify_sync_status gives a key the last sync's state, counts and times only; a failed
  sync's stored text is replaced by ``SYNC_FAILED``. Auto, and a widget's turn, read the stored block as before;
- the shopify category is shown only to a workspace that connected a store: a key in a workspace with none is
  not listed the action;
- a key without the scope is listed neither action and is refused each, in the gate's words.

The patterns are tests/test_prd299_w1_key_reads_tasks.py and tests/test_prd299_w1_key_reads_agents.py.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.channels_key_view import LAST_CHECK_FAILED
from modules.tools.discovery.handlers_channels import CHANNELS_NOT_READ
from modules.tools.discovery.shopify_key_view import STATUS_UNAVAILABLE, SYNC_FAILED, failure_as_seen
from tests.helpers_prd299 import (
    call_tool,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)
from tests.helpers_prd299_w3_catalogue import set_settings, sweep

CHANNELS = ("mcp:connect", "channels:read")
SHOPIFY = ("mcp:connect", "shopify:read")
BOARD = ("mcp:connect", "tasks:read")
TABLES = ("tool_execution_logs", "channel_connections", "sdk_api_keys")
BOT_TOKEN = "55501234:placeholder-for-the-kiosk-bot"
INBOUND_PATH = "inbound-kiosk-path-0042"
INBOUND = f"https://hooks.example.test/{INBOUND_PATH}"
ROW_KEYS = {"id", "platform", "status", "mode", "last_verified", "last_error", "default_agent_id", "message_count",
            "last_activity_at", "created_at"}
STORE = "kiosk-test.myshopify.com"
BULK_ID = "gid://shopify/BulkOperation/777"
STORED_ERROR = f"Bulk Op failed at https://{STORE}/admin/api/graphql.json for {BULK_ID}"
SYNC_DONE = {"status": "complete", "bulk_operation_id": BULK_ID, "object_count": 120, "file_size": 40960,
             "node_count": 64, "edge_count": 210, "community_count": 7, "fbt_edges_preserved": 12,
             "fbt_integrity": {"reported": 12, "present": 12, "drift": 0, "ok": True},
             "duration_seconds": 18.5, "completed_at": 1765400000.5}
SYNC_FAILED_BLOCK = {"status": "error", "error": STORED_ERROR, "errored_at": 1765400100.25}
KEY_SYNC_FIELDS = {"status", "object_count", "node_count", "edge_count", "community_count", "fbt_edges_preserved",
                   "fbt_integrity", "started_at", "completed_at", "errored_at", "duration_seconds", "error"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Manager:
    """Stands in for the channel manager: which channels the polling worker runs, or a read that fails."""

    def __init__(self, failure=None):
        self.failure = failure

    def is_running(self, connection_id):
        if self.failure:
            raise RuntimeError(self.failure)
        return False


def _channel(s, ws, platform, status, last_error=None):
    channel_id = str(uuid.uuid4())
    s.execute(text(
        "INSERT INTO channel_connections (id, workspace_id, platform, config, status, mode, metadata, webhook_url, "
        "last_error, message_count, last_activity_at, created_at) VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), "
        ":p, CAST(:c AS json), :s, 'webhook', CAST(:m AS json), :url, :e, 3, :last, :created)"),
        {"id": channel_id, "ws": ws, "p": platform, "c": json.dumps({"bot_token": BOT_TOKEN}), "s": status,
         "m": json.dumps({"inbound": INBOUND}), "url": INBOUND, "e": last_error,
         "last": datetime(2026, 12, 5, 14, 2), "created": datetime(2026, 9, 3, 10, 0)})
    return channel_id


@pytest.fixture
def desk(new_session, monkeypatch):
    import channels.manager as manager

    monkeypatch.setattr(manager, "get_channel_manager", lambda: _Manager())
    ws, other = make_workspace(new_session, "prd299-channels"), make_workspace(new_session, "prd299-channels-other")
    store, failed, bare = (make_workspace(new_session, f"prd299-shopify-{name}") for name in ("done", "failed", "bare"))
    s = new_session()
    ids = {"own": _channel(s, ws, "telegram", "error",
                           last_error=f"getMe refused at https://api.telegram.org/bot{BOT_TOKEN}/getMe"),
           "theirs": _channel(s, other, "slack", "active")}
    s.commit()
    s.close()
    set_settings(new_session, store, {"shopify_domain": STORE, "product_sync": SYNC_DONE})
    set_settings(new_session, failed, {"shopify_domain": STORE, "product_sync": SYNC_FAILED_BLOCK})
    keys = {"channels": mint_server_key(new_session, ws, CHANNELS)["key"],
            "board": mint_server_key(new_session, ws, BOARD)["key"],
            "store": mint_server_key(new_session, store, SHOPIFY)["key"],
            "store_board": mint_server_key(new_session, store, BOARD)["key"],
            "failed": mint_server_key(new_session, failed, SHOPIFY)["key"],
            "bare": mint_server_key(new_session, bare, SHOPIFY)["key"]}
    yield SimpleNamespace(ws=ws, store=store, failed=failed, ids=ids, keys=keys, new_session=new_session,
                          client=route_client(monkeypatch))
    sweep(new_session, (ws, other, store, failed, bare), TABLES)


def _call(desk, key, name, arguments=None):
    reply = call_tool(desk.client, desk.keys[key], name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def test_a_key_lists_its_own_channels_with_no_setting_address_or_credential(desk):
    listed = {tool["name"] for tool in list_tools(desk.client, desk.keys["channels"], list_all=True)}
    assert "platform_list_channels" in listed
    answer = _call(desk, "channels", "platform_list_channels")
    (row,) = answer["channels"]
    assert answer["count"] == 1 and set(row) == ROW_KEYS
    assert (row["id"], row["platform"], row["status"], row["mode"], row["message_count"]) == (
        desk.ids["own"], "telegram", "error", "webhook", 3)
    assert row["last_error"] == LAST_CHECK_FAILED
    said = tool_text(call_tool(desk.client, desk.keys["channels"], "platform_list_channels"))
    for hidden in (BOT_TOKEN, INBOUND_PATH, "bot_token", desk.ids["theirs"]):
        assert hidden not in said


def test_a_failed_channel_read_answers_a_key_one_fixed_sentence(desk, monkeypatch):
    import channels.manager as manager

    monkeypatch.setattr(manager, "get_channel_manager",
                        lambda: _Manager(failure=f"psycopg could not reach the server for {BOT_TOKEN}"))
    reply = call_tool(desk.client, desk.keys["channels"], "run_action",
                      {"action": "platform_list_channels", "params": {}})
    assert (reply["isError"], tool_text(reply)) == (True, CHANNELS_NOT_READ)
    assert BOT_TOKEN not in tool_text(reply)


def _auto_lists_channels(desk):
    """Auto's read of the channels: the handler as the executor calls it, on no key's turn."""
    from modules.tools.discovery import handlers_channels

    s = desk.new_session()
    try:
        return asyncio.run(handlers_channels.list_channels(s, UUID(desk.ws), {}))
    finally:
        s.close()


def test_auto_reads_a_channels_stored_error_and_a_failed_read_as_the_fixed_sentence(desk, monkeypatch):
    import channels.manager as manager

    (row,) = _auto_lists_channels(desk)["channels"]
    assert row["last_error"].startswith("getMe refused at https://api.telegram.org/")
    assert BOT_TOKEN not in row["last_error"]
    monkeypatch.setattr(manager, "get_channel_manager", lambda: _Manager(failure="the adapter table is locked"))
    assert _auto_lists_channels(desk) == {"success": False, "error": CHANNELS_NOT_READ}


def test_a_key_reads_the_syncs_state_counts_and_times_only(desk):
    listed = {tool["name"] for tool in list_tools(desk.client, desk.keys["store"], list_all=True)}
    assert "platform_shopify_sync_status" in listed
    answer = _call(desk, "store", "platform_shopify_sync_status")
    assert set(answer) <= KEY_SYNC_FIELDS
    assert {field: answer[field] for field in ("status", "object_count", "node_count", "edge_count",
                                               "community_count", "fbt_edges_preserved", "fbt_integrity",
                                               "duration_seconds", "completed_at")} == {
        field: SYNC_DONE[field] for field in ("status", "object_count", "node_count", "edge_count",
                                              "community_count", "fbt_edges_preserved", "fbt_integrity",
                                              "duration_seconds", "completed_at")}
    assert "bulk_operation_id" not in answer and "file_size" not in answer and BULK_ID not in str(answer)


def test_a_key_reads_a_failed_sync_as_the_fixed_sentence(desk):
    answer = _call(desk, "failed", "run_action", {"action": "platform_shopify_sync_status", "params": {}})
    assert answer == {"status": "error", "error": SYNC_FAILED, "errored_at": SYNC_FAILED_BLOCK["errored_at"]}
    assert STORE not in str(answer) and answer["error"] != STORED_ERROR


def test_auto_and_a_widget_turn_read_the_stored_block_as_before(desk):
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery import handlers_shopify

    s = desk.new_session()
    try:
        auto_failed = asyncio.run(handlers_shopify.shopify_sync_status(s, UUID(desk.failed), {}))
        auto_done = asyncio.run(handlers_shopify.shopify_sync_status(s, UUID(desk.store), {}))
        with turn_surface(WIDGET, ("chat", "shopify:read")):
            widget_failed = asyncio.run(handlers_shopify.shopify_sync_status(s, UUID(desk.failed), {}))
    finally:
        s.close()
    assert auto_failed == widget_failed == {"success": True, **SYNC_FAILED_BLOCK}
    assert auto_done == {"success": True, **SYNC_DONE}
    assert failure_as_seen("Workspace read failed at db-1") == "Workspace read failed at db-1"


def test_on_a_server_keys_turn_the_tools_own_failure_is_a_fixed_sentence():
    from core.security.surface import SERVER_KEY, turn_surface

    with turn_surface(SERVER_KEY, SHOPIFY, key="sdk:test"):
        assert failure_as_seen("Workspace read failed at db-1") == STATUS_UNAVAILABLE


def test_a_workspace_with_no_store_is_not_listed_the_sync(desk):
    listed = {tool["name"] for tool in list_tools(desk.client, desk.keys["bare"], list_all=True)}
    assert "platform_shopify_sync_status" not in listed


@pytest.mark.parametrize(("key", "name"), [
    ("board", "platform_list_channels"),
    ("store_board", "platform_shopify_sync_status"),
])
def test_a_key_without_the_scope_is_not_listed_and_is_refused(desk, key, name):
    listed = {tool["name"] for tool in list_tools(desk.client, desk.keys[key], list_all=True)}
    assert listed and name not in listed
    by_name = call_tool(desk.client, desk.keys[key], name, {})
    via_run = call_tool(desk.client, desk.keys[key], "run_action", {"action": name, "params": {}})
    for reply in (by_name, via_run):
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name
