"""PRD-299 Wave 4 (channels, shopify): today's message counts by source, and the orders sync's state.

Through POST /api/v1/mcp with real keys, and the handlers and shared functions called directly for other turns
and for the routes:

- channels:read: platform_list_channels also answers ``today_by_source``, the workspace's routing decisions
  since midnight UTC by source, as ``GET /api/channels/analytics`` counts them. A key reads only the messaging
  channels' counts (not the chat's, the API's, a Playbook's or a webhook's); Auto reads every source; another
  workspace's and yesterday's decisions are not counted. The route answers through the same functions;
- shopify:read: platform_shopify_sync_status with ``sync='orders'`` reads the orders sync's stored block
  (``never_synced`` when there is none): a key reads its state, counts and times, never the bulk operation id or
  the file's size, and a failed sync's text as ``ORDERS_SYNC_FAILED``; Auto reads the block as stored. The
  catalog stays the default, and a sync the action does not know is refused. Both status routes read through
  ``services.shopify_sync_state``.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from modules.tools.discovery.shopify_key_view import ORDERS_SYNC_FAILED, SYNC_FAILED
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w3_catalogue import set_settings, sweep

CHANNELS = ("mcp:connect", "channels:read")
SHOPIFY = ("mcp:connect", "shopify:read")
TABLES = ("tool_execution_logs", "routing_decisions", "channel_connections", "sdk_api_keys")
STORE = "kiosk-orders.myshopify.com"
BULK_ID = "gid://shopify/BulkOperation/901"
STORED_ERROR = f"Orders bulk op failed at https://{STORE}/admin/api/graphql.json for {BULK_ID}"
ORDERS_DONE = {"status": "complete", "bulk_operation_id": BULK_ID, "object_count": 340, "file_size": 81920,
               "days": 90, "min_support": 3, "fbt_edges_added": 14, "stale_fbt_removed": 2,
               "total_orders_analysed": 310, "fbt_integrity": {"reported": 14, "present": 14, "drift": 0, "ok": True},
               "duration_seconds": 22.5, "completed_at": 1765400200.5}
ORDERS_FAILED = {"status": "error", "error": STORED_ERROR, "errored_at": 1765400300.25}
CATALOG_DONE = {"status": "complete", "node_count": 64, "completed_at": 1765400000.5}
TODAY = "(now() AT TIME ZONE 'utc')"
YESTERDAY = "(now() AT TIME ZONE 'utc') - interval '2 days'"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url
    from core.models.routing import RoutingDecisionRecord

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    RoutingDecisionRecord.__table__.create(eng, checkfirst=True)  # a test database built before the table
    yield eng
    eng.dispose()


def _decisions(new_session, ws, sources, when=TODAY):
    s = new_session()
    for source in sources:
        s.execute(text(
            "INSERT INTO routing_decisions (request_id, envelope_hash, workspace_id, source, route_type, confidence, "
            f"cached, was_corrected, created_at) VALUES (CAST(:r AS uuid), :h, CAST(:w AS uuid), :s, 'agent', 0.9, "
            f"false, false, {when})"),  # noqa: S608 — ``when`` is one of this file's two constants
            {"r": str(uuid.uuid4()), "h": uuid.uuid4().hex, "w": ws, "s": source})
    s.commit()
    s.close()


class _Manager:
    def is_running(self, connection_id):
        return False


@pytest.fixture
def desk(new_session, monkeypatch):
    import channels.manager as manager

    monkeypatch.setattr(manager, "get_channel_manager", lambda: _Manager())
    ws, other = make_workspace(new_session, "prd299-w4-channels"), make_workspace(new_session, "prd299-w4-other")
    done, failed, never = (make_workspace(new_session, f"prd299-w4-orders-{name}") for name in ("done", "failed",
                                                                                               "never"))
    _decisions(new_session, ws, ["telegram", "Telegram", "slack", "chatbot", "chatbot", "api", "workflow", "webhook"])
    _decisions(new_session, ws, ["telegram", "slack"], when=YESTERDAY)
    _decisions(new_session, other, ["telegram"])
    set_settings(new_session, done, {"shopify_domain": STORE, "orders_sync": ORDERS_DONE,
                                     "product_sync": CATALOG_DONE})
    set_settings(new_session, failed, {"shopify_domain": STORE, "orders_sync": ORDERS_FAILED})
    set_settings(new_session, never, {"shopify_domain": STORE})
    yield NS(ws=ws, done=done, failed=failed, never=never, new_session=new_session, client=route_client(monkeypatch))
    sweep(new_session, (ws, other, done, failed, never), TABLES)


def _call(desk, ws, scopes, action, params=None):
    key = mint_server_key(desk.new_session, ws, scopes)["key"]
    return call_tool(desk.client, key, "run_action", {"action": action, "params": params or {}})


def _direct(desk, handler, ws, params=None):
    s = desk.new_session()
    try:
        return asyncio.run(handler(s, UUID(ws), params or {}))
    finally:
        s.close()


# ── platform_list_channels: today_by_source ───────────────────────────────────


def test_a_key_reads_todays_counts_of_the_messaging_channels_alone(desk):
    reply = _call(desk, desk.ws, CHANNELS, "platform_list_channels")
    assert reply["isError"] is False, tool_text(reply)
    assert tool_json(reply)["today_by_source"] == {"telegram": 2, "slack": 1}


def test_auto_reads_todays_counts_of_every_source(desk):
    from modules.tools.discovery.handlers_channels import list_channels

    answer = _direct(desk, list_channels, desk.ws)
    assert answer["today_by_source"] == {"telegram": 2, "slack": 1, "chatbot": 2, "api": 1, "workflow": 1,
                                         "webhook": 1}


KEPT = "prd299.kept_through_a_failed_count"  # a setting of the turn's own transaction


def _count_fails(db, workspace_id):
    db.execute(text("SELECT 1 / 0"))


def test_a_count_that_cannot_be_read_is_unknown_and_the_turns_session_goes_on(desk, monkeypatch):
    """The count is read inside a savepoint: the statement that fails ends there, so the session serves what
    uses it next and what the turn did before it is still there."""
    from modules.tools.discovery.handlers_channels import _today_counts

    monkeypatch.setattr("services.channel_stats.messages_today_by_source", _count_fails)
    s = desk.new_session()
    try:
        s.execute(text("SELECT set_config(:name, 'yes', true)"), {"name": KEPT})
        assert _today_counts(s, uuid.uuid4()) is None
        assert s.execute(text("SELECT current_setting(:name, true)"), {"name": KEPT}).scalar() == "yes"
    finally:
        s.rollback()
        s.close()


def test_the_analytics_route_counts_through_the_same_functions(desk):
    from api.channels import get_channel_analytics

    s = desk.new_session()
    try:
        answer = get_channel_analytics(ctx=NS(workspace_id=UUID(desk.ws)), db=s)
    finally:
        s.close()
    assert answer["today_by_source"]["telegram"] == 2 and answer["today_by_source"]["chatbot"] == 2
    assert answer["channels"] == []


# ── platform_shopify_sync_status: sync='orders' ───────────────────────────────


def test_a_key_reads_the_orders_syncs_state_counts_and_times_only(desk):
    reply = _call(desk, desk.done, SHOPIFY, "platform_shopify_sync_status", {"sync": "orders"})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    kept = ("status", "object_count", "days", "min_support", "fbt_edges_added", "stale_fbt_removed",
            "total_orders_analysed", "fbt_integrity", "duration_seconds", "completed_at")
    assert answer == {field: ORDERS_DONE[field] for field in kept}
    assert BULK_ID not in tool_text(reply) and "file_size" not in answer


def test_a_key_reads_a_failed_orders_sync_as_its_fixed_sentence(desk):
    reply = _call(desk, desk.failed, SHOPIFY, "platform_shopify_sync_status", {"sync": "orders"})
    answer = tool_json(reply)
    assert answer == {"status": "error", "error": ORDERS_SYNC_FAILED, "errored_at": ORDERS_FAILED["errored_at"]}
    assert STORE not in tool_text(reply)


def test_the_catalog_stays_the_default_and_an_unknown_sync_is_refused(desk):
    catalog = tool_json(_call(desk, desk.done, SHOPIFY, "platform_shopify_sync_status"))
    assert catalog == CATALOG_DONE
    refused = _call(desk, desk.done, SHOPIFY, "platform_shopify_sync_status", {"sync": "inventory"})
    assert (refused["isError"], tool_text(refused)) == (True, "sync is 'catalog' or 'orders'.")
    assert SYNC_FAILED != ORDERS_SYNC_FAILED


def test_auto_reads_the_orders_block_as_stored_and_never_synced_when_none(desk):
    from modules.tools.discovery.handlers_shopify import shopify_sync_status

    assert _direct(desk, shopify_sync_status, desk.failed, {"sync": "orders"}) == {"success": True, **ORDERS_FAILED}
    assert _direct(desk, shopify_sync_status, desk.never, {"sync": "orders"}) == {"success": True,
                                                                                   "status": "never_synced"}


def test_both_status_routes_read_through_the_shared_state(desk):
    from api.shopify import get_orders_sync_status, get_product_sync_status

    ctx = NS(workspace_id=UUID(desk.done))
    s = desk.new_session()
    try:
        orders = get_orders_sync_status(workspace_id=None, ctx=ctx, db=s)
        catalog = get_product_sync_status(workspace_id=None, ctx=ctx, db=s)
    finally:
        s.close()
    assert (orders, catalog) == (ORDERS_DONE, CATALOG_DONE)
