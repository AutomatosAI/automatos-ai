"""Regression tests for Composio connected_account_id pinning and newest-account selection (Issue #2201)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from core.composio.auth_config_lookup import every_toolkit_account, toolkit_accounts
from core.composio.client import ComposioClient
from core.composio.entity_manager import EntityManager
from core.composio.pending_connections import live_account
from core.composio.tool_executor import ComposioToolExecutor


def _acc(acc_id: str, *, slug: str = "gmail", status: str = "ACTIVE", created_at: str, token: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        id=acc_id,
        status=status,
        created_at=created_at,
        toolkit=SimpleNamespace(slug=slug),
        access_token=token or None,
    )


def test_toolkit_accounts_and_every_toolkit_account_sort_newest_first():
    old_acc = _acc("ca_old", created_at="2026-12-23T19:20:12.207Z", token="tok-old")
    new_acc = _acc("ca_new", created_at="2026-12-27T08:29:16.693Z", token="tok-new")

    composio = SimpleNamespace(
        connected_accounts=SimpleNamespace(
            list=MagicMock(return_value=SimpleNamespace(items=[old_acc, new_acc], next_cursor=None)),
        )
    )

    by_cfg = toolkit_accounts(composio, "entity-1", "GMAIL", "ac_1")
    assert [a.id for a in by_cfg] == ["ca_new", "ca_old"]

    all_acc = every_toolkit_account(composio, "entity-1", "GMAIL")
    assert [a.id for a in all_acc] == ["ca_new", "ca_old"]


def test_live_account_and_get_app_access_token_prefer_newest_active_connection():
    old_acc = _acc("ca_old", created_at="2026-12-23T19:20:12.207Z", token="tok-old")
    new_acc = _acc("ca_new", created_at="2026-12-27T08:29:16.693Z", token="tok-new")

    def _list(**kwargs):
        if "auth_config_ids" in kwargs:
            return SimpleNamespace(items=[], next_cursor=None)
        return SimpleNamespace(items=[old_acc, new_acc], next_cursor=None)

    sdk = SimpleNamespace(connected_accounts=SimpleNamespace(list=_list))
    client = ComposioClient.__new__(ComposioClient)
    client._composio = sdk
    client._resolve_auth_config_id = lambda _app, **_kw: "ac_missing"

    chosen = live_account(client, "entity-1", "GMAIL", "ac_missing")
    assert chosen is not None and chosen.id == "ca_new"

    token = client.get_app_access_token("entity-1", "GMAIL")
    assert token == "tok-new"


def test_execute_action_forwards_connected_account_id_when_provided_and_omits_when_none():
    sdk = SimpleNamespace(tools=SimpleNamespace(execute=MagicMock(return_value={"successful": True, "data": {"id": "1"}})))
    client = ComposioClient.__new__(ComposioClient)
    client._composio = sdk

    with patch("core.composio.client.composio_action_denial", return_value=None):
        res_pinned = client.execute_action(
            "GMAIL_SEND_EMAIL",
            {"recipient_email": "a@example.com"},
            "entity-1",
            connected_account_id="ca_new",
        )
        res_unpinned = client.execute_action(
            "GMAIL_FETCH_EMAILS",
            {"max_results": 5},
            "entity-1",
        )

    assert res_pinned["success"] is True
    assert res_unpinned["success"] is True

    first_kwargs = sdk.tools.execute.call_args_list[0].kwargs
    second_kwargs = sdk.tools.execute.call_args_list[1].kwargs
    assert first_kwargs["connected_account_id"] == "ca_new"
    assert first_kwargs["user_id"] == "entity-1"
    assert "connected_account_id" not in second_kwargs


def test_entity_manager_get_active_connection_id_handles_found_empty_and_invalid():
    def _row(cid):
        return SimpleNamespace(
            id=1, entity_id=42, app_name="GMAIL", alias="default", scope_tier="standard",
            inheritable=True, is_default=True, granted_scopes=[], status="active",
            connected_at=None, connection_id=cid, last_synced_at=None,
        )

    fake_db = MagicMock()
    fake_db.query.return_value.filter.return_value.order_by.return_value.all.side_effect = [
        [_row("ca_mA05HH0OfZPF")],
        [_row("   ")],
        [],
    ]
    mgr = EntityManager(fake_db)
    assert mgr.get_active_connection_id(42, "gmail") == "ca_mA05HH0OfZPF"
    assert mgr.get_active_connection_id("42", "gmail") is None
    assert mgr.get_active_connection_id(42, "gmail") is None
    assert mgr.get_active_connection_id("not-an-int", "gmail") is None
    assert mgr.get_active_connection_id(42, "") is None


@pytest.mark.asyncio
async def test_tool_executor_passes_stored_active_connection_id_and_omits_when_none():
    fake_db = MagicMock()
    fake_client = SimpleNamespace(execute_action=MagicMock(return_value={"success": True, "data": {"ok": True}, "error": None}))
    executor = ComposioToolExecutor(fake_db, client=fake_client)
    ws_id = uuid4()

    active_row = {
        "app_name": "GMAIL", "alias": "default", "scope_tier": "standard",
        "inheritable": True, "is_default": True, "status": "active",
        "connection_id": "ca_mA05HH0OfZPF",
    }

    with (
        patch.object(executor, "get_entity_for_workspace", return_value={"id": 42, "composio_entity_id": "ws-entity-42"}),
        patch("core.composio.entity_manager.EntityManager.resolve_execution_connection", side_effect=[active_row, None]),
        patch("core.composio.tool_executor.composio_action_denial_async", return_value=None),
        patch("core.composio.tool_executor.post_action_refusal", return_value=None),
        patch("core.composio.tool_executor.release_if_read_only"),
        patch("core.composio.tool_executor.expiry_checked", side_effect=lambda ans, *_args, **_kw: ans),
    ):
        res1 = await executor.execute(
            agent_id=1,
            workspace_id=ws_id,
            action="GMAIL_SEND_EMAIL",
            params={"recipient_email": "a@example.com"},
            app_name="GMAIL",
            skip_validation=True,
        )
        res2 = await executor.execute(
            agent_id=1,
            workspace_id=ws_id,
            action="COMPOSIO_SEARCH_NEWS",
            params={"query": "ai"},
            app_name="COMPOSIO_SEARCH",
            skip_validation=True,
        )

    assert res1["success"] is True and res2["success"] is True
    first_kwargs = fake_client.execute_action.call_args_list[0].kwargs
    second_kwargs = fake_client.execute_action.call_args_list[1].kwargs
    assert first_kwargs["connected_account_id"] == "ca_mA05HH0OfZPF"
    assert first_kwargs["entity_id"] == "ws-entity-42"
    assert "connected_account_id" not in second_kwargs
