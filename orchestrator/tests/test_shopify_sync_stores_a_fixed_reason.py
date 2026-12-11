"""A failed Shopify bulk sync stores a short fixed reason and answers no upstream text.

``GET /api/shopify/sync/status`` and Auto's ``platform_shopify_sync_status`` hand the stored
``product_sync`` block back as it is, so what the connector answered (its error, the export's
signed download address) and the text of an unexpected error go to the server log only.

Pure: the shared sync harness stands in for Composio, the download and the graph store.
"""
from __future__ import annotations

import os

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from unittest.mock import AsyncMock  # noqa: E402
from uuid import uuid4  # noqa: E402

import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

import tests.conftest as _conftest  # noqa: E402

_conftest._restore_real_app_modules()

import integrations  # noqa: E402,F401 — registers the shopify graph-source mappers

from api.shopify_sync_errors import BULK_EXPORT_FAILED, SYNC_FAILED  # noqa: E402
from tests.helpers_shopify_sync import (  # noqa: E402
    CATALOG_JSONL_PATH,
    FakeDb,
    FakeWorkspace,
    make_graph_service,
    mock_sync_boundaries,
)

UPSTREAM_TEXT = "upstream said: https://signed.example/export.jsonl?signature=example-token"
DATABASE_TEXT = "could not connect to server db-internal.example port 5432"


class _FailedExportClient:
    class composio:  # noqa: N801 — mirrors the SDK attribute shape
        class tools:  # noqa: N801
            @staticmethod
            def execute(tool_name, user_id=None, arguments=None):
                return {"successful": False, "error": UPSTREAM_TEXT, "data": None}


def _sync_harness(monkeypatch, jsonl_texts):
    import core.composio.client as composio_client_mod
    import core.composio.deny_list as deny_list

    graph_service = make_graph_service()
    mock_sync_boundaries(monkeypatch, graph_service=graph_service, jsonl_texts=jsonl_texts)
    monkeypatch.setattr(deny_list, "composio_action_denial_async", AsyncMock(return_value=None))
    workspace = FakeWorkspace(str(uuid4()))
    return composio_client_mod, graph_service, workspace


@pytest.mark.asyncio
@pytest.mark.parametrize("sync, block", [("products", "product_sync"), ("orders", "orders_sync")])
async def test_a_failed_bulk_export_stores_a_fixed_reason_and_answers_no_upstream_text(monkeypatch, sync, block):
    from api import shopify

    composio_client_mod, _, workspace = _sync_harness(monkeypatch, jsonl_texts=[])
    monkeypatch.setattr(composio_client_mod, "get_composio_client", lambda: _FailedExportClient())

    with pytest.raises(HTTPException) as failed:
        if sync == "products":
            await shopify._product_sync_impl(workspace.id, FakeDb(workspace))
        else:
            await shopify._orders_sync_impl(workspace.id, 90, 2, FakeDb(workspace))

    assert failed.value.status_code == 502 and failed.value.detail == BULK_EXPORT_FAILED
    stored = workspace.settings[block]
    assert stored["status"] == "error" and stored["error"] == BULK_EXPORT_FAILED
    assert "signed.example" not in repr(stored)


@pytest.mark.asyncio
async def test_an_unexpected_sync_error_stores_a_fixed_reason_and_answers_no_error_text(monkeypatch):
    from api import shopify

    _, graph_service, workspace = _sync_harness(monkeypatch, jsonl_texts=[CATALOG_JSONL_PATH.read_text()])
    graph_service.load_graph = AsyncMock(side_effect=RuntimeError(DATABASE_TEXT))

    with pytest.raises(HTTPException) as failed:
        await shopify._product_sync_impl(workspace.id, FakeDb(workspace))

    assert failed.value.status_code == 500 and failed.value.detail == SYNC_FAILED
    stored = workspace.settings["product_sync"]
    assert stored["status"] == "error" and stored["error"] == SYNC_FAILED
    assert "db-internal" not in repr(stored)
