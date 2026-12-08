"""Regression tests for Enterprise live-validation fixes #1822, #1823, and #1824."""

from __future__ import annotations

import os
from types import SimpleNamespace
from uuid import uuid4

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from api import settings_overview
from config import config
from core import editions
from modules.tools.discovery import handlers_search, handlers_workspace
from modules.tools.discovery.memory_off import DURABLE_MEMORY_UNCONFIGURED
from services import workspace_view
from services.readiness import items as readiness_items
from services.readiness import probes


@pytest.mark.asyncio
async def test_1822_memory_tools_never_leak_qdrant_url_when_unconfigured(monkeypatch):
    fake_service = SimpleNamespace(is_durable_configured=False)
    monkeypatch.setattr(
        "modules.memory.unified_memory_service.get_unified_memory_service",
        lambda: fake_service,
    )
    ws = uuid4()

    store_res = await handlers_workspace.store_memory(None, ws, {"content": "remember ORBIT-7419"})
    stats_res = await handlers_workspace.get_memory_stats(None, ws, {})
    search_res = await handlers_search.search_memory(None, ws, {"query": "ORBIT"})

    for res in (store_res, stats_res, search_res):
        assert res["success"] is False
        assert res["memory_off"] is True
        assert res["reason_code"] == DURABLE_MEMORY_UNCONFIGURED
        assert "QDRANT_URL" not in res["error"]
        assert "Long-term memory is turned off" in res["error"]
    assert store_res["error"].startswith("Memory NOT saved.")


def test_1823_enterprise_web_search_and_push_attention_suppressed(monkeypatch):
    ws = uuid4()
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise", raising=False)
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "auto", raising=False)
    monkeypatch.setattr(probes.search, "resolve_backend", lambda _db, _ws: None)

    finding = probes.web_search(None, ws)
    assert finding == readiness_items.Finding(readiness_items.NEEDS_SETUP, readiness_items.SEARCH_OFF)
    assert finding.detail not in settings_overview.READINESS_MARKS

    monkeypatch.setattr(
        settings_overview,
        "readiness_findings",
        lambda _ws: (
            readiness_items.Finding(readiness_items.NEEDS_SETUP, readiness_items.PUSH_UNANSWERED),
            readiness_items.Finding(readiness_items.NEEDS_SETUP, readiness_items.MODEL_NO_KEY),
        ),
    )
    marks = settings_overview._readiness_marks(ws, "en")
    assert [m.section for m in marks] == [settings_overview.MODELS_SECTION]

    # Local edition keeps both marks unchanged
    monkeypatch.setattr(config, "AUTH_EDITION", "local", raising=False)
    assert probes.web_search(None, ws) == readiness_items.Finding(
        readiness_items.NEEDS_SETUP, readiness_items.SEARCH_NONE, fix=readiness_items.ADD_KEY
    )
    local_marks = settings_overview._readiness_marks(ws, "en")
    assert {m.section for m in local_marks} == {settings_overview.DEVICES_SECTION, settings_overview.MODELS_SECTION}


def test_1824_webhook_fields_uses_enterprise_public_url_when_backend_url_is_local_default(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise", raising=False)
    monkeypatch.setattr(config, "BACKEND_URL", "http://localhost:8000", raising=False)
    monkeypatch.setattr(config, "FRONTEND_URL", "https://automatos.example.com/", raising=False)

    fields = workspace_view.webhook_fields("abc123", shown=True)
    assert fields == {
        "webhook_url": "https://automatos.example.com/api/webhooks/ws/abc123",
        "webhook_key": "abc123",
    }

    # Explicit non-default BACKEND_URL still takes precedence
    monkeypatch.setattr(config, "BACKEND_URL", "https://api.custom.example", raising=False)
    custom = workspace_view.webhook_fields("abc123", shown=True)
    assert custom["webhook_url"] == "https://api.custom.example/api/webhooks/ws/abc123"

    # Local edition falls back to localhost:8000 as before
    monkeypatch.setattr(config, "AUTH_EDITION", "local", raising=False)
    monkeypatch.setattr(config, "BACKEND_URL", "http://localhost:8000", raising=False)
    assert editions.current().api_on_public_address is False
    local = workspace_view.webhook_fields("abc123", shown=True)
    assert local["webhook_url"] == "http://localhost:8000/api/webhooks/ws/abc123"
