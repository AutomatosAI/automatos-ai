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
async def test_1822_memory_tools_never_leak_qdrant_url_or_say_empty_when_unconfigured(monkeypatch):
    async def _empty_list(**_kwargs):
        return []

    fake_service = SimpleNamespace(
        is_durable_configured=False,
        get_all_memories=_empty_list,
        search_long_term=_empty_list,
    )
    monkeypatch.setattr(
        "modules.memory.unified_memory_service.get_unified_memory_service",
        lambda: fake_service,
    )
    monkeypatch.setattr("modules.memory.agent_sources.agents_document_names", lambda _db, _ws: set())

    async def _no_rules(*_args, **_kwargs):
        return [], {}

    monkeypatch.setattr(handlers_search, "_asking_persons_rules", _no_rules)
    ws = uuid4()

    store_res = await handlers_workspace.store_memory(None, ws, {"content": "remember ORBIT-7419"})
    stats_res = await handlers_workspace.get_memory_stats(None, ws, {})
    search_res = await handlers_search.search_memory(None, ws, {"query": "ORBIT"})
    browse_res = await handlers_search.browse_memories(None, ws, {})
    delete_res = await handlers_search.delete_memory(None, ws, {"memory_id": "mem-1"})

    for res in (store_res, stats_res, search_res, browse_res, delete_res):
        assert res["success"] is False
        assert res["memory_off"] is True
        assert res["reason_code"] == DURABLE_MEMORY_UNCONFIGURED
        assert "QDRANT_URL" not in res["error"]
        assert "Long-term memory is turned off" in res["error"]
    assert store_res["error"].startswith("Memory NOT saved.")


def test_1823_enterprise_suppresses_optional_setup_sidebar_badges_while_keeping_truthful_probe(monkeypatch):
    ws = uuid4()
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise", raising=False)
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "auto", raising=False)
    monkeypatch.setattr(probes.search, "resolve_backend", lambda _db, _ws: None)

    # Probe still truthfully reports SEARCH_NONE with ADD_KEY on the Models/Auto page
    finding = probes.web_search(None, ws)
    assert finding == readiness_items.Finding(
        readiness_items.NEEDS_SETUP, readiness_items.SEARCH_NONE, fix=readiness_items.ADD_KEY
    )

    # Sidebar attention marks suppress both SEARCH_NONE and PUSH_UNANSWERED on Enterprise
    assert editions.current().optional_setup_in_attention is False
    monkeypatch.setattr(
        settings_overview,
        "readiness_findings",
        lambda _ws: (
            readiness_items.Finding(readiness_items.NEEDS_SETUP, readiness_items.SEARCH_NONE),
            readiness_items.Finding(readiness_items.NEEDS_SETUP, readiness_items.PUSH_UNANSWERED),
            readiness_items.Finding(readiness_items.NEEDS_SETUP, readiness_items.MODEL_NO_KEY),
        ),
    )
    marks = settings_overview._readiness_marks(ws, "en")
    assert [(m.section, m.detail) for m in marks] == [
        (settings_overview.MODELS_SECTION, settings_overview.say("en", readiness_items.MODEL_NO_KEY))
    ]

    # Local edition keeps both marks unchanged
    monkeypatch.setattr(config, "AUTH_EDITION", "local", raising=False)
    assert editions.current().optional_setup_in_attention is True
    local_marks = settings_overview._readiness_marks(ws, "en")
    assert {m.section for m in local_marks} == {settings_overview.DEVICES_SECTION, settings_overview.MODELS_SECTION}
    assert any(m.detail == settings_overview.say("en", readiness_items.SEARCH_NONE) for m in local_marks)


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
