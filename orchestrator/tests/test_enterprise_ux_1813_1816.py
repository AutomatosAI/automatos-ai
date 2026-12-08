"""Regression tests for live Enterprise UX fixes (#1813, #1814, #1816)."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from api.tools import integrations_status
from config import config
from core import editions
from services.readiness import items as readiness_items
from services.readiness import probes


def test_model_route_ready_on_workload_identity_without_api_key(monkeypatch):
    """#1814: Bedrock Pod Identity / Azure Workload Identity have no static api_key and must report READY."""
    cfg = SimpleNamespace(
        provider="aws_bedrock",
        model="eu.anthropic.claude-haiku-4-5-20251001-v1:0",
        api_key=None,
        workload_identity=True,
    )
    monkeypatch.setattr(probes, "heartbeat_llm", lambda _ws, _uid: SimpleNamespace(config=cfg))
    finding = probes.model_route(MagicMock(), uuid4())
    assert finding.state == readiness_items.READY
    assert finding.detail == readiness_items.MODEL_READY


def test_model_route_needs_setup_when_no_key_and_no_workload_identity(monkeypatch):
    """#1814 guard: providers without api_key and without workload_identity still report MODEL_NO_KEY."""
    cfg = SimpleNamespace(
        provider="anthropic",
        model="claude-sonnet-4-6",
        api_key="",
        workload_identity=False,
    )
    monkeypatch.setattr(probes, "heartbeat_llm", lambda _ws, _uid: SimpleNamespace(config=cfg))
    finding = probes.model_route(MagicMock(), uuid4())
    assert finding.state == readiness_items.NEEDS_SETUP
    assert finding.detail == readiness_items.MODEL_NO_KEY


def _mock_tools_db() -> MagicMock:
    db = MagicMock()
    db.query.return_value.scalar.return_value = 0
    db.query.return_value.filter.return_value.first.return_value = None
    db.query.return_value.order_by.return_value.first.return_value = None
    return db


def test_integrations_status_exposes_edition_disabled_and_partner_tools_flag(monkeypatch):
    """#1813 & #1816: /api/tools/integrations/status reports edition_disabled and partner_tools_enabled."""
    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(calls_composio=False))
    monkeypatch.setattr(config, "COMPOSIO_API_KEY", "", raising=False)
    monkeypatch.setattr(config, "PARTNER_TOOLS_ENABLED", False, raising=False)

    out = integrations_status(ctx=SimpleNamespace(workspace_id=uuid4()), db=_mock_tools_db())
    assert out.available is False
    assert out.edition_disabled is True
    assert out.partner_tools_enabled is False

    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(calls_composio=True))
    monkeypatch.setattr(config, "PARTNER_TOOLS_ENABLED", True, raising=False)
    out_local = integrations_status(ctx=SimpleNamespace(workspace_id=uuid4()), db=_mock_tools_db())
    assert out_local.edition_disabled is False
    assert out_local.partner_tools_enabled is True
