"""The LLM analytics routes refuse an unknown period, grouping or breakdown (422), never answer another one's numbers.

Before, ``period=1y`` answered the last 7 days (or 30) and ``group_by=colour`` grouped by model, as if asked. Now each
takes only the values it reads (``UsagePeriod``: the keys of ``PERIOD_MAP``; ``UsageGrouping``: the keys of
``USAGE_GROUP_COLUMNS``; ``CostBreakdownBy``: the keys of ``COST_BREAKDOWN_COLUMNS``), and FastAPI answers anything
else with 422 naming the allowed values. ``platform_workspace_stats`` refuses an unknown period the same way.
"""
from __future__ import annotations

import asyncio
from typing import get_args
from unittest.mock import MagicMock
from uuid import uuid4

import pytest


def _client(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import api.llm_analytics as analytics
    from core.auth.dependencies import RequestContext, UserContext
    from core.auth.hybrid import get_request_context_hybrid
    from core.auth.workspace_admin import require_workspace_admin
    from core.database.database import get_db

    ctx = RequestContext(workspace_id=uuid4(), user=UserContext(id="u-owner", system_role="user"), auth_type="clerk")
    app = FastAPI()
    app.include_router(analytics.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[require_workspace_admin] = lambda: ctx

    def _override_db():
        yield MagicMock()

    app.dependency_overrides[get_db] = _override_db
    monkeypatch.setattr(analytics, "usage_groups", lambda db, workspace_id, since, group_by: [])
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(("path", "field"), [
    ("/api/analytics/llm/usage?period=1y", "period"),
    ("/api/analytics/llm/usage?group_by=colour", "group_by"),
    ("/api/analytics/llm/costs?breakdown=colour", "breakdown"),
    ("/api/analytics/llm/summary?period=forever", "period"),
    ("/api/analytics/llm/projections?period=1y", "period"),
    ("/api/analytics/llm/costs/daily-by-model?period=365d", "period"),
], ids=["usage-period", "usage-group-by", "costs-breakdown", "summary-period", "projections-period",
        "daily-by-model-period"])
def test_an_unknown_value_is_answered_422_naming_the_field(monkeypatch, path, field):
    resp = _client(monkeypatch).get(path)
    assert resp.status_code == 422, resp.text
    assert [error["loc"] for error in resp.json()["detail"]] == [["query", field]]


def test_a_known_period_and_grouping_are_read(monkeypatch):
    resp = _client(monkeypatch).get("/api/analytics/llm/usage?period=30d&group_by=route")
    assert resp.status_code == 200, resp.text
    assert resp.json() == []


def test_each_route_takes_exactly_the_values_it_reads():
    from api.llm_analytics import COST_BREAKDOWN_COLUMNS, CostBreakdownBy
    from services.llm_usage.reads import PERIOD_MAP, USAGE_GROUP_COLUMNS, UsageGrouping, UsagePeriod

    assert get_args(UsagePeriod) == tuple(PERIOD_MAP)
    assert get_args(UsageGrouping) == tuple(USAGE_GROUP_COLUMNS)
    assert get_args(CostBreakdownBy) == tuple(COST_BREAKDOWN_COLUMNS)


def test_workspace_stats_refuses_an_unknown_period():
    from modules.tools.discovery.handlers_analytics import workspace_stats

    db = MagicMock()
    answer = asyncio.run(workspace_stats(db, uuid4(), {"period": "90d"}))
    assert answer == {"success": False, "error": "period must be one of: today, 7d, 30d. Nothing was read."}
    db.query.assert_not_called()
