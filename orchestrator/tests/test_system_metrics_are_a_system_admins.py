"""``GET /api/system/metrics`` gives the host's figures and the install's analytics to a system admin.

The host's readings (CPU, memory, swap, disk, network), the analytics sections and the history count
the whole install, not one workspace. A system admin (``system_role`` ``admin`` or ``super_admin``, the
check the config writers' ``require_system_admin`` makes) is answered them as before. Every other
signed-in caller is answered the same keys with no figure in them, so a page that reads the answer
finds every key it reads; the route then reads nothing of the host or the install.

The system router on a test client, the caller set by overriding the request context. No database:
the history's table is answered absent and the request totals are made up.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import system as system_api
from api import system_metrics_report as smr
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db

METRICS = "/api/system/metrics"
HISTORY_RANGE = "24h"
CONTEXT_SECTION = {"tokens_saved": 7, "compression_ratio": 2.0, "total_optimizations": 3, "efficiency": 0.5}
LEARNING_SECTION = {**smr.EMPTY_LEARNING, "total_memories": 11}


def _context(system_role: str | None) -> NS:
    """A signed-in person with ``system_role`` across the install; None is a caller with no person."""
    user = None if system_role is None else NS(id=1, system_role=system_role, email="person@example.com")
    return NS(workspace_id=uuid4(), user=user, auth_type="jwt")


@pytest.fixture
def install(monkeypatch):
    """The analytics sections answered by a stand-in, no history table, and made-up request totals."""
    async def sections(db):
        return dict(CONTEXT_SECTION), dict(LEARNING_SECTION)

    monkeypatch.setattr(system_api, "analytics_sections", sections)
    monkeypatch.setattr(smr, "inspect", lambda bind: NS(has_table=lambda name: False))
    monkeypatch.setitem(sys.modules, "main", NS(api_call_stats={"/a": {"call_count": 4, "avg_time": 1.0}}))
    return monkeypatch


def _get(ctx, time_range: str | None = None) -> dict:
    """The route's answer to ``ctx``."""
    app = FastAPI()
    app.include_router(system_api.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: NS(get_bind=lambda: None)
    params = {"timeRange": time_range} if time_range else {}
    response = TestClient(app).get(METRICS, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _keys(answer: dict) -> dict:
    """The answer's keys, section by section, without its values."""
    return {key: _keys(value) if isinstance(value, dict) else None for key, value in answer.items()}


def _values(answer: dict) -> list:
    """Every value under the answer's sections, the timestamp left out."""
    return [leaf for key, value in answer.items() if key != "timestamp"
            for leaf in (_values(value) if isinstance(value, dict) else [value])]


def _refuse_install_reads(monkeypatch) -> None:
    """Any read of the host or the install fails the test."""
    def refused(*_args, **_kwargs):
        raise AssertionError("the route read the host or the install for a caller who is not a system admin")

    for name in ("host_snapshot", "analytics_sections", "history"):
        monkeypatch.setattr(system_api, name, refused)


@pytest.mark.parametrize("system_role", ["admin", "super_admin"])
def test_a_system_admin_is_answered_the_hosts_figures_and_the_installs_analytics(install, system_role):
    now = _get(_context(system_role))
    with_history = _get(_context(system_role), HISTORY_RANGE)

    assert isinstance(now["cpu"]["count"], int) and len(now["cpu"]["usage_percent"]) == now["cpu"]["count"]
    assert isinstance(now["memory"]["percent"], (int, float)) and isinstance(now["disk"]["total"], int)
    assert now["context_optimization"] == CONTEXT_SECTION and now["learning"] == LEARNING_SECTION
    assert len(with_history["cpu_usage"]) == 1 and with_history["aggregated"]["api_calls_total"] == 4


@pytest.mark.parametrize("system_role", ["user", "service", None])
@pytest.mark.parametrize("time_range", [None, HISTORY_RANGE])
def test_any_other_caller_is_answered_the_same_keys_with_no_figures(install, system_role, time_range):
    admins = _get(_context("admin"), time_range)
    _refuse_install_reads(install)

    answer = _get(_context(system_role), time_range)

    assert _keys(answer) == _keys(admins)
    assert all(value is None or value == [] for value in _values(answer))
    assert answer["cpu"]["average_usage"] is None and answer["memory"]["percent"] is None
    assert answer["timestamp"]
