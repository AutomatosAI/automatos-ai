"""``GET /api/activity/schedule``: ``days`` looks further ahead than the named ranges, and never shortens one."""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import activity


@pytest.fixture
def asked(monkeypatch):
    """A client of the route, and the ``range_days`` its service was asked for."""
    seen = []

    class _Service:
        def __init__(self, *_):
            pass

        def get_schedule(self, *, range_days):
            seen.append(range_days)
            return {"scheduled": [], "scheduler_active": True}

    monkeypatch.setattr(activity, "ScheduleForReader", _Service)
    monkeypatch.setattr(activity, "caller_person_id", lambda *_: None)
    app = FastAPI()
    app.include_router(activity.router)
    app.dependency_overrides[activity.get_db] = lambda: None
    app.dependency_overrides[activity.get_request_context_hybrid] = lambda: NS(workspace_id=uuid4())
    return NS(client=TestClient(app), days=seen)


@pytest.mark.parametrize("query, days", [
    ("", 7), ("?range=30d", 30), ("?range=30d&days=120", 120), ("?days=90", 90), ("?range=30d&days=3", 30),
])
def test_days_reaches_past_the_range(asked, query, days):
    assert asked.client.get(f"/api/activity/schedule{query}").status_code == 200
    assert asked.days == [days]


@pytest.mark.parametrize("days", ["0", "367", "soon"])
def test_days_outside_a_year_are_refused(asked, days):
    assert asked.client.get(f"/api/activity/schedule?days={days}").status_code == 422
    assert asked.days == []
