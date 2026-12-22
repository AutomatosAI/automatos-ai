"""PRD-315 3.8: GET /api/marketplace/items/count says how many items the Marketplace's list holds in all.

The list pages by offset and answers a plain list, so the page read "100 items" whatever there was. The count takes
the list's own filters, and counts what the list would show the same person. Real database, through the router: the
path must not be taken for an item's id.
"""
from __future__ import annotations

import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.auth.dependencies import RequestContext, UserContext

ITEMS = "/api/marketplace/items"


def _client(db, system_role: str) -> TestClient:
    from api.marketplace import router
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=uuid.uuid4(), user=UserContext(id="u-test", system_role=system_role), auth_type="clerk")
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


@pytest.fixture
def tag(db_session):
    """Three approved agents and one that waits for approval, each with this tag in its name."""
    from core.models.core import Agent

    name = f"prd315-{uuid.uuid4().hex[:8]}"
    for number, approved in enumerate((True, True, True, False), start=1):
        db_session.add(Agent(
            name=f"{name} {number}", agent_type="custom", description="", status="active", created_by="marketplace",
            owner_type="marketplace", owner_id="marketplace", is_approved=approved, is_featured=False,
            install_count=number))
    db_session.flush()
    return name


@pytest.mark.parametrize("role, total, installs", [("user", 3, 6), ("super_admin", 4, 10)])
def test_it_counts_what_the_list_shows_the_same_person(db_session, tag, role, total, installs):
    client = _client(db_session, role)
    counted = client.get(f"{ITEMS}/count", params={"type": "agent", "search": tag})
    assert counted.status_code == 200, counted.text
    assert counted.json() == {"total": total, "installs": installs}
    listed = client.get(ITEMS, params={"type": "agent", "search": tag, "limit": 100}).json()
    assert len(listed) == total


def test_the_filters_narrow_it_and_a_page_repeats_nothing(db_session, tag):
    client = _client(db_session, "user")
    assert client.get(f"{ITEMS}/count", params={"type": "recipe", "search": tag}).json() == {"total": 0, "installs": 0}
    assert client.get(f"{ITEMS}/count", params={"search": tag}).json()["total"] == 3
    pages = [client.get(ITEMS, params={"type": "agent", "search": tag, "limit": 1, "offset": at}).json() for at in range(3)]
    assert len({page[0]["id"] for page in pages}) == 3
