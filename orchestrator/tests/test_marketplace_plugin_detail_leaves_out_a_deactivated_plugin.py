"""GET /api/marketplace/plugins/{plugin_id}: a deactivated plugin reads as not found to a member, as on the content route.

The real router on a mini FastAPI app over one uncommitted Postgres session (rows flushed, rolled back at the end),
the request context a stand-in; the object store's manifest read is patched. Before the fix the detail route held a
member only to ``approval_status == 'approved'``, so an approved plugin an admin deactivated still answered whole,
its source address and manifest included, while ``/{plugin_id}/content`` answered 404 for it.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.marketplace_plugins as plugins_api
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.marketplace_plugins import MarketplacePlugin

SOURCE = "https://example.invalid/plugins/front-desk.git"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def shop(new_session, monkeypatch):
    from core.services.marketplace_s3 import MarketplaceS3Service

    async def get_manifest(_self, slug, version):
        return {"contents": {"skills": ["greet-guests.md"]}}

    monkeypatch.setattr(MarketplaceS3Service, "get_manifest", get_manifest)
    db = new_session()
    state = NS(db=db, ctx=NS(user=NS(system_role="user")), tag=uuid.uuid4().hex[:10])
    app = FastAPI()
    app.include_router(plugins_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: state.ctx
    state.client = TestClient(app)
    try:
        yield state
    finally:
        new_session.sweep().close()  # rolls the flushed rows back: nothing was committed


def _plugin(shop, suffix, active):
    plugin = MarketplacePlugin(slug=f"detail-{shop.tag}-{suffix}", name=f"Front desk {suffix}", version="1.0.0",
                               approval_status="approved", is_active=active, source_url=SOURCE)
    shop.db.add(plugin)
    shop.db.flush()
    return str(plugin.id)


def test_a_member_reads_an_active_plugin_and_not_a_deactivated_one(shop):
    active, deactivated = _plugin(shop, "on", True), _plugin(shop, "off", False)

    shown = shop.client.get(f"/api/marketplace/plugins/{active}")
    assert shown.status_code == 200, shown.text
    assert shown.json()["source_url"] == SOURCE

    hidden = shop.client.get(f"/api/marketplace/plugins/{deactivated}")
    assert hidden.status_code == 404                                   # before: 200 with its source address
    assert hidden.json() == {"detail": "Plugin not found"}
    assert shop.client.get(f"/api/marketplace/plugins/{deactivated}/content").status_code == 404


def test_an_admin_still_reads_a_deactivated_plugin_for_review(shop):
    deactivated = _plugin(shop, "off", False)
    shop.ctx = NS(user=NS(system_role="admin"))

    shown = shop.client.get(f"/api/marketplace/plugins/{deactivated}")
    assert shown.status_code == 200, shown.text
    assert shown.json()["is_active"] is False
