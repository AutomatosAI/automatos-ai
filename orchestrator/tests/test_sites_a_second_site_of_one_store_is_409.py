"""POST /api/sites answers a second Site of one type and store id with 409, not 500.

``sites`` holds one Site per workspace, type and store id (``uq_sites_workspace_type_external``). The database
refuses the second at commit; the route rolls the session back and answers 409 with one plain sentence. The list
route's Shopify heal, when it fails, rolls the session back too, so the list that follows still reads.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

ORCH_ROOT = Path(__file__).resolve().parent.parent
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

STORE = "harbour-coffee.myshopify.com"


class _Session:
    """A stand-in session that records its rollbacks."""

    def __init__(self):
        self.rollbacks = 0

    def query(self, *_args, **_kwargs):
        return MagicMock()

    def rollback(self):
        self.rollbacks += 1


def _client(monkeypatch, session):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import api.sites as sites_mod
    from core.auth.dependencies import RequestContext, UserContext
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    app = FastAPI()
    app.include_router(sites_mod.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=uuid4(), user=UserContext(id="test-user", email="owner@harbour.test"), auth_type="anonymous",
    )

    def _override_db():
        yield session

    app.dependency_overrides[get_db] = _override_db
    return TestClient(app, raise_server_exceptions=False), sites_mod


def test_a_second_site_of_one_type_and_store_is_answered_409_and_the_session_rolled_back(monkeypatch):
    from sqlalchemy.exc import IntegrityError

    session = _Session()
    client, sites_mod = _client(monkeypatch, session)

    def _duplicate(db, **_kwargs):
        raise IntegrityError("INSERT INTO sites", {}, Exception("duplicate key uq_sites_workspace_type_external"))

    monkeypatch.setattr(sites_mod, "create_site", _duplicate)
    resp = client.post("/api/sites", json={"type": "shopify", "display_name": "Harbour Coffee", "external_id": STORE})
    assert resp.status_code == 409, resp.text
    assert resp.json()["detail"] == sites_mod.SITE_EXISTS
    assert session.rollbacks == 1


def test_a_failed_shopify_heal_rolls_the_session_back_and_the_list_still_answers(monkeypatch):
    session = _Session()
    client, sites_mod = _client(monkeypatch, session)

    def _heal_fails(db, workspace):
        raise RuntimeError("the heal could not write")

    monkeypatch.setattr(sites_mod, "ensure_shopify_site_for_workspace", _heal_fails)
    monkeypatch.setattr(sites_mod, "list_sites", lambda db, workspace_id: [])
    resp = client.get("/api/sites")
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"sites": []}
    assert session.rollbacks == 1


def test_the_route_answers_the_sites_actions_own_sentence():
    """One copy of the sentence: the route's 409 reads the one the Sites action answers."""
    import api.sites as sites_mod
    from modules.tools.discovery import site_key_writes

    assert sites_mod.SITE_EXISTS is site_key_writes.SITE_EXISTS
