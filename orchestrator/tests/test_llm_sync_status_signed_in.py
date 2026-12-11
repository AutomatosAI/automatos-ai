"""The model catalogue's sync status asks for a signed-in caller, as the catalogue does
(api/llm_marketplace.py, GET /api/marketplace/llm/sync/status).

The routes run through a test client on the real router. Sign-in is stood in for at the shared
request-context dependency: refused for the first test, a workspace member for the second. The
last-synced read is stood in for so no database is needed.
"""
from __future__ import annotations

import os
import uuid
from unittest.mock import MagicMock

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from core.auth.dependencies import RequestContext, UserContext  # noqa: E402

SYNC_STATUS = "/api/marketplace/llm/sync/status"
MEMBER = UserContext(id="u-member", system_role="user", clerk_user_id="clerk-u-member")


def _not_signed_in():
    raise HTTPException(status_code=401, detail="Sign in to continue")


def _client(context_dependency) -> TestClient:
    from api import llm_marketplace
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    app = FastAPI()
    app.include_router(llm_marketplace.router)
    app.dependency_overrides[get_request_context_hybrid] = context_dependency
    app.dependency_overrides[get_db] = lambda: MagicMock()
    return TestClient(app, raise_server_exceptions=False)


def test_the_sync_status_refuses_a_caller_who_is_not_signed_in():
    resp = _client(_not_signed_in).get(SYNC_STATUS)
    assert resp.status_code == 401, resp.text


def test_a_signed_in_caller_reads_the_sync_status(monkeypatch):
    from core.services import provider_catalog_sync

    monkeypatch.setattr(provider_catalog_sync.ProviderCatalogSync, "last_synced", lambda self: {"openrouter": None})
    member = RequestContext(workspace_id=uuid.uuid4(), user=MEMBER, auth_type="clerk")
    resp = _client(lambda: member).get(SYNC_STATUS)
    assert resp.status_code == 200, resp.text
    assert resp.json()["last_synced"] == {"openrouter": None}
