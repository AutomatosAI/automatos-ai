"""The database cache statistics are the caller's own workspace's (api/database_knowledge.py,
GET /api/knowledge/sources/database/cache/stats).

The schema cache counts its hits and misses under the workspace's id; the statistics route reads
them under the same key, and a tenant named in the query is not read. The cache service is a
stand-in that records the key it was asked for, so no Redis is needed.
"""
from __future__ import annotations

import os
import uuid
from types import SimpleNamespace

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from core.auth.dependencies import RequestContext, UserContext  # noqa: E402

WORKSPACE = uuid.uuid4()
MEMBER = UserContext(id="u-member", system_role="user", clerk_user_id="clerk-u-member")


def test_the_cache_statistics_are_read_under_the_callers_workspace(monkeypatch):
    from api import database_knowledge
    from core.auth.hybrid import get_request_context_hybrid

    asked = []
    cache = SimpleNamespace(get_cache_stats=lambda key: asked.append(key) or {"schema_cache_hits": 3})
    monkeypatch.setattr(database_knowledge, "get_services", lambda: (None, cache, None))
    app = FastAPI()
    app.include_router(database_knowledge.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=WORKSPACE, user=MEMBER, auth_type="clerk")

    resp = TestClient(app).get("/api/knowledge/sources/database/cache/stats", params={"tenant_id": 1})

    assert resp.status_code == 200, resp.text
    assert resp.json() == {"schema_cache_hits": 3}
    assert asked == [str(WORKSPACE)]
