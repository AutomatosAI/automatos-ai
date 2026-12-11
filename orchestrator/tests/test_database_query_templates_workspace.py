"""The query template list answers the caller's own templates and the shared ones
(api/database_knowledge.py, GET /api/knowledge/sources/database/templates/list).

A template of no source is shared by every workspace; a template of a source belongs to that
source's workspace and is listed to that workspace only. The list asks for knowledge:read, as running
a template does. The list itself is read against real Postgres; it skips cleanly when no Postgres is
reachable (CI runs it).
"""
from __future__ import annotations

import os
import uuid
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, text

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.database.database import get_database_url  # noqa: E402

pytestmark = pytest.mark.integration

TEMPLATES = "/api/knowledge/sources/database/templates/list"
PLATFORM_ADMIN = UserContext(id="u-platform", system_role="super_admin")
NOT_A_MEMBER = UserContext(id="u-visitor", system_role="user", clerk_user_id="clerk-u-visitor")


@pytest.fixture(scope="module")
def engine():
    try:
        eng = create_engine(get_database_url(), pool_pre_ping=True)
        with eng.connect() as c:
            for tbl in ("workspaces", "database_knowledge_sources", "database_query_templates"):
                c.execute(text(f"SELECT 1 FROM {tbl} LIMIT 1"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"the query template suite needs a reachable Postgres: {exc}")
    yield eng
    eng.dispose()


def _workspace_with_source(s, name: str) -> tuple:
    ws = str(uuid.uuid4())
    s.execute(text("INSERT INTO workspaces (id, name, is_active) VALUES (CAST(:id AS uuid), :name, true)"),
              {"id": ws, "name": name})
    source_id = s.execute(text(
        "INSERT INTO database_knowledge_sources (workspace_id, tenant_id, name, credential_id, dialect) "
        "VALUES (CAST(:ws AS uuid), 1, :name, 1, 'postgresql') RETURNING id"), {"ws": ws, "name": name}).scalar()
    return ws, source_id


def _template(s, dialect: str, name: str, source_id) -> None:
    s.execute(text(
        "INSERT INTO database_query_templates (source_id, dialect, name, natural_language, is_featured) "
        "VALUES (:source_id, :dialect, :name, 'how many orders this week', true)"),
        {"source_id": source_id, "dialect": dialect, "name": name})


@pytest.fixture
def templates(new_session):
    """A shared template, one of this workspace's source and one of another workspace's, all featured,
    under a dialect of their own so no other row reaches the list."""
    dialect = f"test-{uuid.uuid4().hex[:8]}"
    s = new_session()
    own_ws, own_source = _workspace_with_source(s, "query-templates-own")
    other_ws, other_source = _workspace_with_source(s, "query-templates-other")
    for name, source_id in (("shared", None), ("own", own_source), ("other", other_source)):
        _template(s, dialect, name, source_id)
    s.commit()
    yield {"dialect": dialect, "workspace": uuid.UUID(own_ws)}
    sweep = new_session.sweep()
    sweep.execute(text("DELETE FROM database_query_templates WHERE dialect = :d"), {"d": dialect})
    for sql in ("DELETE FROM database_knowledge_sources WHERE workspace_id IN (CAST(:a AS uuid), CAST(:b AS uuid))",
                "DELETE FROM workspaces WHERE id IN (CAST(:a AS uuid), CAST(:b AS uuid))"):
        sweep.execute(text(sql), {"a": own_ws, "b": other_ws})
    sweep.commit()


def _client(ctx: RequestContext, db) -> TestClient:
    from api import database_knowledge
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    app = FastAPI()
    app.include_router(database_knowledge.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app, raise_server_exceptions=False)


def test_the_template_list_answers_the_shared_templates_and_the_workspaces_own(new_session, templates):
    ctx = RequestContext(workspace_id=templates["workspace"], user=PLATFORM_ADMIN, auth_type="clerk")
    resp = _client(ctx, new_session()).get(TEMPLATES, params={"dialect": templates["dialect"]})
    assert resp.status_code == 200, resp.text
    assert sorted(t["name"] for t in resp.json()) == ["own", "shared"]


def test_a_caller_who_is_not_a_member_of_the_workspace_cannot_list_templates():
    db = MagicMock()
    no_row = MagicMock()
    no_row.fetchone.return_value = None
    db.execute.return_value = no_row
    ctx = RequestContext(workspace_id=uuid.uuid4(), user=NOT_A_MEMBER, auth_type="clerk")
    resp = _client(ctx, db).get(TEMPLATES)
    assert resp.status_code == 403, resp.text
