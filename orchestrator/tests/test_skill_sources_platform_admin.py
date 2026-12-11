"""Git skill sources serve the whole install (api/skills.py).

Importing a git skill source is a platform admin's; deactivating, updating and rolling one back are
too, through the same check, while a manager of one workspace is refused with 403 and the source is
left as it was.

The routes run through a test client on the real router: the database is a stub that answers the
workspace-permission gate's member lookup with a workspace admin's role (the
tests/security/test_prd172_tenant_isolation.py pattern), so the refusal comes from the handler.
"""
from __future__ import annotations

import os
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from core.auth.dependencies import RequestContext, UserContext  # noqa: E402

WORKSPACE = uuid.uuid4()
WORKSPACE_MANAGER = UserContext(id="u-manager", system_role="user", clerk_user_id="clerk-u-manager")
PLATFORM_ADMIN = UserContext(id="u-platform", system_role="super_admin", clerk_user_id="clerk-u-platform")
SOURCES = "/api/v1/skills/sources"


def _ctx(user: UserContext) -> RequestContext:
    return RequestContext(workspace_id=WORKSPACE, user=user, auth_type="clerk")


def _stub_db(found) -> MagicMock:
    """A session whose skill-source queries answer ``found`` and whose member lookup answers admin."""
    db = MagicMock()
    query = MagicMock()
    query.filter.return_value = query
    query.order_by.return_value = query
    query.first.return_value = found
    query.all.return_value = [found]
    db.query.return_value = query
    member = MagicMock()
    member.fetchone.return_value = ("admin",)
    db.execute.return_value = member
    return db


def _client(user: UserContext, db: MagicMock) -> TestClient:
    from api import skills
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    app = FastAPI()
    app.include_router(skills.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: _ctx(user)
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app, raise_server_exceptions=False)


def _git_source() -> SimpleNamespace:
    return SimpleNamespace(id=7, source_name="team-skills", source_type="git", status="active")


@pytest.mark.parametrize("method,path", [
    ("delete", f"{SOURCES}/7"),
    ("post", f"{SOURCES}/7/update"),
    ("post", f"{SOURCES}/7/rollback?commit_sha=abc1234"),
])
def test_a_workspace_manager_cannot_change_a_git_skill_source(method, path):
    source = _git_source()
    db = _stub_db(source)
    resp = getattr(_client(WORKSPACE_MANAGER, db), method)(path)
    assert resp.status_code == 403, resp.text
    assert source.status == "active"
    db.commit.assert_not_called()


def test_a_platform_admin_deactivates_a_git_skill_source():
    source = _git_source()
    resp = _client(PLATFORM_ADMIN, _stub_db(source)).delete(f"{SOURCES}/7")
    assert resp.status_code == 200, resp.text
    assert source.status == "inactive"
