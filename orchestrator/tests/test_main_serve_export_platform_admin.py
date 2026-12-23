"""GET /exports/{file_path:path} answers a platform admin only (main.serve_export).

The exports/ folder is the install's, not one workspace's, so a signed-in member of a workspace is
refused with 403 and a platform admin reads the file. The handler runs through a test client with
the dependency it declares; sign-in is stood in for at the shared request-context dependency.

``import main`` is DB-free at import time (tests/test_main_serve_export_path_traversal.py).
"""
from __future__ import annotations

import os
import uuid

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402

MEMBER = UserContext(id="u-member", system_role="user", clerk_user_id="clerk-u-member")
PLATFORM_ADMIN = UserContext(id="u-platform", system_role="super_admin")


@pytest.fixture
def exports_cwd(tmp_path, monkeypatch):
    """An ``exports/`` folder with one file under a scratch working directory (serve_export reads
    ``exports`` relative to it)."""
    (tmp_path / "exports").mkdir()
    (tmp_path / "exports" / "chart.png").write_bytes(b"chart")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _client(user: UserContext) -> TestClient:
    app = FastAPI()
    app.add_api_route("/exports/{file_path:path}", main.serve_export, methods=["GET"])
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=uuid.uuid4(), user=user, auth_type="clerk")
    return TestClient(app, raise_server_exceptions=False)


def test_a_workspace_member_cannot_read_an_export(exports_cwd):
    resp = _client(MEMBER).get("/exports/chart.png")
    assert resp.status_code == 403, resp.text


def test_a_platform_admin_reads_an_export(exports_cwd):
    resp = _client(PLATFORM_ADMIN).get("/exports/chart.png")
    assert resp.status_code == 200, resp.text
    assert resp.content == b"chart"
