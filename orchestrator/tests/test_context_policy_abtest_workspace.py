"""The context policy A/B flag is kept per workspace (api/context_policy.py).

A workspace that sets the flag for a pair of policies reads its own choice back; another workspace
reading the same pair still reads the default, "A". The routes run through a test client on the real
router; the flag store is emptied for each test.
"""
from __future__ import annotations

import os
import uuid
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

SETTING_WORKSPACE = uuid.uuid4()
OTHER_WORKSPACE = uuid.uuid4()
PLATFORM_ADMIN = UserContext(id="u-platform", system_role="super_admin")
MEMBER = UserContext(id="u-member", system_role="user", clerk_user_id="clerk-u-member")
PAIR = {"policy_a": "short-answers", "policy_b": "long-answers"}


@pytest.fixture(autouse=True)
def _empty_flags(monkeypatch):
    from api import context_policy

    monkeypatch.setattr(context_policy, "_active_variants", {})


def _client(workspace: uuid.UUID, user: UserContext) -> TestClient:
    from api import context_policy
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    app = FastAPI()
    app.include_router(context_policy.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=workspace, user=user, auth_type="clerk")
    app.dependency_overrides[get_db] = lambda: MagicMock()
    return TestClient(app)


def _read(workspace: uuid.UUID) -> str:
    resp = _client(workspace, MEMBER).get("/api/policy/abtest/get", params=PAIR)
    assert resp.status_code == 200, resp.text
    return resp.json()["active"]


def test_a_workspace_reads_back_the_ab_flag_it_set():
    resp = _client(SETTING_WORKSPACE, PLATFORM_ADMIN).post("/api/policy/abtest/set", json={**PAIR, "active": "B"})
    assert resp.status_code == 200, resp.text
    assert _read(SETTING_WORKSPACE) == "B"


def test_another_workspace_still_reads_the_default_ab_flag():
    resp = _client(SETTING_WORKSPACE, PLATFORM_ADMIN).post("/api/policy/abtest/set", json={**PAIR, "active": "B"})
    assert resp.status_code == 200, resp.text
    assert _read(OTHER_WORKSPACE) == "A"
