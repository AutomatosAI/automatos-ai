"""PRD-287 R4: the provider's words about a key are for people who manage keys.

``GET /api/keys`` lists a workspace's keys for every member (the Settings page shows them). Each key's
state (``check_status``, ``checked_at``) is shown to every member; the provider's own words about a
refused key (``check_message``) only to a caller who holds ``workspace:manage``, the permission saving,
testing and removing a key need. Everyone else gets null, never a 403. The permission is asked the way
the codebase asks it inline (``workspace_permission_granted``); the role lookup is answered by a fake
database, as in ``test_prd276_w1a_jobs_routes.py``.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.user_api_keys as uak
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db

WORDS = "Invalid key: Incorrect API key provided: [key]."
CHECKED = datetime(2026, 12, 2, 8, 30)


def _db(role: Optional[str]) -> MagicMock:
    """Answers the role lookup with ``role`` and the key listing with one refused key."""
    db = MagicMock()

    def execute(stmt, params=None):
        result = MagicMock()
        result.fetchone.return_value = (role,) if role and "SELECT wm.role" in str(stmt) else None
        return result

    db.execute.side_effect = execute
    row = SimpleNamespace(id=7, provider="openai", display_name="OpenAI", encrypted_key="stored", is_active=True,
                          last_used_at=None, usage_count=0, created_at=datetime(2026, 11, 1),
                          check_status="refused", checked_at=CHECKED, check_message=WORDS)
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = [row]
    return db


def _listed(role: Optional[str], monkeypatch) -> dict:
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(decrypt=lambda s: "sk-masked-0000000"))
    app = FastAPI()
    app.include_router(uak.router)
    user = UserContext(id=f"u-{role}", email=f"{role}@example.test", system_role="user", clerk_user_id=f"clerk_{role}")
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=uuid.uuid4(), user=user, auth_type="clerk")
    db = _db(role)

    def session():
        yield db

    app.dependency_overrides[get_db] = session
    answer = TestClient(app, raise_server_exceptions=False).get("/api/keys")
    assert answer.status_code == 200, answer.text
    (key,) = answer.json()
    return key


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_one_who_manages_keys_reads_the_providers_words(role, monkeypatch):
    key = _listed(role, monkeypatch)
    assert (key["check_status"], key["check_message"]) == ("refused", WORDS)
    assert key["checked_at"].startswith("2026-12-02T08:30")


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_any_other_member_sees_the_state_and_no_words(role, monkeypatch):
    key = _listed(role, monkeypatch)
    assert (key["check_status"], key["check_message"]) == ("refused", None)
    assert key["checked_at"].startswith("2026-12-02T08:30")
