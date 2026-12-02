"""Regression tests for ``api.skills._assert_admin`` on Enterprise ``session`` callers."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from api.skills import _assert_admin  # noqa: E402
from core.auth.session_lane import SESSION_AUTH_TYPE  # noqa: E402


@pytest.mark.parametrize("auth_type", ["clerk", SESSION_AUTH_TYPE])
@pytest.mark.parametrize("user", [
    SimpleNamespace(system_role="user", role="user"),
    SimpleNamespace(system_role=None, role="member"),
    SimpleNamespace(system_role=None, role=None),
    None,
])
def test_assert_admin_rejects_non_admin_person_lanes(auth_type, user):
    """Non-admin callers on both Clerk and Enterprise session lanes receive 403."""
    ctx = SimpleNamespace(auth_type=auth_type, user=user)
    with pytest.raises(HTTPException) as exc_info:
        _assert_admin(ctx)
    assert exc_info.value.status_code == 403


@pytest.mark.parametrize("auth_type", ["clerk", SESSION_AUTH_TYPE])
@pytest.mark.parametrize("role", ["admin", "super_admin"])
def test_assert_admin_allows_admin_and_super_admin_person_lanes(auth_type, role):
    """Admin and super_admin callers on both Clerk and Enterprise session lanes are allowed."""
    ctx = SimpleNamespace(auth_type=auth_type, user=SimpleNamespace(system_role=role, role=None))
    assert _assert_admin(ctx) is None


@pytest.mark.parametrize("auth_type", ["api_key", "anonymous"])
def test_assert_admin_preserves_service_and_local_lanes(auth_type):
    """Service API keys and local anonymous operator continue to pass through."""
    ctx = SimpleNamespace(auth_type=auth_type, user=None)
    assert _assert_admin(ctx) is None
