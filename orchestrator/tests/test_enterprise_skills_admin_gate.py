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

from api.skill_source_view import ADMIN_LANES  # noqa: E402
from api.skills import _assert_admin  # noqa: E402
from core.auth.device import DEVICE_AUTH_TYPE  # noqa: E402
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


@pytest.mark.parametrize("auth_type, user", [
    ("sdk_key", SimpleNamespace(system_role="service", role="service")),
    (DEVICE_AUTH_TYPE, SimpleNamespace(system_role="user", role=None)),
    ("a_lane_added_later", SimpleNamespace(system_role=None, role=None)),
    ("a_lane_added_later", None),
])
def test_assert_admin_refuses_every_other_lane_without_an_admin_role(auth_type, user):
    """A server key, a paired device of a person who is no admin, and any lane this check does
    not name are refused: only the lanes in ADMIN_LANES pass by the lane alone."""
    ctx = SimpleNamespace(auth_type=auth_type, user=user)
    with pytest.raises(HTTPException) as exc_info:
        _assert_admin(ctx)
    assert exc_info.value.status_code == 403


def test_assert_admin_allows_the_operators_paired_device():
    """A paired device carries its person's role, so the operator's device passes as the operator does."""
    ctx = SimpleNamespace(auth_type=DEVICE_AUTH_TYPE, user=SimpleNamespace(system_role="super_admin", role=None))
    assert _assert_admin(ctx) is None


def test_the_lanes_that_pass_by_themselves_are_the_admin_key_and_the_anonymous_lane():
    """The closed list: a lane joins it only by a change to this line."""
    assert ADMIN_LANES == ("api_key", "anonymous")
