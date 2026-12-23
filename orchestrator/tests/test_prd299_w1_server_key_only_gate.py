"""PRD-299 §5.2: only a server key holding mcp:connect reaches POST /api/v1/mcp.

``server_key_only(scope)`` is ``require_workspace_permission_or_server_key``'s server-key half with no
member half: a server key (``ak_srv_``) listing the scope goes through, bound to its workspace, under its
per-key limits; a server key without the scope, a publishable key, a person's session token and no
token at all are each refused, and a caller that is not a server key first meets the per-IP limit
keyed routes apply. Real database, real keys.

The pattern is tests/test_afp_w1_server_key_gate.py (and its limits, tests/test_afp_w1_key_limits.py).
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from core.auth import server_key_gate as gate
from core.auth.scopes import DELIVERABLES_READ, MCP_CONNECT, TASKS_READ, VALID_PERMISSIONS
from tests.helpers_prd299 import drop_workspace, key_request, make_workspace, mint_server_key

PERSONS_TOKEN = "a-persons-session"  # a fake person's session token


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = make_workspace(new_session, "prd299-gate")
    yield ws
    drop_workspace(new_session, ws)


@pytest.fixture
def ceiling(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "SERVER_KEY_REQUESTS_PER_MINUTE", 100)


class _Window:
    """A request window per bucket, as RateLimitStore answers: (allowed, limit, remaining, reset)."""

    def __init__(self):
        self.seen = {}

    def check(self, key_id, limit, window=None, *, quiet=False, label=""):
        count = self.seen.get(key_id, 0)
        self.seen[key_id] = count + 1
        return (count < limit, limit, max(0, limit - count - 1), 42)


def _pass(request, scope=MCP_CONNECT):
    return asyncio.run(gate.server_key_only(scope)(request))


def _not_a_key_is_counted(monkeypatch):
    counted = []
    monkeypatch.setattr(gate, "limit_this_caller", lambda request: counted.append(request))

    async def never(request):
        raise AssertionError("a server-key-only route must not sign anyone else in")

    monkeypatch.setattr(gate, "get_request_context_hybrid", never)
    return counted


def test_the_new_scopes_can_be_given_to_a_key():
    assert {MCP_CONNECT, DELIVERABLES_READ} <= set(VALID_PERMISSIONS)
    assert (MCP_CONNECT, DELIVERABLES_READ) == ("mcp:connect", "deliverables:read")


def test_a_server_key_with_mcp_connect_is_bound_to_its_workspace(new_session, workspace):
    key = mint_server_key(new_session, workspace, (MCP_CONNECT, TASKS_READ))
    ctx = _pass(key_request(key["key"]))
    assert (str(ctx.workspace_id), ctx.auth_type, ctx.api_key_id) == (workspace, "sdk_key", key["id"])
    assert gate.is_server_key(ctx)


@pytest.mark.parametrize("permissions", [(), (TASKS_READ,), ("chat", "tasks:write")])
def test_a_server_key_without_mcp_connect_is_refused(new_session, workspace, permissions):
    key = mint_server_key(new_session, workspace, permissions)
    with pytest.raises(HTTPException) as refused:
        _pass(key_request(key["key"]))
    assert refused.value.status_code == 403


def test_a_publishable_key_is_refused_even_with_mcp_connect(new_session, workspace):
    key = mint_server_key(new_session, workspace, (MCP_CONNECT,), key_type="public")
    assert key["key"].startswith(gate.PUBLISHABLE_KEY_PREFIX)
    with pytest.raises(HTTPException) as refused:
        _pass(key_request(key["key"]))
    assert (refused.value.status_code, refused.value.detail) == (403, gate.PUBLISHABLE_KEY_REFUSED)


def test_a_persons_session_token_is_refused_after_the_per_ip_limit(monkeypatch):
    counted = _not_a_key_is_counted(monkeypatch)
    with pytest.raises(HTTPException) as refused:
        _pass(key_request(PERSONS_TOKEN))
    assert (refused.value.status_code, refused.value.detail) == (403, gate.SERVER_KEY_ONLY_REFUSED)
    assert len(counted) == 1


def test_no_credential_is_told_to_sign_in_with_a_key(monkeypatch):
    counted = _not_a_key_is_counted(monkeypatch)
    with pytest.raises(HTTPException) as refused:
        _pass(key_request(None))
    assert (refused.value.status_code, refused.value.detail) == (401, gate.NO_CREDENTIAL)
    assert len(counted) == 1


def test_a_revoked_or_unknown_key_or_another_workspace_header_is_refused(new_session, workspace):
    import uuid

    from core.services.api_key_service import ApiKeyService

    key = mint_server_key(new_session, workspace, (MCP_CONNECT,))
    with pytest.raises(HTTPException) as mismatch:
        _pass(key_request(key["key"], x_workspace_id=str(uuid.uuid4())))
    s = new_session()
    ApiKeyService.revoke_api_key(s, uuid.UUID(key["id"]), uuid.UUID(workspace))
    s.close()
    with pytest.raises(HTTPException) as revoked:
        _pass(key_request(key["key"]))
    with pytest.raises(HTTPException) as unknown:
        _pass(key_request("ak_srv_" + "0" * 40))
    assert (mismatch.value.status_code, revoked.value.status_code, unknown.value.status_code) == (403, 401, 401)


def test_the_gate_holds_a_key_to_its_requests_a_minute(new_session, workspace, ceiling, monkeypatch):
    key = mint_server_key(new_session, workspace, (MCP_CONNECT,), rate_limit_requests=1)
    window = _Window()
    monkeypatch.setattr("api.widgets.rate_limit.RateLimitStore", lambda: window)
    assert _pass(key_request(key["key"])).api_key_id == key["id"]
    with pytest.raises(HTTPException) as over:
        _pass(key_request(key["key"]))
    assert over.value.status_code == 429 and "1 requests a minute" in over.value.detail


def test_the_gate_carries_the_key_scope_marker_and_no_member_permission():
    from core.auth.workspace_permission import PERMISSION_MARKER_ATTR

    dep = gate.server_key_only(MCP_CONNECT)
    assert getattr(dep, gate.KEY_SCOPE_MARKER_ATTR) == MCP_CONNECT
    assert getattr(dep, PERMISSION_MARKER_ATTR, None) is None
