"""Unit tests for PRD-296 Wave 4 sandbox status/kill-switch API and direct-auth connection listing."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException

from api.sandboxes import (
    _recent_sandbox_audits,
    _serialize_session,
    destroy_sandbox_session,
    get_sandbox_status,
)


def _ctx(workspace_id=None):
    return SimpleNamespace(workspace_id=workspace_id or uuid4(), user_id=1, role="owner")


def test_serialize_session_omits_internal_container_ref_and_ip():
    now = datetime(2026, 12, 7, 23, 0, tzinfo=timezone.utc)
    row = SimpleNamespace(
        id=uuid4(),
        task_id="TASK-101",
        agent_id=31,
        driver="docker_local",
        status="active",
        repo="acme/demo-webapp",
        branch_prefix="automatos/task-TASK-101",
        image_ref="automatos-demo-sandbox:local",
        egress_mode="git_proxy_only",
        allow_write=True,
        external_ref="container-secret-ref",
        source_ip="172.24.0.9",
        created_at=now,
        expires_at=now,
        destroyed_at=None,
    )
    data = _serialize_session(row)
    assert data["session_id"] == str(row.id)
    assert data["task_id"] == "TASK-101"
    assert data["allow_write"] is True
    assert "external_ref" not in data
    assert "source_ip" not in data


def test_recent_sandbox_audits_filters_metadata_to_allowlist():
    now = datetime(2026, 12, 7, 23, 15, tzinfo=timezone.utc)
    audit_row = SimpleNamespace(
        id=42,
        action="git_proxy_push_denied",
        success=False,
        error_message="ref refs/heads/main is outside prefix",
        audit_metadata={
            "session_id": "abc",
            "repo": "acme/demo-webapp",
            "ref": "refs/heads/main",
            "token": "gtok_never_leak",
            "source_ip": "10.0.0.5",
        },
        created_at=now,
    )
    db = MagicMock()
    db.query.return_value.join.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = [
        audit_row,
    ]
    rows = _recent_sandbox_audits(db, uuid4(), limit=10)
    assert len(rows) == 1
    assert rows[0]["action"] == "git_proxy_push_denied"
    assert rows[0]["success"] is False
    assert rows[0]["metadata"] == {
        "session_id": "abc",
        "repo": "acme/demo-webapp",
        "ref": "refs/heads/main",
    }
    assert "token" not in rows[0]["metadata"]
    assert "source_ip" not in rows[0]["metadata"]


def test_get_sandbox_status_returns_runtime_summary_and_sessions():
    now = datetime(2026, 12, 7, 23, 30, tzinfo=timezone.utc)
    session_row = SimpleNamespace(
        id=uuid4(),
        task_id="TASK-101",
        agent_id=31,
        driver="docker_local",
        status="active",
        repo="acme/demo-webapp",
        branch_prefix="automatos/task-TASK-101",
        image_ref="automatos-demo-sandbox:local",
        egress_mode="git_proxy_only",
        allow_write=True,
        created_at=now,
        expires_at=now,
        destroyed_at=None,
    )
    caps = SimpleNamespace(
        allows_coding_sandboxes=True,
        allowed_sandbox_drivers=frozenset({"docker_local"}),
    )
    with (
        patch("api.sandboxes.editions.current", return_value=caps),
        patch("api.sandboxes.editions.current_name", return_value="local"),
        patch("api.sandboxes.registered_sandbox_drivers", return_value=("docker_local",)),
        patch("api.sandboxes.SandboxManager.list_sessions", return_value=[session_row]),
        patch("api.sandboxes._recent_sandbox_audits", return_value=[]),
        patch("api.sandboxes.config.SANDBOX_ALLOWED_IMAGES", "automatos-demo-sandbox:local,python:3.12"),
        patch("api.sandboxes.config.SANDBOX_DEFAULT_DRIVER", "docker_local"),
        patch("api.sandboxes.config.POLICY_PLANE_MODE", "on"),
        patch("api.sandboxes.config.GIT_PROXY_BASE_URL", "https://auto-git-proxy:8443"),
        patch("api.sandboxes.config.SANDBOX_LOCAL_RUNNER_URL", "http://sandbox-runner:8090"),
    ):
        payload = get_sandbox_status(include_inactive=False, ctx=_ctx(), db=MagicMock())
    assert payload["allows_coding_sandboxes"] is True
    assert payload["edition"] == "local"
    assert payload["allowed_drivers"] == ["docker_local"]
    assert payload["registered_drivers"] == ["docker_local"]
    assert payload["allowed_images"] == ["automatos-demo-sandbox:local", "python:3.12"]
    assert payload["policy_plane_mode"] == "on"
    assert payload["git_proxy_configured"] is True
    assert payload["runner_configured"] is True
    assert len(payload["sessions"]) == 1
    assert payload["sessions"][0]["session_id"] == str(session_row.id)


@pytest.mark.asyncio
async def test_destroy_sandbox_session_rejects_bad_uuid():
    with pytest.raises(HTTPException) as exc:
        await destroy_sandbox_session("not-a-uuid", ctx=_ctx(), db=MagicMock())
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_destroy_sandbox_session_returns_404_when_missing():
    sid = str(uuid4())
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = None
    with patch("api.sandboxes.SandboxManager.destroy_session", new=AsyncMock(return_value=False)):
        with pytest.raises(HTTPException) as exc:
            await destroy_sandbox_session(sid, ctx=_ctx(), db=db)
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_destroy_sandbox_session_returns_502_when_teardown_failed():
    sid = str(uuid4())
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = SimpleNamespace(status="failed")
    with patch("api.sandboxes.SandboxManager.destroy_session", new=AsyncMock(return_value=False)):
        with pytest.raises(HTTPException) as exc:
            await destroy_sandbox_session(sid, ctx=_ctx(), db=db)
    assert exc.value.status_code == 502
    assert "retried" in exc.value.detail


def test_recent_sandbox_audits_keeps_push_ref_names_and_status():
    now = datetime(2026, 12, 7, 23, 20, tzinfo=timezone.utc)
    audit_row = SimpleNamespace(
        id=43,
        action="git_proxy_push",
        success=True,
        error_message=None,
        audit_metadata={
            "repo": "acme/demo-webapp",
            "status": 200,
            "refs": [{"ref": "refs/heads/automatos/task-101-fix", "old_oid": "0000", "new_oid": "abcd"}],
            "shallow_count": 0,
        },
        created_at=now,
    )
    db = MagicMock()
    db.query.return_value.join.return_value.filter.return_value.order_by.return_value.limit.return_value.all.return_value = [
        audit_row,
    ]
    rows = _recent_sandbox_audits(db, uuid4(), limit=10)
    assert rows[0]["metadata"] == {
        "repo": "acme/demo-webapp",
        "status": 200,
        "refs": ["refs/heads/automatos/task-101-fix"],
    }


@pytest.mark.asyncio
async def test_destroy_sandbox_session_succeeds():
    sid = str(uuid4())
    with patch("api.sandboxes.SandboxManager.destroy_session", new=AsyncMock(return_value=True)):
        res = await destroy_sandbox_session(sid, ctx=_ctx(), db=MagicMock())
    assert res == {"destroyed": True, "session_id": sid}


def test_sandbox_routes_reject_missing_workspace_context():
    ctx = SimpleNamespace(workspace_id=None, user_id=1, role="super_admin")
    with pytest.raises(HTTPException) as exc:
        get_sandbox_status(include_inactive=False, ctx=ctx, db=MagicMock())
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_destroy_sandbox_session_rejects_missing_workspace_context():
    ctx = SimpleNamespace(workspace_id=None, user_id=1, role="super_admin")
    with pytest.raises(HTTPException) as exc:
        await destroy_sandbox_session(str(uuid4()), ctx=ctx, db=MagicMock())
    assert exc.value.status_code == 400


def test_partner_pack_connections_lists_direct_auth_and_pack_compatible_flag():
    from api.partner_packs import list_connector_connections

    now = datetime(2026, 12, 7, 23, 30, tzinfo=timezone.utc)
    gh_app = SimpleNamespace(
        id=1, name="org-github-app", is_active=True, test_status="passed",
        test_message="ok", last_tested=now,
    )
    mtls = SimpleNamespace(
        id=2, name="corp-mtls", is_active=True, test_status=None,
        test_message=None, last_tested=None,
    )
    db = MagicMock()
    db.query.return_value.join.return_value.filter.return_value.order_by.return_value.all.return_value = [
        (gh_app, "github_app", "GitHub App"),
        (mtls, "mtls_client_cert", "mTLS Client Certificate"),
    ]
    with patch("api.partner_packs.partner_tools_enabled", return_value=True):
        res = list_connector_connections(ctx=_ctx(), db=db)
    assert len(res["connections"]) == 2
    assert res["connections"][0]["pack_compatible"] is True
    assert res["connections"][1]["pack_compatible"] is False
    assert res["connections"][1]["driver"] == "mtls_client_cert"


def test_partner_pack_connections_rejects_missing_workspace_context():
    from api.partner_packs import list_connector_connections

    ctx = SimpleNamespace(workspace_id=None, user_id=1, role="super_admin")
    with patch("api.partner_packs.partner_tools_enabled", return_value=True):
        with pytest.raises(HTTPException) as exc:
            list_connector_connections(ctx=ctx, db=MagicMock())
    assert exc.value.status_code == 400


def test_unwrap_sandbox_call_handles_platform_execute_wrapper():
    from modules.tools.sandbox_tools import _unwrap_sandbox_call

    direct = _unwrap_sandbox_call("sandbox_create", {"tool_name": "sandbox_create", "parameters": {"repo": "a/b"}})
    assert direct is not None and direct[0] == "sandbox_create"

    wrapped = _unwrap_sandbox_call(
        "platform_execute",
        {
            "tool_name": "platform_execute",
            "parameters": {"action": "sandbox_create", "params": {"repo": "acme/demo-webapp", "task_id": "T-1"}},
        },
    )
    assert wrapped is not None
    assert wrapped[0] == "sandbox_create"
    assert wrapped[1]["parameters"] == {"repo": "acme/demo-webapp", "task_id": "T-1"}

    empty_params = _unwrap_sandbox_call(
        "platform_execute",
        {
            "tool_name": "platform_execute",
            "parameters": {"action": "sandbox_create", "params": {}, "repo": "acme/demo-webapp", "task_id": "T-2"},
        },
    )
    assert empty_params is not None
    assert empty_params[1]["parameters"] == {"repo": "acme/demo-webapp", "task_id": "T-2"}

    merged = _unwrap_sandbox_call(
        "platform_execute",
        {
            "tool_name": "platform_execute",
            "parameters": {"action": "sandbox_create", "params": {"repo": "acme/demo-webapp"}, "task_id": "T-3"},
        },
    )
    assert merged is not None
    assert merged[1]["parameters"] == {"repo": "acme/demo-webapp", "task_id": "T-3"}

    other = _unwrap_sandbox_call(
        "platform_execute",
        {"tool_name": "platform_execute", "parameters": {"action": "list_agents", "params": {}}},
    )
    assert other is None
