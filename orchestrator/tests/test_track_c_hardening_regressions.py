"""Track C Round-2 AppSec & SRE hardening regression tests."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import cli_hosts as cli_hosts_api
from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.credentials.service import CredentialStore
from core.database.database import SessionLocal, get_db
from core.models.cli_hosts import CliHost
from core.models.core import Agent, BoardTask, User
from core.models.credentials import Credential, CredentialCreate, CredentialType
from core.models.sandbox_sessions import STATUS_ACTIVE, STATUS_EXPIRED, SandboxSession
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from modules.tools.execution.sandbox_key_rules import key_rule
from services import cli_host_service as host_svc
from services.git_proxy.grants import IssuedGitGrant
from services.sandbox.byo_credentials import list_configured_byo_drivers
from services.sandbox.drivers.byo_cloudflare_sandbox import ByoCloudflareSandboxDriver
from services.sandbox.drivers.byo_docker_sbx import (
    ByoDockerSbxDriver,
    _allowed_egress_hosts,
    build_clean_subprocess_env,
)
from services.sandbox.manager import (
    _bind_driver_for_workspace,
    register_sandbox_driver,
    resolve_active_driver,
)
from services.sandbox.protocol import (
    EXEC_JOB_TERMINAL_STATUSES,
    SandboxError,
    SandboxHandle,
    SandboxPolicyError,
    SandboxSpec,
)
from services.sandbox.reaper import reap_expired_sessions


@pytest.fixture()
def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.rollback()
        db.close()


def _fake_grant() -> IssuedGitGrant:
    return IssuedGitGrant(
        grant_id="grant-r2",
        token="gtok_" + "HardeningGrantToken999",
        remote_url="https://x-access-token:gtok_" + "HardeningGrantToken999@git-proxy.example/git/grant-r2/acme/demo.git",
        repo="acme/demo",
        allowed_branch_prefix="automatos/task-99-",
        allow_write=True,
        allow_delete=False,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
    )


def _seed_ws(db):
    ws = Workspace(id=uuid4(), name="Track C Hardening", slug=f"tc-hard-{uuid4().hex[:8]}")
    db.add(ws)
    db.flush()
    out = {}
    for key, role in (("owner", "owner"), ("dev_a", "editor"), ("dev_b", "editor")):
        u = User(
            clerk_user_id=f"user_tch_{key}_{uuid4().hex[:8]}",
            email=f"{key}_{uuid4().hex[:6]}@example.test",
            username=f"{key}_{uuid4().hex[:6]}",
            is_active=True,
        )
        db.add(u)
        db.flush()
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=u.id, role=role, is_active=True))
        out[key] = u
    db.commit()
    return ws, out["owner"], out["dev_a"], out["dev_b"]


def _cli_client(db, ws_id, user):
    app = FastAPI()
    app.include_router(cli_hosts_api.router)
    app.dependency_overrides[get_db] = lambda: db
    ctx = RequestContext(
        auth_type="jwt",
        workspace_id=ws_id,
        user=SimpleNamespace(id=user.id, clerk_user_id=user.clerk_user_id, email=user.email) if user else None,
    )
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Docker BYO driver hardening: validation, workdir, shared jobs, egress
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_docker_byo_validation_shared_jobs_workdir_and_egress(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "SANDBOX_MIRROR_ALLOWLIST", "", raising=False)
    custom_secret = "opaque-docker-secret-xyz987"
    seen_workdirs = []

    async def fake_runner(argv, env, timeout_s, stdin_bytes):
        assert "DOCKER_HOST" not in env
        assert env.get("HOME", "").endswith("atm-sbx-") or "atm-sbx-" in env.get("HOME", "")
        if "--workdir" in argv:
            seen_workdirs.append(argv[argv.index("--workdir") + 1])
        return 0, f"output with {custom_secret}", ""

    base = ByoDockerSbxDriver(runner_fn=fake_runner)
    bound_a = base.for_workspace_credential({"mode": "cloud", "token": custom_secret})
    bound_b = base.for_workspace_credential({"mode": "cloud", "token": custom_secret})
    other_tenant = base.for_workspace_credential({"mode": "cloud", "token": "other-tenant-secret-123"})

    handle = await bound_a.create_session(SandboxSpec("sess-r2", str(uuid4()), "T-1", "python:3.12-slim"))
    res = await bound_a.exec(handle, ["echo", "hi"], cwd="repo")
    assert custom_secret not in res.stdout
    await bound_a.exec(handle, ["echo", "hi"], cwd=".")
    assert seen_workdirs == ["/workspace/repo", "/workspace/repo"]

    # Shared job registry works across re-bound instances for same tenant, blocks cross-tenant
    job = await bound_a.start_exec(handle, ["echo", "ok"])
    await asyncio.sleep(0.05)
    with pytest.raises(SandboxError, match="Unknown sandbox exec job_id"):
        await other_tenant.poll_exec(handle, job.job_id)
    polled = await bound_b.poll_exec(handle, job.job_id)
    assert polled.status == "completed" and polled.status in EXEC_JOB_TERMINAL_STATUSES

    # Option & ref injection rejections
    with pytest.raises(SandboxPolicyError, match="image_ref"):
        await bound_a.create_session(SandboxSpec("sess-bad", str(uuid4()), "T-1", "--privileged"))
    with pytest.raises(SandboxError, match="base_ref"):
        await bound_a.sync_repo(handle, _fake_grant(), base_ref="--upload-pack=evil")
    bad_handle = SandboxHandle("s", "byo_docker_sbx", "--all", None, "/workspace/repo")
    with pytest.raises(SandboxError, match="external_ref"):
        await bound_a.destroy_session(bad_handle)

    # Egress mode 'none' allows zero hosts; mirror_allowlist respects allow_public_registries=False
    assert _allowed_egress_hosts(SandboxSpec("s", str(uuid4()), "T-1", "python:3.12", egress_mode="none", git_proxy_url="https://git.example")) == ()
    assert _allowed_egress_hosts(
        SandboxSpec("s", str(uuid4()), "T-1", "python:3.12", egress_mode="mirror_allowlist", allow_public_registries=False, package_mirror_url="https://mirror.internal/simple"),
    ) == ("mirror.internal",)

    # Cloud subprocess env drops DOCKER_HOST / DOCKER_CONFIG
    env_cloud = build_clean_subprocess_env(
        {"token": custom_secret},
        base_env={"PATH": "/usr/bin", "DOCKER_HOST": "unix:///var/run/docker.sock", "DOCKER_CONFIG": "/root/.docker"},
        cloud_mode=True,
    )
    assert "DOCKER_HOST" not in env_cloud and "DOCKER_CONFIG" not in env_cloud


# ---------------------------------------------------------------------------
# 2. Cloudflare BYO driver hardening: ref injection, redirects, 404, URL checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cloudflare_byo_ref_injection_redirects_404_and_url_checks(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    for bad_cred in (
        {"worker_url": "https://w.example?q=1", "api_token": "tok-123456"},
        {"worker_url": "https://w.example:8443", "api_token": "tok-123456"},
        {"worker_url": "https://w.example/a/../b", "api_token": "tok-123456"},
        {"worker_url": "https://w.example", "api_token": "tok\r\nX-Inject: 1"},
    ):
        drv = ByoCloudflareSandboxDriver(credential_data=bad_cred)
        with pytest.raises(SandboxPolicyError):
            await drv.create_session(SandboxSpec("s1", str(uuid4()), "T-1", "cf-default"))

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    opaque_token = "OpaqueCfSecretToken999"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sessions":
            if request.headers.get("X-Cloudflare-Account-Id") == "bad-ref":
                return httpx.Response(200, json={"session_id": "s1", "external_ref": "../../admin"})
            if request.headers.get("X-Cloudflare-Account-Id") == "redirect":
                return httpx.Response(302, headers={"Location": "http://169.254.169.254/"})
            return httpx.Response(200, json={"session_id": "s1", "external_ref": "cf-good-1"})
        if request.method == "DELETE":
            return httpx.Response(404, json={"error": "gone"})
        if request.url.path.endswith("/exec"):
            return httpx.Response(500, text=f"crash {opaque_token}")
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handler)
    bad_ref_drv = ByoCloudflareSandboxDriver(
        credential_data={"worker_url": "http://127.0.0.1:8787", "api_token": opaque_token, "account_id": "bad-ref"},
        transport=transport,
    )
    with pytest.raises(SandboxError, match="external_ref"):
        await bad_ref_drv.create_session(SandboxSpec("s1", str(uuid4()), "T-1", "cf-default"))

    redir_drv = ByoCloudflareSandboxDriver(
        credential_data={"worker_url": "http://127.0.0.1:8787", "api_token": opaque_token, "account_id": "redirect"},
        transport=transport,
    )
    with pytest.raises(SandboxError, match="HTTP 302"):
        await redir_drv.create_session(SandboxSpec("s1", str(uuid4()), "T-1", "cf-default"))

    good_drv = ByoCloudflareSandboxDriver(
        credential_data={"worker_url": "http://127.0.0.1:8787", "api_token": opaque_token, "account_id": "ok"},
        transport=transport,
    )
    handle = await good_drv.create_session(SandboxSpec("s1", str(uuid4()), "T-1", "cf-default"))
    with pytest.raises(SandboxError) as exc_info:
        await good_drv.exec(handle, ["ls"])
    assert opaque_token not in str(exc_info.value)
    # DELETE 404 is idempotent (no infinite reaper retry!)
    await good_drv.destroy_session(handle)


# ---------------------------------------------------------------------------
# 3. BYO credential expiry, default selection, reaper isolation & server keys
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_byo_expiry_reaper_isolation_default_selection_and_key_rules(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "SANDBOX_DEFAULT_DRIVER", "")
    ws_a, owner_a, _, _ = _seed_ws(db_session)
    ws_b, _, _, _ = _seed_ws(db_session)

    # _bind_driver_for_workspace fails closed without workspace context
    with pytest.raises(SandboxPolicyError, match="requires workspace context"):
        _bind_driver_for_workspace(ByoDockerSbxDriver(), db=None, workspace_id=None)

    ctype = db_session.query(CredentialType).filter(CredentialType.name == "docker_sandboxes").first()
    if ctype is None:
        ctype = CredentialType(
            name="docker_sandboxes", display_name="Docker Sandboxes", category="sandbox",
            schema_definition=[{"name": "token", "type": "password", "required": True}], is_active=True,
        )
        db_session.add(ctype)
        db_session.commit()

    cred = CredentialStore(db_session).create_credential(
        CredentialCreate(
            name="ws-a-docker", credential_type_id=ctype.id, environment="production",
            credential_data={"token": "dckr_pat_" + "ReaperTest98765", "mode": "cloud"},
        ),
        user_id=str(owner_a.id),
        workspace_id=ws_a.id,
    )
    destroyed_refs: list[str] = []

    async def _spy_runner(argv, _env, _timeout, _stdin):
        if "rm" in argv:
            destroyed_refs.append(argv[-1])
        return 0, "", ""

    register_sandbox_driver(ByoCloudflareSandboxDriver())
    register_sandbox_driver(ByoDockerSbxDriver(sbx_binary="/usr/bin/sbx", runner_fn=_spy_runner))

    # Default selection picks ws_a's configured driver (byo_docker_sbx), not alphabetical byo_cloudflare_sandbox
    chosen = resolve_active_driver(db=db_session, workspace_id=ws_a.id)
    assert chosen.driver_name == "byo_docker_sbx"

    # Server-key parity: ws_a (BYO configured) clears edition/world check; ws_b (unconfigured, 0 sessions) refused
    assert await key_rule(db_session, ws_a.id, "sandbox_create", {"task_id": "T-1", "image_ref": "python:3.12"}) is None
    assert await key_rule(db_session, ws_b.id, "sandbox_create", {"task_id": "T-1", "image_ref": "python:3.12"}) is not None
    assert await key_rule(db_session, ws_b.id, "sandbox_list", {}) is not None

    # Expire ws_a's BYO credential -> excluded from list_configured_byo_drivers,
    # sandbox_list stays open for ws_a because it has an existing session, and reaper keeps STATUS_FAILED for retry
    db_cred = db_session.query(Credential).filter(Credential.id == cred.id).first()
    db_cred.expires_at = datetime.utcnow() - timedelta(minutes=5)
    expired_row = SandboxSession(
        workspace_id=ws_a.id, task_id="T-EXP", driver="byo_docker_sbx", external_ref="atm-exp-1",
        status=STATUS_ACTIVE, image_ref="python:3.12", egress_mode="proxy_only",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=2),
    )
    db_session.add(expired_row)
    db_session.commit()

    assert list_configured_byo_drivers(db_session, ws_a.id) == []
    assert await key_rule(db_session, ws_a.id, "sandbox_list", {}) is None
    await reap_expired_sessions(db_session)
    db_session.refresh(expired_row)
    assert expired_row.status == "failed" and destroyed_refs == []

    # Restore credential -> next reaper pass destroys external sandbox and finalizes STATUS_EXPIRED
    db_cred.expires_at = datetime.utcnow() + timedelta(hours=1)
    db_session.commit()
    report2 = await reap_expired_sessions(db_session)
    db_session.refresh(expired_row)
    assert report2["reaped"] >= 1 and expired_row.status == STATUS_EXPIRED and destroyed_refs == ["atm-exp-1"]


# ---------------------------------------------------------------------------
# 4. Remote cli-host multi-person fail-closed, visibility, demotion & revocation
# ---------------------------------------------------------------------------


def test_remote_cli_host_fail_closed_visibility_demotion_and_session_revocation(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "CLI_RUNTIME_ENABLED", False)
    monkeypatch.setattr(config, "REMOTE_CLI_HOST_ENABLED", True)
    monkeypatch.setattr(host_svc, "_blocked_pending_approval", lambda _db, _t: False)

    assert editions.cli_runtime_active(config) is True

    ws, owner, dev_a, dev_b = _seed_ws(db_session)
    c_a = _cli_client(db_session, ws.id, dev_a)
    c_b = _cli_client(db_session, ws.id, dev_b)
    c_nouser = _cli_client(db_session, ws.id, None)

    # Non-user principal cannot pair on multi-person SaaS
    assert c_nouser.post("/api/v1/cli-hosts/pairing-codes", json={"name": "anon-host"}).status_code == 403

    r_code = c_a.post("/api/v1/cli-hosts/pairing-codes", json={"name": "dev-a-box"})
    assert r_code.status_code == 200
    assert "automatos-cli-host" in r_code.json()["pair_command"]
    assert "--url " in r_code.json()["pair_command"] and "--backend" not in r_code.json()["pair_command"]
    host_id = r_code.json()["host_id"]
    r_pair = c_a.post(
        "/api/v1/cli-hosts/pair",
        json={"code": r_code.json()["code"], "capabilities": {"providers": ["antigravity"], "allow_dirs": ["/Users/deva/secret"]}},
    )
    token = r_pair.json()["token"]
    headers = {cli_hosts_api.HOST_TOKEN_HEADER: token}

    # POST /sessions is 403 on SaaS; /health, /workspace-check, /settings hide dev_a's private host from dev_b
    assert c_b.post("/api/v1/cli-hosts/sessions", json={"agent_id": 1, "chat_id": "c1"}).status_code == 403
    assert c_b.get("/api/v1/cli-hosts/health").json()["paired_hosts"] == 0
    assert c_a.get("/api/v1/cli-hosts/health").json()["paired_hosts"] == 1
    assert c_b.get("/api/v1/cli-hosts/workspace-check?path=/Users/deva/secret").json()["allowed_roots"] == []
    assert c_b.get("/api/v1/cli-hosts/settings").json()["host_allowed_roots"] == []

    # Cross-type created_by_id collision rejected; Clerk user_id accepted
    agent = Agent(
        workspace_id=ws.id, name=f"agy-{uuid4().hex[:6]}", agent_type="custom", status="active",
        configuration={"runtime": "cli", "provider": "antigravity"},
    )
    db_session.add(agent)
    db_session.flush()
    agent_created = BoardTask(
        workspace_id=ws.id, title="Agent task colliding id", status="assigned", source_type="user",
        assigned_agent_id=agent.id, owner_user_id=None, created_by_type="agent", created_by_id=str(dev_a.id),
    )
    clerk_created = BoardTask(
        workspace_id=ws.id, title="Clerk user task", status="assigned", source_type="user",
        assigned_agent_id=agent.id, owner_user_id=None, created_by_type="user", created_by_id=dev_a.clerk_user_id,
    )
    db_session.add_all([agent_created, clerk_created])
    db_session.commit()

    claimed = c_a.post(f"/api/v1/cli-hosts/{host_id}/claim", json={"limit": 5}, headers=headers).json()["tasks"]
    assert [t["task_id"] for t in claimed] == [clerk_created.id]
    session_token = claimed[0]["session_token"]
    assert host_svc.resolve_session_token(db_session, session_token) is not None

    # Demote dev_a to viewer -> require_cli_host refuses (403), session_token immediately invalidated, heartbeat marks stale
    mem_a = db_session.query(WorkspaceMember).filter(WorkspaceMember.workspace_id == ws.id, WorkspaceMember.user_id == dev_a.id).first()
    mem_a.role = "viewer"
    db_session.commit()
    assert c_a.post(f"/api/v1/cli-hosts/{host_id}/claim", json={"limit": 1}, headers=headers).status_code == 403
    assert host_svc.resolve_session_token(db_session, session_token) is None
    host_row = db_session.query(CliHost).filter(CliHost.id == host_id).first()
    hb = host_svc.record_heartbeat(db_session, host_row, None, [{"task_id": clerk_created.id}])
    assert clerk_created.id in hb["stale"]

    # Restore role, then orphan owner_user_id=None -> claim_for_host fails closed (never workspace-wide!)
    mem_a.role = "editor"
    host_row.owner_user_id = None
    db_session.commit()
    assert host_svc.claim_for_host(db_session, host_row, limit=5) == {"tasks": [], "parked": []}
    assert host_svc.list_hosts(db_session, ws.id, viewer_user_id=None, is_admin=False) == []

    # Revoking host clears in-flight session_token_sha256 and expires lease_until immediately
    host_row.owner_user_id = dev_a.id
    db_session.commit()
    db_session.refresh(clerk_created)
    assert host_svc.SESSION_TOKEN_HASH_KEY in (clerk_created.runtime_ref or {})
    host_svc.revoke_host(db_session, host_row)
    db_session.refresh(clerk_created)
    assert host_svc.SESSION_TOKEN_HASH_KEY not in (clerk_created.runtime_ref or {})
    assert clerk_created.lease_until <= datetime.now(timezone.utc) + timedelta(seconds=2)
