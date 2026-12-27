"""Track C (IDEA-067): BYO External Sandbox Connectors + Outbound-Polling Remote cli-host on SaaS."""
from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import cli_hosts as cli_hosts_api
from api import sandboxes as sandboxes_api
from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.credentials.service import CredentialStore
from core.database.database import SessionLocal, get_db
from core.models.cli_hosts import CliHostScope
from core.models.core import Agent, BoardTask, User
from core.models.credentials import CredentialCreate, CredentialType
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from services.git_proxy.grants import IssuedGitGrant
from services.sandbox import bootstrap as sandbox_bootstrap
from services.sandbox.byo_credentials import list_configured_byo_drivers, resolve_byo_driver_credentials
from services.sandbox.drivers.byo_cloudflare_sandbox import ByoCloudflareSandboxDriver
from services.sandbox.drivers.byo_docker_sbx import (
    FORBIDDEN_SANDBOX_ENV_KEYS,
    ByoDockerSbxDriver,
    build_clean_subprocess_env,
)
from services.sandbox.manager import SandboxManager, register_sandbox_driver
from services.sandbox.protocol import SandboxConnector, SandboxPolicyError, SandboxSpec


@pytest.fixture()
def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.rollback()
        db.close()


def _fake_grant(repo: str = "acme/demo") -> IssuedGitGrant:
    return IssuedGitGrant(
        grant_id="grant-1",
        token="gtok_" + "SyntheticGrantToken123456",
        remote_url="https://x-access-token:gtok_" + "SyntheticGrantToken123456@git-proxy.example/git/grant-1/acme/demo.git",
        repo=repo,
        allowed_branch_prefix="automatos/task-42-",
        allow_write=True,
        allow_delete=False,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
    )


def _seed_workspace_users(db):
    ws = Workspace(id=uuid4(), name="Track C WS", slug=f"trackc-{uuid4().hex[:8]}")
    db.add(ws)
    db.flush()
    users = {}
    for role in ("owner", "editor", "editor2"):
        u = User(
            clerk_user_id=f"user_tc_{role}_{uuid4().hex[:8]}",
            email=f"{role}_{uuid4().hex[:6]}@example.test",
            username=f"{role}_{uuid4().hex[:6]}",
            is_active=True,
        )
        db.add(u)
        db.flush()
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=u.id, role="editor" if role == "editor2" else role, is_active=True))
        users[role] = u
    db.commit()
    return ws, users["owner"], users["editor"], users["editor2"]


# ---------------------------------------------------------------------------
# 1. Edition capabilities & boot validation
# ---------------------------------------------------------------------------


def test_edition_capabilities_byo_sandboxes_and_remote_cli_host(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    caps = editions.current()
    assert caps.allows_coding_sandboxes is False
    assert caps.allowed_sandbox_drivers == frozenset()
    assert caps.allows_byo_sandboxes is True
    assert caps.allowed_byo_sandbox_drivers == frozenset({"byo_docker_sbx", "byo_cloudflare_sandbox"})
    assert caps.allows_remote_cli_host is True

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    ent = editions.current()
    assert ent.allows_byo_sandboxes is False
    assert ent.allows_remote_cli_host is False

    # Boot validation refuses REMOTE_CLI_HOST_ENABLED on enterprise
    monkeypatch.setattr(config, "REMOTE_CLI_HOST_ENABLED", True)
    monkeypatch.setattr(config, "CLI_RUNTIME_ENABLED", False)
    with pytest.raises(RuntimeError, match="REMOTE_CLI_HOST_ENABLED"):
        config.validate_auth_edition()


# ---------------------------------------------------------------------------
# 2. BYO Docker Sandboxes driver (9-method SandboxConnector + security guards)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_byo_docker_sbx_full_protocol_env_scrubbing_and_saas_cloud_mode(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "GIT_PROXY_BASE_URL", "https://git-proxy.automatos.example")

    pat = "dckr_pat_" + "UnitTestToken987654321"
    # Verify forbidden secrets never enter subprocess env
    clean_env = build_clean_subprocess_env(
        {"token": pat, "org": "ddef"},
        base_env={
            "PATH": "/usr/bin",
            "OPENROUTER_API_KEY": "sk-or-secret",
            "DATABASE_URL": "postgresql://secret",
            "CREDENTIAL_ENCRYPTION_KEY": "secret-fernet",
            "CLERK_SECRET_KEY": "sk_live_secret",
            "GITHUB_TOKEN": "ghp_secret",
        },
    )
    for k in FORBIDDEN_SANDBOX_ENV_KEYS:
        assert k not in clean_env
    assert clean_env["DOCKER_PAT"] == pat and clean_env["DOCKER_SANDBOX_ORG"] == "ddef"

    calls: List[Tuple[List[str], Dict[str, str]]] = []

    async def fake_runner(argv, env, timeout_s, stdin_bytes):
        calls.append((list(argv), dict(env)))
        joined = " ".join(argv)
        assert pat not in joined  # token NEVER passed on CLI argv
        assert "gtok_" not in joined  # git grant token NEVER passed on CLI argv
        if stdin_bytes and b"git rev-parse HEAD" in stdin_bytes:
            return 0, "abc123def4567890abc123def4567890abc12345\n", ""
        if "O_NOFOLLOW" in joined and "out.txt" in joined:
            return 0, '{"out.txt": "' + base64.b64encode(b"ok-artifact").decode() + '"}', ""
        if "echo-secret" in joined:
            return 0, f"leaked {pat} and gtok_ShouldBeScrubbed", ""
        return 0, "hello\n", ""

    # Local mode is blocked on SaaS (hosts_automatos_cloud=True)
    local_on_saas = ByoDockerSbxDriver(credential_data={"mode": "local"}, runner_fn=fake_runner)
    with pytest.raises(SandboxPolicyError, match="Local Docker Sandboxes mode is not permitted"):
        await local_on_saas.create_session(SandboxSpec("sess-1", str(uuid4()), "T-1", "python:3.12"))

    # Cloud mode succeeds and implements all 9 SandboxConnector methods
    driver = ByoDockerSbxDriver(credential_data={"mode": "cloud", "token": pat, "org": "ddef"}, runner_fn=fake_runner)
    assert isinstance(driver, SandboxConnector)

    spec = SandboxSpec(
        session_id="sess-42",
        workspace_id=str(uuid4()),
        task_id="T-42",
        image_ref="python:3.12-slim",
        egress_mode="proxy_only",
        git_proxy_url="https://git-proxy.automatos.example",
    )
    handle = await driver.create_session(spec)
    assert handle.driver == "byo_docker_sbx"
    assert "--cloud" in calls[0][0] and "--allow-host" in calls[0][0] and "git-proxy.automatos.example" in calls[0][0]

    sync_res = await driver.sync_repo(handle, _fake_grant(), checkout_commit="a" * 40)
    assert sync_res.head_sha == "abc123def4567890abc123def4567890abc12345"

    exec_res = await driver.exec(handle, ["echo-secret"])
    assert pat not in exec_res.stdout and "gtok_ShouldBeScrubbed" not in exec_res.stdout

    job = await driver.start_exec(handle, ["pytest", "-q"])
    await asyncio.sleep(0.05)
    polled = await driver.poll_exec(handle, job.job_id)
    assert polled.status == "completed" and polled.exit_code == 0
    await driver.cancel_exec(handle, job.job_id)

    await driver.copy_files(handle, {"notes/hi.txt": b"hello"})
    artifacts = await driver.read_artifacts(handle, ["out.txt"])
    assert artifacts == {"out.txt": b"ok-artifact"}
    await driver.destroy_session(handle)


# ---------------------------------------------------------------------------
# 3. BYO Cloudflare Sandbox Worker driver ($0 local worker mock + SaaS SSRF guard)
# ---------------------------------------------------------------------------


def _build_local_cf_worker_app(expected_token: str) -> FastAPI:
    """In-process $0 Cloudflare Sandbox Worker wire-compatible test double."""
    app = FastAPI()
    files_store: Dict[str, Dict[str, str]] = {}

    @app.post("/v1/sessions")
    def create(body: Dict[str, Any]):
        sid = body["session_id"]
        files_store[sid] = {}
        return {"session_id": sid, "external_ref": f"cf-{sid}", "workdir": "/workspace/repo"}

    @app.post("/v1/sessions/{ext}/sync-repo")
    def sync(ext: str, body: Dict[str, Any]):
        return {"repo": body["repo"], "branch": body["branch_name"], "base_ref": body["base_ref"], "head_sha": "b" * 40}

    @app.post("/v1/sessions/{ext}/exec")
    def run_exec(ext: str, body: Dict[str, Any]):
        return {"exit_code": 0, "stdout": f"ran:{body['argv'][0]} cfut_HiddenToken123", "stderr": "", "duration_ms": 12}

    @app.post("/v1/sessions/{ext}/exec/jobs")
    def start_job(ext: str, body: Dict[str, Any]):
        return {"job_id": "job_cf_001", "status": "running"}

    @app.get("/v1/sessions/{ext}/exec/jobs/{job_id}")
    def poll_job(ext: str, job_id: str):
        return {"job_id": job_id, "status": "succeeded", "exit_code": 0, "stdout": "done", "stderr": "", "duration_ms": 5}

    @app.post("/v1/sessions/{ext}/exec/jobs/{job_id}/cancel")
    def cancel_job(ext: str, job_id: str):
        return {"cancelled": True}

    @app.post("/v1/sessions/{ext}/files")
    def put_files(ext: str, body: Dict[str, Any]):
        files_store.setdefault(ext, {}).update(body.get("files") or {})
        return {"ok": True}

    @app.post("/v1/sessions/{ext}/artifacts")
    def get_artifacts(ext: str, body: Dict[str, Any]):
        stored = files_store.get(ext, {})
        return {"files": {p: stored[p] for p in body.get("paths", []) if p in stored}}

    @app.delete("/v1/sessions/{ext}")
    def destroy(ext: str):
        files_store.pop(ext, None)
        return {"destroyed": True}

    return app


@pytest.mark.asyncio
async def test_byo_cloudflare_sandbox_full_protocol_and_ssrf_guard(monkeypatch):
    cf_token = "cfut_" + "LocalWorkerToken123456"
    # On SaaS, plain http:// loopback worker_url is strictly refused
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    saas_bad = ByoCloudflareSandboxDriver(
        credential_data={"worker_url": "http://127.0.0.1:8787", "api_token": cf_token, "account_id": "acct-1"},
    )
    with pytest.raises(SandboxPolicyError, match="https://"):
        await saas_bad.create_session(SandboxSpec("s1", str(uuid4()), "T-1", "cf-default"))

    # On local edition ($0 wrangler dev), http://127.0.0.1:8787 works across all 9 protocol methods
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    transport = httpx.ASGITransport(app=_build_local_cf_worker_app(cf_token))
    driver = ByoCloudflareSandboxDriver(
        credential_data={"worker_url": "http://127.0.0.1:8787", "api_token": cf_token, "account_id": "acct-1"},
        transport=transport,
    )
    assert isinstance(driver, SandboxConnector)

    handle = await driver.create_session(SandboxSpec("cf-sess-1", str(uuid4()), "T-9", "cf-default"))
    assert handle.external_ref == "cf-cf-sess-1"
    sync = await driver.sync_repo(handle, _fake_grant(), checkout_commit="c" * 40)
    assert sync.head_sha == "b" * 40

    res = await driver.exec(handle, ["pytest"])
    assert res.exit_code == 0 and "cfut_HiddenToken123" not in res.stdout

    job = await driver.start_exec(handle, ["npm", "test"])
    assert job.job_id == "job_cf_001"
    status = await driver.poll_exec(handle, job.job_id)
    assert status.status == "completed" and status.exit_code == 0
    await driver.cancel_exec(handle, job.job_id)

    await driver.copy_files(handle, {"report.json": b'{"ok":true}'})
    got = await driver.read_artifacts(handle, ["report.json"])
    assert got == {"report.json": b'{"ok":true}'}
    await driver.destroy_session(handle)


# ---------------------------------------------------------------------------
# 4. Real-DB Workspace-scoped BYO credentials + SandboxManager on SaaS
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_saas_workspace_byo_credential_isolation_and_status(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    ws_a, owner_a, _, _ = _seed_workspace_users(db_session)
    ws_b, _, _, _ = _seed_workspace_users(db_session)

    ctype = db_session.query(CredentialType).filter(CredentialType.name == "cloudflare_sandbox").first()
    if ctype is None:
        ctype = CredentialType(
            name="cloudflare_sandbox",
            display_name="Cloudflare Sandbox Worker",
            category="sandbox",
            schema_definition=[
                {"name": "api_token", "type": "password", "required": True},
                {"name": "worker_url", "type": "url", "required": True},
                {"name": "account_id", "type": "string", "required": True},
            ],
            is_active=True,
        )
        db_session.add(ctype)
        db_session.commit()

    cf_tok = "cfut_" + "WsOnlySecret999999"
    CredentialStore(db_session).create_credential(
        CredentialCreate(
            name="ws-a-cf",
            credential_type_id=ctype.id,
            environment="production",
            credential_data={"api_token": cf_tok, "worker_url": "https://ws-a.workers.dev", "account_id": "acct-a"},
        ),
        user_id=str(owner_a.id),
        workspace_id=ws_a.id,
    )

    assert list_configured_byo_drivers(db_session, ws_a.id) == ["byo_cloudflare_sandbox"]
    assert list_configured_byo_drivers(db_session, ws_b.id) == []
    status_app = FastAPI()
    status_app.include_router(sandboxes_api.router)
    status_app.dependency_overrides[get_db] = lambda: db_session
    status_app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        auth_type="jwt",
        workspace_id=ws_a.id,
        user=SimpleNamespace(id=owner_a.id, clerk_user_id=owner_a.clerk_user_id, email=owner_a.email),
    )
    st = TestClient(status_app).get("/api/sandboxes/status")
    assert st.status_code == 200 and st.json()["allows_coding_sandboxes"] is False
    assert st.json()["allows_byo_sandboxes"] is True
    assert st.json()["configured_byo_drivers"] == ["byo_cloudflare_sandbox"]
    assert resolve_byo_driver_credentials(db_session, ws_a.id, "byo_cloudflare_sandbox")["account_id"] == "acct-a"
    with pytest.raises(SandboxPolicyError, match="no active 'cloudflare_sandbox'"):
        resolve_byo_driver_credentials(db_session, ws_b.id, "byo_cloudflare_sandbox")

    # Bootstrap registers both BYO drivers on SaaS while keeping hosted coding sandboxes off
    registered = sandbox_bootstrap.register_configured_sandbox_drivers()
    assert "byo_docker_sbx" in registered and "byo_cloudflare_sandbox" in registered
    assert "docker_local" not in registered

    # Manager runs full lifecycle using workspace A's BYO driver on SaaS
    transport = httpx.ASGITransport(app=_build_local_cf_worker_app(cf_tok))
    register_sandbox_driver(ByoCloudflareSandboxDriver(transport=transport))
    mgr = SandboxManager()
    row, _grant = await mgr.create_session(
        db_session,
        workspace_id=ws_a.id,
        task_id="SAAS-101",
        image_ref="cf-default",
        driver_name="byo_cloudflare_sandbox",
    )
    assert row.driver == "byo_cloudflare_sandbox"
    res = await mgr.exec(db_session, workspace_id=ws_a.id, session_id=str(row.id), argv=["pytest"])
    assert res.exit_code == 0
    assert await mgr.destroy_session(db_session, workspace_id=ws_a.id, session_id=str(row.id)) is True


# ---------------------------------------------------------------------------
# 5. Real-DB Outbound-Polling Remote cli-host on SaaS (private vs shared)
# ---------------------------------------------------------------------------


def _cli_host_client(db, ws_id: UUID, user: User) -> TestClient:
    app = FastAPI()
    app.include_router(cli_hosts_api.router)
    app.dependency_overrides[get_db] = lambda: db
    ctx = RequestContext(
        auth_type="jwt",
        workspace_id=ws_id,
        user=SimpleNamespace(id=user.id, clerk_user_id=user.clerk_user_id, email=user.email, username=user.username),
    )
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


def test_saas_remote_cli_host_private_isolation_shared_toggle_and_revocation(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "CLI_RUNTIME_ENABLED", False)
    monkeypatch.setattr(config, "REMOTE_CLI_HOST_ENABLED", True)

    ws, owner, dev_a, dev_b = _seed_workspace_users(db_session)
    c_owner = _cli_host_client(db_session, ws.id, owner)
    c_a = _cli_host_client(db_session, ws.id, dev_a)
    c_b = _cli_host_client(db_session, ws.id, dev_b)

    # Developer A cannot request workspace_shared (403), but CAN pair a private machine
    assert c_a.post(
        "/api/v1/cli-hosts/pairing-codes",
        json={"name": "rogue-shared", "access_scope": "workspace_shared"},
    ).status_code == 403

    r_code = c_a.post("/api/v1/cli-hosts/pairing-codes", json={"name": "dev-a-macbook"})
    assert r_code.status_code == 200, r_code.text
    code = r_code.json()["code"]
    host_id = r_code.json()["host_id"]
    assert r_code.json()["access_scope"] == CliHostScope.PRIVATE.value

    # Host pairs outbound with pairing code (zero inbound ports) announcing agy + sbx
    r_pair = c_a.post(
        "/api/v1/cli-hosts/pair",
        json={
            "code": code,
            "name": "dev-a-macbook",
            "capabilities": {"providers": ["antigravity", "claude"], "sandbox_runtimes": {"sbx": {"available": True}}},
        },
    )
    assert r_pair.status_code == 200, r_pair.text
    token = r_pair.json()["token"]
    headers = {cli_hosts_api.HOST_TOKEN_HEADER: token}

    # Loopback terminal grants are strictly refused on SaaS (403)
    assert c_a.post(f"/api/v1/cli-hosts/{host_id}/terminal", json={}).status_code == 403

    # Visibility & revocation isolation: Developer B cannot see or revoke Developer A's private host
    assert [h["id"] for h in c_a.get("/api/v1/cli-hosts").json()["hosts"]] == [host_id]
    assert [h["id"] for h in c_b.get("/api/v1/cli-hosts").json()["hosts"]] == []
    assert c_b.delete(f"/api/v1/cli-hosts/{host_id}").status_code == 404
    assert c_a.patch(f"/api/v1/cli-hosts/{host_id}/scope", json={"access_scope": "workspace_shared"}).status_code == 403

    # Claim isolation: create a CLI agent + tasks owned by dev_a and dev_b
    monkeypatch.setattr(cli_hosts_api.svc, "_blocked_pending_approval", lambda _db, _t: False)
    agent = Agent(
        workspace_id=ws.id,
        name=f"agy-worker-{uuid4().hex[:6]}",
        agent_type="custom",
        status="active",
        configuration={"runtime": "cli", "provider": "antigravity"},
    )
    db_session.add(agent)
    db_session.flush()
    task_b = BoardTask(
        workspace_id=ws.id, title="Dev B task", status="assigned", source_type="user",
        assigned_agent_id=agent.id, owner_user_id=dev_b.id, created_by_id=str(dev_b.id),
    )
    task_a = BoardTask(
        workspace_id=ws.id, title="Dev A task", status="assigned", source_type="user",
        assigned_agent_id=agent.id, owner_user_id=dev_a.id, created_by_id=str(dev_a.id),
    )
    db_session.add_all([task_b, task_a])
    db_session.commit()

    # Private host claims ONLY dev_a's task (never dev_b's!)
    r_claim = c_a.post(f"/api/v1/cli-hosts/{host_id}/claim", json={"limit": 5}, headers=headers)
    assert r_claim.status_code == 200, r_claim.text
    claimed_ids = [t["task_id"] for t in r_claim.json()["tasks"]]
    assert claimed_ids == [task_a.id]

    # Admin opts host into workspace_shared headless team build box -> now visible to dev_b and claims task_b
    r_scope = c_owner.patch(f"/api/v1/cli-hosts/{host_id}/scope", json={"access_scope": "workspace_shared"})
    assert r_scope.status_code == 200 and r_scope.json()["workspace_shared"] is True
    assert [h["id"] for h in c_b.get("/api/v1/cli-hosts").json()["hosts"]] == [host_id]

    r_claim_shared = c_a.post(f"/api/v1/cli-hosts/{host_id}/claim", json={"limit": 5}, headers=headers)
    assert [t["task_id"] for t in r_claim_shared.json()["tasks"]] == [task_b.id]

    # Revocation immediately invalidates the host token (401)
    assert c_a.delete(f"/api/v1/cli-hosts/{host_id}").status_code == 200
    assert c_a.post(f"/api/v1/cli-hosts/{host_id}/claim", json={"limit": 1}, headers=headers).status_code == 401
