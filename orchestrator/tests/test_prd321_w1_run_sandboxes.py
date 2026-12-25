"""PRD-321 Wave 1A (US-102, US-103, US-105): Run-owned sandboxes, exact commits, async exec, reaper, and package egress."""

from __future__ import annotations

import asyncio
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import uuid4

import httpx
import pytest

from config import config
from core.models.sandbox_git_grants import SandboxGitGrant
from core.models.sandbox_sessions import (
    OWNER_KIND_AGENT,
    OWNER_KIND_WORKFLOW_CHECK,
    STATUS_ACTIVE,
    STATUS_EXPIRED,
    SandboxSession,
)
from core.models.workflow_definitions import FINISHED, RUNNING, STOPPED, WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from modules.tools.sandbox_tools import _op_exec, _op_list, _op_read_artifacts, _op_sync_repo
from services.git_proxy.grants import IssuedGitGrant
from services.sandbox.drivers.agentcore import AgentCoreSandboxDriver
from services.sandbox.drivers.docker_local import DockerLocalSandboxDriver
from services.sandbox.drivers.k8s_runner_client import K8sSandboxRunnerClient
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import (
    ExecJobStart,
    ExecJobStatus,
    ExecResult,
    RepoSyncResult,
    SandboxError,
    SandboxHandle,
    SandboxPolicyError,
    SandboxSpec,
)
from services.sandbox.reaper import reap_expired_sessions
from services.workflow_engine.checks.base import Check, NotYet
from services.workflow_engine.format.spec import CheckSpec
from tests.helpers_sandbox_runner import load_runner_module

pytest_plugins = ("tests.helpers_prd320",)

_PINNED_IMG = "ghcr.io/automatosai/sandbox-python@sha256:" + "a" * 64
_FAKE_SHA = "1234567890abcdef1234567890abcdef12345678"


class _RecordingDriver:
    driver_name = "docker_local"

    def __init__(self, *, returned_sha: str = _FAKE_SHA) -> None:
        self.returned_sha = returned_sha
        self.specs: List[SandboxSpec] = []
        self.sync_calls: List[Dict[str, Any]] = []
        self.exec_calls: List[List[str]] = []
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.destroyed: List[str] = []

    async def create_session(self, spec: SandboxSpec) -> SandboxHandle:
        self.specs.append(spec)
        return SandboxHandle(session_id=spec.session_id, driver=self.driver_name, external_ref=f"ctr-{spec.session_id}")

    async def sync_repo(
        self, handle: SandboxHandle, grant: IssuedGitGrant, *, base_ref: str = "main",
        branch_name: Optional[str] = None, depth: Optional[int] = 1, checkout_commit: Optional[str] = None,
    ) -> RepoSyncResult:
        self.sync_calls.append({"checkout_commit": checkout_commit, "branch_name": branch_name, "repo": grant.repo})
        return RepoSyncResult(
            repo=grant.repo, branch="HEAD" if checkout_commit else (branch_name or "main"),
            base_ref=checkout_commit or base_ref, head_sha=self.returned_sha,
        )

    async def exec(self, handle: SandboxHandle, argv: Sequence[str], *, cwd: Optional[str] = None, timeout_s: int = 300) -> ExecResult:
        self.exec_calls.append(list(argv))
        return ExecResult(exit_code=0, stdout="ok\n", stderr="", duration_ms=10)

    async def start_exec(
        self, handle: SandboxHandle, argv: Sequence[str], *, cwd: Optional[str] = None,
        timeout_s: int = 300, env: Optional[Mapping[str, str]] = None,
    ) -> ExecJobStart:
        jid = f"job-{len(self.jobs) + 1}"
        self.jobs[jid] = {"argv": list(argv), "cwd": cwd, "timeout_s": timeout_s, "env": dict(env or {}), "status": "running"}
        return ExecJobStart(job_id=jid, status="running")

    async def poll_exec(self, handle: SandboxHandle, job_id: str) -> ExecJobStatus:
        job = self.jobs[job_id]
        return ExecJobStatus(
            job_id=job_id, status=job["status"], exit_code=0 if job["status"] == "completed" else None,
            stdout="passed\n" if job["status"] == "completed" else "", stderr="", duration_ms=42,
        )

    async def cancel_exec(self, handle: SandboxHandle, job_id: str) -> None:
        self.jobs[job_id]["status"] = "cancelled"

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None:
        return None

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]:
        return {p: b"data" for p in paths}

    async def destroy_session(self, handle: SandboxHandle) -> None:
        self.destroyed.append(handle.session_id)


def _new_ws(db_session) -> Workspace:
    ws = Workspace(id=uuid4(), name=f"sbx-ws-{uuid4().hex[:6]}", slug=f"sbx-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.flush()
    return ws


def _new_cred_id(db_session, ws_id) -> int:
    from core.models.credentials import Credential, CredentialType

    ct = db_session.query(CredentialType).filter(CredentialType.name == "github_app_test").first()
    if ct is None:
        ct = CredentialType(name="github_app_test", display_name="GitHub App", category="api", schema_definition=[])
        db_session.add(ct)
        db_session.flush()
    cred = Credential(
        workspace_id=ws_id, credential_type_id=ct.id, name=f"gh-{uuid4().hex[:6]}", encrypted_data="enc-test",
    )
    db_session.add(cred)
    db_session.flush()
    return cred.id


# ---------------------------------------------------------------------------
# US-102: Run-owned sandboxes refuse agent calls, exact commit, git revocation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workflow_check_sandbox_refuses_agent_calls_and_hides_from_agent_list(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "GIT_PROXY_BASE_URL", "http://127.0.0.1:8000")
    driver = _RecordingDriver()
    mgr = SandboxManager(driver=driver)
    ws_id, run_id = _new_ws(db_session).id, uuid4()
    cred_id = _new_cred_id(db_session, ws_id)

    row, _grant = await mgr.create_session(
        db_session, workspace_id=ws_id, task_id="CHK-1", image_ref="python:3.12-slim",
        repo="acme/app", credential_id=cred_id, allow_write=False,
        owner_kind=OWNER_KIND_WORKFLOW_CHECK, workflow_run_id=run_id,
    )
    assert row.owner_kind == OWNER_KIND_WORKFLOW_CHECK and row.workflow_run_id == run_id

    # Agent tools & caller="agent" MUST be refused on every verb
    with pytest.raises(SandboxPolicyError, match="refuse agent calls"):
        await _op_exec(mgr, db_session, {"session_id": str(row.id), "argv": ["ls"]}, workspace_id=ws_id, agent_id=None)
    with pytest.raises(SandboxPolicyError, match="refuse agent calls"):
        await _op_sync_repo(mgr, db_session, {"session_id": str(row.id)}, workspace_id=ws_id, agent_id=None)
    with pytest.raises(SandboxPolicyError, match="refuse agent calls"):
        await _op_read_artifacts(mgr, db_session, {"session_id": str(row.id), "paths": ["a.txt"]}, workspace_id=ws_id, agent_id=None)
    with pytest.raises(SandboxPolicyError, match="refuse agent calls"):
        await mgr.destroy_session(db_session, workspace_id=ws_id, session_id=str(row.id), caller="agent")
    with pytest.raises(SandboxPolicyError, match="refuse agent calls"):
        await mgr.start_exec(db_session, workspace_id=ws_id, session_id=str(row.id), argv=["pytest"], caller="agent")

    # Agent list hides workflow_check sandboxes
    listed = _op_list(mgr, db_session, {}, workspace_id=ws_id)
    assert listed["data"]["count"] == 0

    # Engine (caller="system") can sync exact commit, revoke git access, and run async exec
    synced = await mgr.sync_repo(db_session, workspace_id=ws_id, session_id=str(row.id), checkout_commit=_FAKE_SHA)
    assert synced.head_sha == _FAKE_SHA and driver.sync_calls[-1]["checkout_commit"] == _FAKE_SHA

    revoked_count = await mgr.revoke_git_access(db_session, workspace_id=ws_id, session_id=str(row.id))
    assert revoked_count >= 1
    assert ["git", "remote", "set-url", "origin", "https://revoked.invalid"] in driver.exec_calls
    grants = db_session.query(SandboxGitGrant).filter(SandboxGitGrant.session_id == str(row.id)).all()
    assert all(g.revoked_at is not None for g in grants)

    started = await mgr.start_exec(db_session, workspace_id=ws_id, session_id=str(row.id), argv=["pytest", "-q"], timeout_s=1200)
    assert started.status == "running"
    assert (await mgr.poll_exec(db_session, workspace_id=ws_id, session_id=str(row.id), job_id=started.job_id)).status == "running"
    driver.jobs[started.job_id]["status"] = "completed"
    done = await mgr.poll_exec(db_session, workspace_id=ws_id, session_id=str(row.id), job_id=started.job_id)
    assert done.status == "completed" and done.exit_code == 0 and "passed" in done.stdout


@pytest.mark.asyncio
async def test_sync_repo_rejects_invalid_or_mismatched_commit_sha(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "GIT_PROXY_BASE_URL", "http://127.0.0.1:8000")
    driver = _RecordingDriver(returned_sha="0" * 40)
    mgr = SandboxManager(driver=driver)
    ws_id = _new_ws(db_session).id
    cred_id = _new_cred_id(db_session, ws_id)
    row, _ = await mgr.create_session(
        db_session, workspace_id=ws_id, task_id="CHK-2", image_ref="python:3.12-slim",
        repo="acme/app", credential_id=cred_id, allow_write=False, owner_kind=OWNER_KIND_WORKFLOW_CHECK,
    )
    with pytest.raises(SandboxError, match="Invalid Git commit SHA"):
        await mgr.sync_repo(db_session, workspace_id=ws_id, session_id=str(row.id), checkout_commit="main")
    with pytest.raises(SandboxError, match="does not match"):
        await mgr.sync_repo(db_session, workspace_id=ws_id, session_id=str(row.id), checkout_commit=_FAKE_SHA)


# ---------------------------------------------------------------------------
# US-105: Package mirror egress & Enterprise guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_package_mirror_egress_and_enterprise_guard(db_session, monkeypatch):
    driver = _RecordingDriver()
    mgr = SandboxManager(driver=driver)
    ws_id = _new_ws(db_session).id

    # Enterprise refuses allow_public_registries=True
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", True)
    with pytest.raises(SandboxPolicyError, match="Public package registries are forbidden"):
        await mgr.create_session(
            db_session, workspace_id=ws_id, task_id="PKG-1", image_ref="python:3.12-slim",
            egress_mode="mirror_allowlist", allow_public_registries=True,
        )

    # mirror_allowlist without mirror or public opt-in fails closed
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "SANDBOX_PACKAGE_MIRROR_URL", "")
    with pytest.raises(SandboxPolicyError, match="requires package_mirror_url"):
        await mgr.create_session(
            db_session, workspace_id=ws_id, task_id="PKG-2", image_ref="python:3.12-slim",
            egress_mode="mirror_allowlist",
        )

    # Configured mirror passes package_mirror_url cleanly (not inside caller env); egress_mode="none" works too
    await mgr.create_session(
        db_session, workspace_id=ws_id, task_id="PKG-3", image_ref="python:3.12-slim",
        egress_mode="mirror_allowlist", package_mirror_url="https://mirror.internal/simple", env={"CUSTOM_FLAG": "1"},
    )
    assert driver.specs[-1].package_mirror_url == "https://mirror.internal/simple"
    assert driver.specs[-1].env == {"CUSTOM_FLAG": "1"}
    assert "PIP_INDEX_URL" not in driver.specs[-1].env

    await mgr.create_session(
        db_session, workspace_id=ws_id, task_id="PKG-4", image_ref="python:3.12-slim", egress_mode="none",
    )
    assert driver.specs[-1].egress_mode == "none"


# ---------------------------------------------------------------------------
# All 3 drivers + runner backends: exact commit, async exec, mirror env, K8s pod_exec
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_docker_backend_and_driver_exact_commit_none_egress_and_async_exec(monkeypatch):
    docker_mod = load_runner_module("docker_backend")
    app_mod = load_runner_module("app")

    cfg = docker_mod.DockerRunnerConfig(allowed_images=("python:3.12-slim",), require_internal_network=False)
    _cname, none_argv = docker_mod.build_docker_run_argv(
        {"session_id": "s-none", "image_ref": "python:3.12-slim", "egress_mode": "none", "env": {"FOO": "bar"}}, cfg,
    )
    assert "--network" in none_argv and none_argv[none_argv.index("--network") + 1] == "none"
    assert "FOO=bar" in none_argv

    ran_cmds: List[List[str]] = []

    async def fake_run_cmd(argv, **_kwargs):
        cmd = list(argv)
        ran_cmds.append(cmd)
        if "rev-parse" in cmd:
            return 0, (_FAKE_SHA + "\n").encode(), b"", 5, False
        if "sleep" in cmd and "timeout" in cmd:
            await asyncio.sleep(5)
        return 0, b"async-ok\n", b"", 12, False

    monkeypatch.setattr(docker_mod, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    backend = docker_mod.DockerRunnerBackend(cfg)
    runner_app = app_mod.create_runner_app(backend, auth_token="tok")
    driver = DockerLocalSandboxDriver(
        runner_url="http://runner.local", runner_token="tok", transport=httpx.ASGITransport(app=runner_app),
    )

    handle = await driver.create_session(SandboxSpec(session_id="s-1", workspace_id=str(uuid4()), task_id="T1", image_ref="python:3.12-slim", egress_mode="none"))
    await driver.exec(handle, ["pwd"])
    assert ran_cmds[-1][ran_cmds[-1].index("-w") + 1] == "/workspace"
    grant = IssuedGitGrant("g1", "gtok_abc", "acme/app", "automatos/task-T1-", False, False, datetime.now(timezone.utc), "http://127.0.0.1/repo.git")
    sync = await driver.sync_repo(handle, grant, checkout_commit=_FAKE_SHA)
    assert sync.head_sha == _FAKE_SHA
    assert any("fetch" in c and _FAKE_SHA in c for c in ran_cmds)
    await driver.exec(handle, ["pwd"])
    assert ran_cmds[-1][ran_cmds[-1].index("-w") + 1] == "/workspace/repo"

    started = await driver.start_exec(handle, ["echo", "hi"], env={"CI": "true"})
    await asyncio.sleep(0.05)
    polled = await driver.poll_exec(handle, started.job_id)
    assert polled.status == "completed" and polled.exit_code == 0 and "async-ok" in polled.stdout

    slow = await driver.start_exec(handle, ["sleep", "30"])
    await driver.cancel_exec(handle, slow.job_id)
    assert (await driver.poll_exec(handle, slow.job_id)).status == "cancelled"
    assert any("kill -TERM" in " ".join(c) and f"/tmp/automatos-job-{slow.job_id}.pid" in c for c in ran_cmds)


@pytest.mark.asyncio
async def test_k8s_backend_default_pod_exec_bridge_commit_checkout_and_async_exec(monkeypatch):
    k8s_mod = load_runner_module("k8s_backend")
    app_mod = load_runner_module("app")

    pod_calls: List[List[str]] = []

    async def fake_pod_exec(namespace: str, pod_name: str, argv: List[str], **_kwargs):
        pod_calls.append(list(argv))
        if "rev-parse" in argv:
            return 0, _FAKE_SHA + "\n", ""
        return 0, "k8s-async-green\n", ""

    def k8s_api(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/pods"):
            payload = json.loads(request.content.decode())
            return httpx.Response(201, json={"metadata": payload["metadata"], "status": {"phase": "Running", "podIP": "10.0.0.9"}})
        if request.method == "DELETE":
            return httpx.Response(200, json={"status": "Success"})
        return httpx.Response(404, json={})

    cfg = k8s_mod.K8sRunnerConfig(namespace="automatos-sandboxes", allowed_images=(_PINNED_IMG,))
    manifest = k8s_mod.build_k8s_pod_manifest(
        {"session_id": "k1", "image_ref": _PINNED_IMG, "egress_mode": "mirror_allowlist", "package_mirror_url": "https://mirror.corp/simple"},
        cfg,
    )
    env_map = {e["name"]: e["value"] for e in manifest["spec"]["containers"][0]["env"]}
    assert env_map["PIP_INDEX_URL"] == "https://mirror.corp/simple"
    env_argv = k8s_mod.build_k8s_exec_argv(["pytest"], cwd=None, timeout_s=30, env={"CI": "true"})
    assert env_argv[:5] == ["env", "--chdir=/workspace", "--", "CI=true", "timeout"]

    backend = k8s_mod.K8sRunnerBackend(cfg=cfg, sa_token="sa", transport=httpx.MockTransport(k8s_api), pod_exec=fake_pod_exec)
    runner_app = app_mod.create_runner_app(backend, auth_token="ktok")
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", True)
    driver = K8sSandboxRunnerClient(
        runner_url="https://runner.internal", runner_token="ktok", transport=httpx.ASGITransport(app=runner_app),
    )

    handle = await driver.create_session(SandboxSpec(session_id="k1", workspace_id=str(uuid4()), task_id="T2", image_ref=_PINNED_IMG, egress_mode="none"))
    grant = IssuedGitGrant("g2", "gtok_k8s", "acme/k8s", "automatos/task-T2-", False, False, datetime.now(timezone.utc), "https://git-proxy/repo.git")
    sync = await driver.sync_repo(handle, grant, checkout_commit=_FAKE_SHA)
    assert sync.head_sha == _FAKE_SHA
    assert any("fetch" in c and _FAKE_SHA in c for c in pod_calls)

    started = await driver.start_exec(handle, ["pytest", "-q"])
    await asyncio.sleep(0.05)
    polled = await driver.poll_exec(handle, started.job_id)
    assert polled.status == "completed" and "k8s-async-green" in polled.stdout


@pytest.mark.asyncio
async def test_agentcore_driver_and_server_exact_commit_and_async_exec(tmp_path: Path, monkeypatch):
    # Create a real local git repository with two commits so checkout_commit fetches the exact first commit!
    origin_repo = tmp_path / "origin.git"
    work_repo = tmp_path / "seed"
    subprocess.run(["git", "init", "--bare", str(origin_repo)], check=True, capture_output=True)
    subprocess.run(["git", "init", str(work_repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work_repo), "config", "user.email", "t@example.test"], check=True)
    subprocess.run(["git", "-C", str(work_repo), "config", "user.name", "Test"], check=True)
    (work_repo / "f.txt").write_text("v1\n")
    subprocess.run(["git", "-C", str(work_repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(work_repo), "commit", "-m", "first"], check=True, capture_output=True)
    first_sha = subprocess.run(["git", "-C", str(work_repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    (work_repo / "f.txt").write_text("v2\n")
    subprocess.run(["git", "-C", str(work_repo), "commit", "-am", "second"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work_repo), "remote", "add", "origin", str(origin_repo)], check=True)
    subprocess.run(["git", "-C", str(work_repo), "push", "origin", "HEAD:refs/heads/main"], check=True, capture_output=True)

    srv_path = Path(__file__).resolve().parents[2] / "services" / "sandbox-runner" / "agentcore" / "server.py"
    import importlib.util

    spec = importlib.util.spec_from_file_location("agentcore_srv_prd321", srv_path)
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    ws_root = tmp_path / "ws"
    ws_root.mkdir()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/stopruntimesession"):
            return httpx.Response(200, json={"ok": True})
        body = json.loads(request.content.decode())
        if body.get("op") == "sync_repo":
            body["proxy_url"] = f"file://{origin_repo}"
            # Bypass http(s) check only in local file-URL fixture by calling _sync_exact_commit directly
            res = srv._sync_exact_commit(ws_root, ws_root / "repo", proxy_url=str(origin_repo), repo=body["repo"], commit=body["checkout_commit"])
            return httpx.Response(200, json=res)
        return httpx.Response(200, json=srv.dispatch_operation(body, root=ws_root))

    from core.credentials.drivers.aws_iam import AwsAmbientCredentials

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", True)
    driver = AgentCoreSandboxDriver(
        runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/sbx_demo",
        credentials_loader=lambda: AwsAmbientCredentials("test-access-key-id", "sec", "tok"),
        transport=httpx.MockTransport(handler),
    )
    handle = await driver.create_session(
        SandboxSpec(
            session_id="ac-1", workspace_id=str(uuid4()), task_id="T3", image_ref="unused",
            egress_mode="mirror_allowlist", package_mirror_url="https://mirror.internal/pypi", env={"CUSTOM_FLAG": "yes"},
        )
    )
    grant = IssuedGitGrant("g3", "gtok_ac", "acme/ac", "automatos/task-T3-", False, False, datetime.now(timezone.utc), "https://git-proxy/repo.git")
    sync = await driver.sync_repo(handle, grant, checkout_commit=first_sha)
    assert sync.head_sha == first_sha
    assert (ws_root / "repo" / "f.txt").read_text() == "v1\n"

    started = await driver.start_exec(handle, ["python3", "-c", "import os; print(os.environ['PIP_INDEX_URL'], os.environ['CUSTOM_FLAG'])"])
    for _ in range(40):
        polled = await driver.poll_exec(handle, started.job_id)
        if polled.status != "running":
            break
        await asyncio.sleep(0.05)
    assert polled.status == "completed" and "https://mirror.internal/pypi yes" in polled.stdout
    # Background child holding stdout past deadline is killed with the process group
    bg = srv.handle_exec({"argv": ["sh", "-c", "sleep 30 & echo bg-started"], "timeout_s": 1}, root=ws_root)
    assert bg["timed_out"] is True and bg["exit_code"] == 124 and "bg-started" in bg["stdout"]


# ---------------------------------------------------------------------------
# US-102 + US-103: Restart-safe reaper on Postgres
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reaper_preserves_running_workflow_check_and_reaps_stopped_or_orphaned(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws = _new_ws(db_session)
    defn = WorkflowDefinition(id=uuid4(), workspace_id=ws.id, name="pdlc-check", title="PDLC", latest_version=1)
    db_session.add(defn)
    db_session.flush()
    db_session.add(WorkflowVersion(definition_id=defn.id, version=1, source="name: pdlc-check\n", digest="d" * 64))
    now = datetime.now(timezone.utc)
    running_run = WorkflowRun(id=uuid4(), workspace_id=ws.id, definition_id=defn.id, version=1, title="PDLC", about="pr#1", facts={}, state=RUNNING)
    stopped_run = WorkflowRun(id=uuid4(), workspace_id=ws.id, definition_id=defn.id, version=1, title="PDLC", about="pr#2", facts={}, state=STOPPED)
    finished_run = WorkflowRun(id=uuid4(), workspace_id=ws.id, definition_id=defn.id, version=1, title="PDLC", about="pr#3", facts={}, state=FINISHED)
    db_session.add_all([running_run, stopped_run, finished_run])
    db_session.flush()

    def _sbx(*, run_id=None, owner_kind=OWNER_KIND_WORKFLOW_CHECK, expires_delta=1800):
        s = SandboxSession(
            id=uuid4(), workspace_id=ws.id, task_id="T-REAP", driver="docker_local",
            external_ref=f"ctr-{uuid4().hex[:6]}", status=STATUS_ACTIVE, image_ref="python:3.12-slim",
            owner_kind=owner_kind, workflow_run_id=run_id, expires_at=now + timedelta(seconds=expires_delta),
        )
        db_session.add(s)
        return s

    s_keep = _sbx(run_id=running_run.id, expires_delta=1800)
    s_stopped = _sbx(run_id=stopped_run.id, expires_delta=1800)
    s_finished = _sbx(run_id=finished_run.id, expires_delta=1800)
    s_orphan = _sbx(run_id=None, expires_delta=1800)
    s_expired_check = _sbx(run_id=running_run.id, expires_delta=-60)
    s_active_agent = _sbx(run_id=None, owner_kind=OWNER_KIND_AGENT, expires_delta=1800)
    db_session.commit()

    driver = _RecordingDriver()
    summary = await reap_expired_sessions(db_session, manager=SandboxManager(driver=driver), now=now)
    assert summary["reaped"] >= 4
    db_session.refresh(s_keep)
    assert s_keep.status == STATUS_ACTIVE
    assert str(s_keep.id) not in driver.destroyed
    assert str(s_active_agent.id) not in driver.destroyed
    for dead in (s_stopped, s_finished, s_orphan, s_expired_check):
        assert str(dead.id) in driver.destroyed
        db_session.refresh(dead)
        assert dead.status == STATUS_EXPIRED


# ---------------------------------------------------------------------------
# US-103: Workflow engine async read check (NotYet polling + take_back on stop)
# ---------------------------------------------------------------------------


def test_workflow_engine_async_read_polls_not_yet_and_calls_take_back_on_stop(world, monkeypatch):
    from services.workflow_engine.checks import catalogue

    state = {"polls": 0, "taken_back": 0, "ready": False}

    async def do_check(_call):
        state["polls"] += 1
        if not state["ready"]:
            raise NotYet("Running app tests in sandbox")
        return {"outcome": "passed"}

    async def take_back(_call):
        state["taken_back"] += 1

    async_read = Check(
        spec=CheckSpec(takes={"repo": "text"}, gives={"outcome": "text"}, changes=False),
        title="Run app checks",
        says="Run checks for {repo}",
        do=do_check,
        take_back=take_back,
        looks=False,
    )
    monkeypatch.setitem(catalogue._CHECKS, "test.async_read", async_read)

    wf = """  - id: check
    title: Run app checks
    check: test.async_read
    with: {repo: "${repo}"}
"""
    # Case 1: polls with NotYet, then completes once ready
    run1 = world.start(wf)
    waiting = world.go(run1)
    assert waiting.state == "running" and "Running app tests" in waiting.waits[0]["why"]
    state["ready"] = True
    world.later = timedelta(minutes=1)
    done = world.go(run1)
    assert done.state == "finished" and world.step(run1, "check")["gave"] == {"outcome": "passed"}

    # Case 2: stopped while waiting on NotYet -> take_back is called cleanly!
    state["ready"] = False
    run2 = world.start(wf)
    world.go(run2)
    world.control("stop", run2)
    world.later += timedelta(minutes=1)
    stopped = world.go(run2)
    assert stopped.state == "stopped" and stopped.look_again_at is None
    assert state["taken_back"] == 1
    assert world.step(run2, "check")["state"] == "stopped"


class _FakeWs:
    def __init__(
        self,
        status_json: str,
        *,
        stdout_chunks: Optional[List[str]] = None,
        stderr_chunks: Optional[List[str]] = None,
        written: Optional[List[Any]] = None,
    ) -> None:
        self._open = True
        self._status_json = status_json
        self._out = ["hello-k8s\n"] if stdout_chunks is None else list(stdout_chunks)
        self._err = ["warn-k8s\n"] if stderr_chunks is None else list(stderr_chunks)
        self._all: List[str] = ["leaked-frame"]
        self.written: List[Any] = written if written is not None else []
        self.closed = False

    def write_stdin(self, data: Any) -> None:
        self.written.append(data)

    def is_open(self) -> bool:
        return self._open

    def update(self, timeout: int = 1) -> None:
        del timeout
        if not self._out and not self._err:
            self._open = False

    def peek_stdout(self) -> bool:
        return bool(self._out)

    def read_stdout(self) -> str:
        return self._out.pop(0) if self._out else ""

    def peek_stderr(self) -> bool:
        return bool(self._err)

    def read_stderr(self) -> str:
        return self._err.pop(0) if self._err else ""

    def read_channel(self, ch: int) -> str:
        return self._status_json if ch == 3 else ""

    def close(self) -> None:
        self.closed = True


def test_default_k8s_pod_exec_parses_stdout_stderr_and_exit_code(monkeypatch):
    import sys
    import types

    bridge_mod = load_runner_module("k8s_exec_bridge")
    fake_ws = _FakeWs(json.dumps({"status": "Failure", "details": {"causes": [{"reason": "ExitCode", "message": "42"}]}}))
    seen_timeouts: List[Any] = []
    fake_stream_mod = types.ModuleType("kubernetes.stream")
    fake_stream_mod.stream = lambda *_a, **kw: (seen_timeouts.append(kw.get("_request_timeout")), fake_ws)[1]
    fake_k8s_mod = types.ModuleType("kubernetes")
    fake_k8s_mod.stream = fake_stream_mod
    monkeypatch.setitem(sys.modules, "kubernetes", fake_k8s_mod)
    monkeypatch.setitem(sys.modules, "kubernetes.stream", fake_stream_mod)

    v1 = types.SimpleNamespace(connect_get_namespaced_pod_exec=object())
    rc, out, err = bridge_mod._default_pod_exec("automatos-sandboxes", "sbx-1", ["echo", "hi"], stdin_bytes=b"in", v1_api=v1)
    assert rc == 42 and out == "hello-k8s\n" and err == "warn-k8s\n"
    assert fake_ws.written == ["in"] and fake_ws.closed is True and fake_ws._all == []
    assert isinstance(seen_timeouts[0], tuple) and seen_timeouts[0][0] <= 10

    # Empty status channel fails closed (never returns 0!)
    empty_ws = _FakeWs("")
    assert bridge_mod._parse_exec_exit_code(empty_ws) == 125

    # Cancellation flag interrupts loop and closes websocket
    import threading

    cancel_ev = threading.Event()
    cancel_ev.set()
    cancel_ws = _FakeWs(json.dumps({"status": "Success"}))
    fake_stream_mod.stream = lambda *_a, **_kw: cancel_ws
    rc_c, _o, err_c = bridge_mod._default_pod_exec(
        "automatos-sandboxes", "sbx-1", ["sleep", "60"], cancel_event=cancel_ev, v1_api=v1,
    )
    assert rc_c == 137 and "cancelled" in err_c and cancel_ws.closed is True


@pytest.mark.asyncio
async def test_security_hardening_env_mirror_revoke_job_id_and_k8s_symlink(db_session, monkeypatch):
    from services.sandbox.protocol import (
        SandboxSessionRecycledError,
        validate_commit_sha,
        validate_job_id,
        validate_package_mirror_url,
        validate_sandbox_env,
    )

    for bad_env in ("GIT_SSH_COMMAND", "SSL_CERT_FILE", "PIP_INDEX_URL", "BASH_ENV", "HTTP_PROXY", "LD_PRELOAD"):
        with pytest.raises(SandboxPolicyError):
            validate_sandbox_env({bad_env: "evil"})
    for bad_url in ("http://169.254.169.254/latest", "https://mirror/go,direct", "https://mirror;id", "https://0.0.0.0/m", "https://[mirror"):
        with pytest.raises(SandboxPolicyError):
            validate_package_mirror_url(bad_url)
    with pytest.raises(SandboxError, match="40 lowercase hex"):
        validate_commit_sha("abcdef1")
    with pytest.raises(SandboxError, match="Invalid sandbox exec job_id"):
        validate_job_id("../other-job")

    # revoke_git_access fails closed on non-zero exit code & propagates SandboxSessionRecycledError
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "GIT_PROXY_BASE_URL", "http://127.0.0.1:8000")

    class _FailRevokeDriver(_RecordingDriver):
        async def exec(self, handle, argv, *, cwd=None, timeout_s=300):
            return ExecResult(exit_code=128, stdout="", stderr="fatal", duration_ms=5)

    class _RecycledRevokeDriver(_RecordingDriver):
        async def exec(self, handle, argv, *, cwd=None, timeout_s=300):
            raise SandboxSessionRecycledError("recycled")

    ws_id = _new_ws(db_session).id
    cred_id = _new_cred_id(db_session, ws_id)
    mgr_fail = SandboxManager(driver=_FailRevokeDriver())
    row1, _ = await mgr_fail.create_session(
        db_session, workspace_id=ws_id, task_id="REV-1", image_ref="python:3.12-slim",
        repo="acme/app", credential_id=cred_id, allow_write=False, owner_kind=OWNER_KIND_WORKFLOW_CHECK,
    )
    with pytest.raises(SandboxError, match="Failed to strip git remote"):
        await mgr_fail.revoke_git_access(db_session, workspace_id=ws_id, session_id=str(row1.id))

    mgr_rec = SandboxManager(driver=_RecycledRevokeDriver())
    row2, _ = await mgr_rec.create_session(
        db_session, workspace_id=ws_id, task_id="REV-2", image_ref="python:3.12-slim",
        repo="acme/app", credential_id=cred_id, allow_write=False, owner_kind=OWNER_KIND_WORKFLOW_CHECK,
    )
    with pytest.raises(SandboxSessionRecycledError):
        await mgr_rec.revoke_git_access(db_session, workspace_id=ws_id, session_id=str(row2.id))

    # K8sPodExecBridge refuses symlinks in read_artifacts via stat check
    bridge_mod = load_runner_module("k8s_exec_bridge")
    bridge = bridge_mod.K8sPodExecBridge(pod_exec=lambda _ns, _p, _argv, **_kw: (0, "symbolic link:12\n", ""))
    with pytest.raises(ValueError, match="regular file"):
        await bridge.read_artifacts("automatos-sandboxes", "sbx-1", ["link.txt"])


@pytest.mark.asyncio
async def test_manager_e2e_mirror_allowlist_all_three_real_runner_backends(db_session, tmp_path: Path, monkeypatch):
    import importlib.util
    from core.credentials.drivers.aws_iam import AwsAmbientCredentials

    mirror = "https://mirror.internal/simple"
    ws_id = _new_ws(db_session).id
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "SANDBOX_ALLOWED_IMAGES", f"python:3.12-slim,{_PINNED_IMG}")

    # 1) Docker backend + DockerLocalSandboxDriver via SandboxManager
    docker_mod, app_mod = load_runner_module("docker_backend"), load_runner_module("app")
    docker_runs: List[List[str]] = []

    async def fake_docker_cmd(argv, **_kw):
        docker_runs.append(list(argv))
        return 0, b"cid-1\n", b"", 5, False

    monkeypatch.setattr(docker_mod, "_run_cmd", fake_docker_cmd)
    d_cfg = docker_mod.DockerRunnerConfig(allowed_images=("python:3.12-slim",), require_internal_network=False)
    d_app = app_mod.create_runner_app(docker_mod.DockerRunnerBackend(d_cfg), auth_token="dtok")
    d_mgr = SandboxManager(driver=DockerLocalSandboxDriver(
        runner_url="http://runner.local", runner_token="dtok", transport=httpx.ASGITransport(app=d_app),
    ))
    await d_mgr.create_session(
        db_session, workspace_id=ws_id, task_id="E2E-D", image_ref="python:3.12-slim",
        egress_mode="mirror_allowlist", package_mirror_url=mirror, env={"CUSTOM_FLAG": "yes"},
    )
    run_argv = next(c for c in docker_runs if "run" in c)
    for kv in ("CUSTOM_FLAG=yes", f"PIP_INDEX_URL={mirror}", f"NPM_CONFIG_REGISTRY={mirror}", f"GOPROXY={mirror}"):
        assert kv in run_argv

    # 2) K8s backend + K8sSandboxRunnerClient via SandboxManager
    k8s_mod = load_runner_module("k8s_backend")
    k8s_manifests: List[Dict[str, Any]] = []

    def k8s_api(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/pods"):
            body = json.loads(req.content.decode())
            k8s_manifests.append(body)
            return httpx.Response(201, json={"metadata": body["metadata"], "status": {"phase": "Running", "podIP": "10.0.0.12"}})
        return httpx.Response(200, json={"status": "Success"})

    k_cfg = k8s_mod.K8sRunnerConfig(namespace="automatos-sandboxes", allowed_images=(_PINNED_IMG,))
    k_backend = k8s_mod.K8sRunnerBackend(cfg=k_cfg, sa_token="sa", transport=httpx.MockTransport(k8s_api))
    k_app = app_mod.create_runner_app(k_backend, auth_token="ktok")
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", True)
    k_mgr = SandboxManager(driver=K8sSandboxRunnerClient(
        runner_url="https://runner.internal", runner_token="ktok", transport=httpx.ASGITransport(app=k_app),
    ))
    await k_mgr.create_session(
        db_session, workspace_id=ws_id, task_id="E2E-K", image_ref=_PINNED_IMG,
        egress_mode="mirror_allowlist", package_mirror_url=mirror, env={"CUSTOM_FLAG": "yes"},
    )
    k_env = {e["name"]: e["value"] for e in k8s_manifests[-1]["spec"]["containers"][0]["env"]}
    assert k_env["CUSTOM_FLAG"] == "yes" and k_env["PIP_INDEX_URL"] == mirror and k_env["GOPROXY"] == mirror

    # 3) AgentCore server + AgentCoreSandboxDriver via SandboxManager
    srv_path = Path(__file__).resolve().parents[2] / "services" / "sandbox-runner" / "agentcore" / "server.py"
    spec = importlib.util.spec_from_file_location("agentcore_srv_e2e_mirror", srv_path)
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    ac_root = tmp_path / "ac-ws"
    ac_root.mkdir()
    ac_mgr = SandboxManager(driver=AgentCoreSandboxDriver(
        runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/sbx_e2e",
        credentials_loader=lambda: AwsAmbientCredentials("test-access-key-id", "sec", "tok"),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=srv.dispatch_operation(json.loads(r.content.decode()), root=ac_root))),
    ))
    ac_row, _ = await ac_mgr.create_session(
        db_session, workspace_id=ws_id, task_id="E2E-A", image_ref=_PINNED_IMG,
        egress_mode="mirror_allowlist", package_mirror_url=mirror, env={"CUSTOM_FLAG": "yes"},
    )
    ac_res = await ac_mgr.exec(
        db_session, workspace_id=ws_id, session_id=str(ac_row.id),
        argv=["python3", "-c", "import os; print(os.environ['CUSTOM_FLAG'], os.environ['PIP_INDEX_URL'], os.environ['NPM_CONFIG_REGISTRY'], os.environ['GOPROXY'])"],
    )
    assert ac_res.exit_code == 0 and f"yes {mirror} {mirror} {mirror}" in ac_res.stdout


@pytest.mark.asyncio
async def test_k8s_bridge_large_artifact_and_copy_files_head_framing(monkeypatch):
    import base64
    import io
    import sys
    import tarfile
    import types

    bridge_mod = load_runner_module("k8s_exec_bridge")
    junit_payload = (b"<testsuite name='big'>" + (b"<testcase name='t'/>\n" * 7500) + b"</testsuite>")
    assert len(junit_payload) > 150 * 1024
    junit_b64 = base64.b64encode(junit_payload).decode("ascii")
    recorded_cmds: List[List[str]] = []
    recorded_stdin: List[Any] = []
    ok_status = json.dumps({"status": "Success"})

    def fake_stream(_fn, _pod, _ns, *, command, **_kw):
        recorded_cmds.append(list(command))
        if command[0] == "stat":
            return _FakeWs(ok_status, stdout_chunks=[f"regular file:{len(junit_payload)}\n"], stderr_chunks=[])
        if command[0] == "base64":
            chunks = [junit_b64[i : i + 16384] for i in range(0, len(junit_b64), 16384)]
            return _FakeWs(ok_status, stdout_chunks=chunks, stderr_chunks=[])
        return _FakeWs(ok_status, stdout_chunks=[], stderr_chunks=[], written=recorded_stdin)

    fake_stream_mod = types.ModuleType("kubernetes.stream")
    fake_stream_mod.stream = fake_stream
    fake_k8s_mod = types.ModuleType("kubernetes")
    fake_k8s_mod.stream = fake_stream_mod
    monkeypatch.setitem(sys.modules, "kubernetes", fake_k8s_mod)
    monkeypatch.setitem(sys.modules, "kubernetes.stream", fake_stream_mod)
    monkeypatch.setattr(bridge_mod, "_load_core_v1_api", lambda: types.SimpleNamespace(connect_get_namespaced_pod_exec=object()))

    bridge = bridge_mod.K8sPodExecBridge()
    arts = await bridge.read_artifacts("automatos-sandboxes", "sbx-big", ["reports/junit.xml"])
    assert base64.b64decode(arts["reports/junit.xml"]) == junit_payload

    await bridge.copy_files("automatos-sandboxes", "sbx-big", {"repo/hello.txt": base64.b64encode(b"hello-world").decode("ascii")})
    assert len(recorded_stdin) == 1 and isinstance(recorded_stdin[0], str)
    expected_len = len(recorded_stdin[0])
    assert recorded_cmds[-1] == ["sh", "-c", f"head -c {expected_len} | base64 -d | tar -x -C /workspace"]
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(recorded_stdin[0])), mode="r") as tf:
        assert tf.extractfile("repo/hello.txt").read() == b"hello-world"

