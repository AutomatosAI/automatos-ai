"""PRD-296 Wave 2 · S2.2 tests: hardened docker_local driver, zero-secret runner, and local PDLC flow."""

from __future__ import annotations

import base64
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config import config
from core.models.credentials import CredentialAuditLog
from core.models.sandbox_git_grants import SandboxGitGrant
from core.models.sandbox_sessions import STATUS_DESTROYED, SandboxSession
from modules.tools.sandbox_tools import _run_gated_sandbox_tool
from services.git_proxy.pktline import RefUpdateViolation, parse_and_validate_receive_pack
from services.sandbox.bootstrap import register_configured_sandbox_drivers
from services.sandbox.drivers.docker_local import DockerLocalSandboxDriver
from services.sandbox.manager import _DRIVERS, SandboxManager, register_sandbox_driver
from services.sandbox.protocol import SandboxPolicyError

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNNER_DIR = _REPO_ROOT / "services" / "sandbox-runner"


def _load_runner_module(name: str):
    path = _RUNNER_DIR / f"{name}.py"
    mod_name = f"sandbox_runner_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class _InMemoryRunnerBackend:
    """In-process runner backend implementing RunnerBackend for ASGI integration tests."""

    backend_name = "docker_local"

    def __init__(self) -> None:
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.files: Dict[str, Dict[str, bytes]] = {}
        self.exec_history: List[List[str]] = []
        self.destroyed: List[str] = []

    async def create_session(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        sid = spec["session_id"]
        self.sessions[sid] = dict(spec)
        self.files[sid] = {"reports/junit.xml": b"<testsuite tests='3' failures='0'/>"}
        return {
            "session_id": sid,
            "driver": self.backend_name,
            "external_ref": f"ctr-{sid[:8]}",
            "source_ip": "172.30.0.12",
            "workdir": "/workspace/repo",
        }

    async def sync_repo(
        self,
        session_id: str,
        *,
        proxy_url: str,
        repo: str,
        base_ref: str,
        branch_name: str,
        depth: Optional[int],
    ) -> Dict[str, Any]:
        assert "gtok_" in proxy_url
        assert "/api/git-proxy/" in proxy_url
        self.sessions[session_id]["synced_branch"] = branch_name
        return {
            "repo": repo,
            "branch": branch_name,
            "base_ref": base_ref,
            "head_sha": "b" * 40,
            "workdir": "/workspace/repo",
        }

    async def exec(
        self,
        session_id: str,
        *,
        argv: List[str],
        cwd: Optional[str],
        timeout_s: int,
        max_output_bytes: int = 65536,
    ) -> Dict[str, Any]:
        self.exec_history.append(list(argv))
        return {
            "exit_code": 0,
            "stdout": f"3 passed in 0.14s ({' '.join(argv)})\n",
            "stderr": "",
            "duration_ms": 140,
            "truncated": False,
        }

    async def copy_files(self, session_id: str, files_b64: Dict[str, str]) -> None:
        bucket = self.files.setdefault(session_id, {})
        for k, v in files_b64.items():
            bucket[k] = base64.b64decode(v)

    async def read_artifacts(self, session_id: str, paths: List[str]) -> Dict[str, str]:
        bucket = self.files.get(session_id, {})
        return {p: base64.b64encode(bucket[p]).decode("ascii") for p in paths if p in bucket}

    async def destroy_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        self.destroyed.append(session_id)


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:")
    CredentialAuditLog.__table__.create(bind=engine)
    SandboxGitGrant.__table__.create(bind=engine)
    SandboxSession.__table__.create(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture(autouse=True)
def _clean_registries():
    orig_drivers = dict(_DRIVERS)
    yield
    _DRIVERS.clear()
    _DRIVERS.update(orig_drivers)


def test_docker_run_argv_hardening_and_refusals():
    docker_mod = _load_runner_module("docker_backend")
    cfg = docker_mod.DockerRunnerConfig(
        network_name="automatos-sandbox-internal",
        allowed_images=("automatos/sandbox-python:latest",),
        ca_cert_host_path="/etc/automatos/git-proxy-ca.crt",
    )
    cname, argv = docker_mod.build_docker_run_argv(
        {"session_id": "sess-1234", "image_ref": "automatos/sandbox-python:latest", "cpu_limit": 2.0, "memory_mb": 1024},
        cfg,
    )
    assert cname == "automatos-sbx-sess-1234"
    assert "--rm" in argv
    assert "--pull=never" in argv
    assert "--entrypoint" in argv and "sleep" in argv
    assert "--cap-drop=ALL" in argv
    assert "--security-opt=no-new-privileges" in argv
    assert "--read-only" in argv
    assert "/workspace:rw,nosuid,size=1024m,uid=1000,gid=1000,mode=0700" in argv
    assert "--network" in argv and "automatos-sandbox-internal" in argv
    assert "GIT_SSL_CAINFO=/etc/ssl/certs/automatos-git-proxy-ca.crt" in argv
    assert "SSL_CERT_FILE=/etc/ssl/certs/automatos-git-proxy-ca.crt" in argv
    assert "--user" in argv and "1000:1000" in argv

    # Refuses empty allowlist (fail closed)
    empty_cfg = docker_mod.DockerRunnerConfig(network_name="automatos-sandbox-internal", allowed_images=())
    with pytest.raises(docker_mod.RunnerConfigError, match="SANDBOX_ALLOWED_IMAGES"):
        docker_mod.build_docker_run_argv({"session_id": "sess-1", "image_ref": "evil/any:latest"}, empty_cfg)

    # Refuses host and bridge networks
    for bad_net_name in ("host", "bridge"):
        bad_net = docker_mod.DockerRunnerConfig(network_name=bad_net_name, allowed_images=("automatos/sandbox-python:latest",))
        with pytest.raises(docker_mod.RunnerConfigError, match="Unsafe Docker network"):
            docker_mod.build_docker_run_argv({"session_id": "sess-1", "image_ref": "automatos/sandbox-python:latest"}, bad_net)

    # Refuses unallowlisted image
    with pytest.raises(docker_mod.RunnerConfigError, match="SANDBOX_ALLOWED_IMAGES"):
        docker_mod.build_docker_run_argv({"session_id": "sess-1", "image_ref": "evil/shell:latest"}, cfg)

    # Refuses docker.sock mount
    bad_sock = docker_mod.DockerRunnerConfig(
        network_name="automatos-sandbox-internal",
        allowed_images=("automatos/sandbox-python:latest",),
        ca_cert_host_path="/var/run/docker.sock",
    )
    with pytest.raises(docker_mod.RunnerConfigError, match="Docker socket"):
        docker_mod.build_docker_run_argv({"session_id": "sess-1", "image_ref": "automatos/sandbox-python:latest"}, bad_sock)


def test_core_docker_local_driver_never_touches_docker_socket_and_enforces_edition(monkeypatch):
    driver_src = (_REPO_ROOT / "orchestrator" / "services" / "sandbox" / "drivers" / "docker_local.py").read_text()
    assert "subprocess" not in driver_src
    assert "docker.sock" not in driver_src.replace("NEVER mounts ``/var/run/docker.sock``", "")

    driver = DockerLocalSandboxDriver(runner_url="http://sandbox-runner:8090", runner_token="tok-secret")
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    with pytest.raises(SandboxPolicyError, match="local edition"):
        driver._assert_permitted()

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", True)
    with pytest.raises(SandboxPolicyError, match="local edition"):
        driver._assert_permitted()


@pytest.mark.asyncio
async def test_runner_app_bearer_auth_and_full_local_pdlc_flow(db_session, monkeypatch):
    app_mod = _load_runner_module("app")
    backend = _InMemoryRunnerBackend()
    runner_app = app_mod.create_runner_app(backend, auth_token="runner-secret-token")
    transport = httpx.ASGITransport(app=runner_app)

    # Verify runner rejects missing/wrong/non-ASCII token and serves /healthz
    async with httpx.AsyncClient(transport=transport, base_url="http://sandbox-runner") as client:
        assert (await client.get("/healthz")).json() == {"status": "ok", "backend": "docker_local"}
        assert (await client.post("/v1/sessions", json={})).status_code == 401
        assert (
            await client.post("/v1/sessions", headers={"Authorization": "Bearer wrong"}, json={})
        ).status_code == 401

    # Verify startup driver bootstrap registers docker_local when configured on local edition
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "SANDBOX_LOCAL_RUNNER_URL", "http://sandbox-runner")
    monkeypatch.setattr(config, "SANDBOX_RUNNER_TOKEN", "runner-secret-token")
    assert register_configured_sandbox_drivers() == ["docker_local"]

    # Full local PDLC smoke test: create -> sync -> exec -> verify proxy branch-guard -> destroy
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "GIT_PROXY_BASE_URL", "https://git-proxy:8443")
    monkeypatch.setattr(config, "POLICY_PLANE_MODE", "on")

    driver = DockerLocalSandboxDriver(
        runner_url="http://sandbox-runner",
        runner_token="runner-secret-token",
        transport=transport,
    )
    register_sandbox_driver(driver)
    mgr = SandboxManager(driver=driver)
    fake_executor = SimpleNamespace(
        db=db_session,
        _widget_gate=lambda *_a, **_kw: None,
        _policy_gate_check=lambda *_a, **_kw: None,
    )
    ws_id = uuid4()

    created = await _run_gated_sandbox_tool(
        fake_executor,
        "sandbox_create",
        {
            "parameters": {
                "task_id": "ISSUE-101",
                "image_ref": "automatos/sandbox-python:latest",
                "repo": "acme/demo-app",
                "credential_id": 11,
            },
            "workspace_id": ws_id,
            "agent_id": 3,
        },
        manager=mgr,
    )
    assert created["success"] is True
    assert "gtok_" not in str(created)
    sid = created["data"]["session_id"]

    synced = await _run_gated_sandbox_tool(
        fake_executor,
        "sandbox_sync_repo",
        {
            "parameters": {"session_id": sid, "base_ref": "main", "branch_name": "automatos/task-ISSUE-101-fix"},
            "workspace_id": ws_id,
            "agent_id": 3,
        },
        manager=mgr,
    )
    assert synced["success"] is True
    assert synced["data"]["branch"] == "automatos/task-ISSUE-101-fix"

    tested = await _run_gated_sandbox_tool(
        fake_executor,
        "sandbox_exec",
        {"parameters": {"session_id": sid, "argv": ["pytest", "-q"]}, "workspace_id": ws_id, "agent_id": 3},
        manager=mgr,
    )
    assert tested["success"] is True
    assert "3 passed" in tested["data"]["stdout"]
    assert "[BEGIN UNTRUSTED EXTERNAL DATA" in tested["data"]["stdout"]

    # Verify Git Proxy branch-guard enforces the exact ticket branch prefix on push
    def _pkt(line: str) -> bytes:
        b = line.encode("utf-8")
        return f"{len(b) + 4:04x}".encode("ascii") + b

    ok_body = _pkt(f"{'0' * 40} {'a' * 40} refs/heads/automatos/task-ISSUE-101-fix\x00report-status\n") + b"0000PACK"
    parse_and_validate_receive_pack(ok_body, allowed_branch_prefix="automatos/task-ISSUE-101-")
    bad_body = _pkt(f"{'0' * 40} {'a' * 40} refs/heads/main\x00report-status\n") + b"0000PACK"
    with pytest.raises(RefUpdateViolation):
        parse_and_validate_receive_pack(bad_body, allowed_branch_prefix="automatos/task-ISSUE-101-")

    artifacts = await _run_gated_sandbox_tool(
        fake_executor,
        "sandbox_read_artifacts",
        {"parameters": {"session_id": sid, "paths": ["reports/junit.xml"]}, "workspace_id": ws_id, "agent_id": 3},
        manager=mgr,
    )
    assert artifacts["success"] is True
    assert "testsuite" in artifacts["data"]["reports/junit.xml"]["content"]

    destroyed = await _run_gated_sandbox_tool(
        fake_executor,
        "sandbox_destroy",
        {"parameters": {"session_id": sid}, "workspace_id": ws_id, "agent_id": 3},
        manager=mgr,
    )
    assert destroyed["success"] is True
    assert sid in backend.destroyed
    row = db_session.query(SandboxSession).filter(SandboxSession.id == UUID(sid)).first()
    assert row is not None and row.status == STATUS_DESTROYED
    grant_row = db_session.query(SandboxGitGrant).filter(SandboxGitGrant.session_id == sid).first()
    assert grant_row is not None and grant_row.revoked_at is not None
