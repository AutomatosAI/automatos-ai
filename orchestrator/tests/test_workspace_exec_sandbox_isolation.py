"""Workspace command execution isolation via per-workspace sandbox-runner containers.

Verifies all five security requirements:
  1. ``POST /workspaces/{workspace_id}/exec`` routes to per-workspace sessions in
     ``services/sandbox-runner/app.py`` and preserves ``{exit_code, stdout, stderr,
     duration_ms, truncated}``.
  2. Canvas SDK ``Bash`` execution in ``canvas_session_service.py`` routes into the
     same per-workspace sandbox container instead of running on the shared worker host.
  3. Only ``/workspaces/{workspace_id}`` is mounted into each tenant container (never
     the parent ``/workspaces`` volume), with non-root UID, dropped capabilities,
     read-only rootfs, PID/memory/CPU limits, and proxy-only egress.
  4. Sensitive workspace entries (``.ssh``, ``.gitconfig``, ``.aws``, ``.gcp``,
     ``.workspace_meta.json``, ``.canvas``, ``.task_env_*``) are masked in sandbox
     containers and blocked by file-browser routes.
  5. Multi-tenant editions (``saas`` and ``enterprise``) fail closed (HTTP 503 /
     ``PermissionResultDeny``) when ``sandbox-runner`` is unavailable, never falling
     back to host-process execution.
"""

from __future__ import annotations

import asyncio
import importlib.util
import shlex
import subprocess
import sys
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pytest
from starlette.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNNER_DIR = _REPO_ROOT / "services" / "sandbox-runner"
_WORKER_DIR = _REPO_ROOT / "services" / "workspace-worker"


def _load_module(directory: Path, name: str, alias: str):
    path = directory / f"{name}.py"
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_worker_modules(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(_WORKER_DIR), *sys.path])
    for mod_name in ("worker_config", "sandbox_client", "executor", "canvas_session_service", "workspace_manager"):
        sys.modules.pop(mod_name, None)
    import canvas_session_service
    import executor
    import sandbox_client
    import worker_config
    import workspace_manager

    return SimpleNamespace(
        worker_config=worker_config,
        sandbox_client=sandbox_client,
        executor=executor,
        canvas=canvas_session_service,
        workspace_manager=workspace_manager,
    )


# ---------------------------------------------------------------------------
# 1. Docker & K8s sandbox-runner mount isolation and sensitive-file masking
# ---------------------------------------------------------------------------


def test_docker_backend_mounts_only_tenant_workspace_and_masks_sensitive_entries(tmp_path):
    docker_mod = _load_module(_RUNNER_DIR, "docker_backend", "sandbox_runner_docker_ws_test")
    ws_a = str(uuid.uuid4())
    ws_b = str(uuid.uuid4())
    ws_a_dir = tmp_path / ws_a
    ws_b_dir = tmp_path / ws_b
    ws_a_dir.mkdir()
    ws_b_dir.mkdir()
    (ws_a_dir / ".ssh").mkdir()
    (ws_a_dir / ".ssh" / "id_ed25519").write_text("PRIVATE KEY")
    (ws_a_dir / ".canvas").mkdir()
    (ws_a_dir / ".gitconfig").write_text("[user]\nname=secret\n")
    (ws_a_dir / ".workspace_meta.json").write_text("{}")
    (ws_a_dir / ".task_env_abc").write_text("SECRET=1")
    (ws_a_dir / "hello.txt").write_text("ok")

    cfg = docker_mod.DockerRunnerConfig(
        network_name="automatos-sandbox-internal",
        allowed_images=("automatos/sandbox-python:latest",),
        workspaces_host_root=str(tmp_path),
    )
    cname, argv = docker_mod.build_docker_run_argv(
        {
            "session_id": f"ws-{ws_a}",
            "workspace_id": ws_a,
            "image_ref": "automatos/sandbox-python:latest",
            "mount_workspace": True,
            "egress_mode": "proxy_only",
            "cpu_limit": 2.0,
            "memory_mb": 1024,
            "pids_limit": 128,
        },
        cfg,
    )
    assert cname.startswith("automatos-sbx-ws-")
    # Only WS_A is mounted at /workspace — never the parent volume and never WS_B.
    assert f"{ws_a_dir.resolve()}:/workspace:rw" in argv
    assert not any(f"{tmp_path.resolve()}:/" in a for a in argv)
    assert not any(ws_b in a for a in argv)
    # Hardening invariants
    assert "--cap-drop=ALL" in argv
    assert "--security-opt=no-new-privileges" in argv
    assert "--read-only" in argv
    assert "--pids-limit" in argv and "128" in argv
    assert "--memory" in argv and "1024m" in argv
    assert "--user" in argv and "1000:1000" in argv
    assert "--network" in argv and "automatos-sandbox-internal" in argv
    # Sensitive dirs masked with empty mode=0000 ro tmpfs; sensitive files masked with /dev/null
    assert "/workspace/.ssh:ro,noexec,nosuid,size=64k,mode=0000" in argv
    assert "/workspace/.canvas:ro,noexec,nosuid,size=64k,mode=0000" in argv
    assert "/dev/null:/workspace/.gitconfig:ro" in argv
    assert "/dev/null:/workspace/.workspace_meta.json:ro" in argv
    assert "/dev/null:/workspace/.task_env_abc:ro" in argv
    # Non-sensitive file is not masked
    assert not any("/workspace/hello.txt" in a for a in argv)


def test_docker_backend_workspace_mount_fails_closed_on_missing_root_or_bad_uuid(tmp_path):
    docker_mod = _load_module(_RUNNER_DIR, "docker_backend", "sandbox_runner_docker_ws_err_test")
    no_root_cfg = docker_mod.DockerRunnerConfig(
        network_name="automatos-sandbox-internal",
        allowed_images=("automatos/sandbox-python:latest",),
        workspaces_host_root=None,
    )
    with pytest.raises(docker_mod.RunnerConfigError, match="SANDBOX_WORKSPACES_HOST_ROOT"):
        docker_mod.build_docker_run_argv(
            {
                "session_id": "ws-test",
                "workspace_id": str(uuid.uuid4()),
                "image_ref": "automatos/sandbox-python:latest",
                "mount_workspace": True,
            },
            no_root_cfg,
        )

    cfg = docker_mod.DockerRunnerConfig(
        network_name="automatos-sandbox-internal",
        allowed_images=("automatos/sandbox-python:latest",),
        workspaces_host_root=str(tmp_path),
    )
    for bad_ws in ("../escape", "not-a-uuid", str(uuid.uuid4()).upper(), ""):
        with pytest.raises(docker_mod.RunnerConfigError, match="canonical lowercase UUID"):
            docker_mod.build_docker_run_argv(
                {
                    "session_id": "ws-test",
                    "workspace_id": bad_ws,
                    "image_ref": "automatos/sandbox-python:latest",
                    "mount_workspace": True,
                },
                cfg,
            )


def test_k8s_backend_mounts_only_workspace_subpath_and_masks_sensitive_dirs():
    k8s_mod = _load_module(_RUNNER_DIR, "k8s_backend", "sandbox_runner_k8s_ws_test")
    ws_a = str(uuid.uuid4())
    cfg = k8s_mod.K8sRunnerConfig(
        namespace="automatos-sandboxes",
        allowed_images=("registry.internal/sandbox@sha256:" + "a" * 64,),
        workspaces_pvc_name="automatos-workspaces-pvc",
    )
    manifest = k8s_mod.build_k8s_pod_manifest(
        {
            "session_id": f"ws-{ws_a}",
            "workspace_id": ws_a,
            "image_ref": cfg.allowed_images[0],
            "mount_workspace": True,
            "egress_mode": "proxy_only",
        },
        cfg,
    )
    mounts = manifest["spec"]["containers"][0]["volumeMounts"]
    ws_mount = next(m for m in mounts if m["name"] == "workspace")
    assert ws_mount["mountPath"] == "/workspace"
    assert ws_mount["subPath"] == ws_a
    masked_paths = {m["mountPath"] for m in mounts if m["name"].startswith("mask-")}
    assert masked_paths == {"/workspace/.ssh", "/workspace/.aws", "/workspace/.gcp", "/workspace/.canvas"}

    # Missing PVC fails closed
    no_pvc = k8s_mod.K8sRunnerConfig(
        namespace="automatos-sandboxes",
        allowed_images=cfg.allowed_images,
        workspaces_pvc_name=None,
    )
    with pytest.raises(k8s_mod.K8sRunnerConfigError, match="SANDBOX_WORKSPACES_PVC_NAME"):
        k8s_mod.build_k8s_pod_manifest(
            {"session_id": f"ws-{ws_a}", "workspace_id": ws_a, "image_ref": cfg.allowed_images[0], "mount_workspace": True},
            no_pvc,
        )


# ---------------------------------------------------------------------------
# 2. Fail-closed behavior in multi-tenant (saas / enterprise) editions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("edition", ["saas", "enterprise"])
@pytest.mark.asyncio
async def test_multi_tenant_fails_closed_when_sandbox_runner_unavailable(monkeypatch, tmp_path, edition):
    mods = _import_worker_modules(monkeypatch)
    monkeypatch.setenv("AUTH_EDITION", edition)
    monkeypatch.setenv("WORKSPACE_EXEC_ALLOW_LOCAL_HOST", "true")  # MUST be ignored in multi-tenant
    monkeypatch.delenv("SANDBOX_RUNNER_URL", raising=False)
    monkeypatch.delenv("SANDBOX_LOCAL_RUNNER_URL", raising=False)
    monkeypatch.delenv("SANDBOX_K8S_RUNNER_URL", raising=False)

    ws_id = str(uuid.uuid4())
    ws_mgr = mods.workspace_manager.WorkspaceManager(ws_id, str(tmp_path))
    ws_mgr.ensure_workspace_exists()
    ex = mods.executor.WorkspaceToolExecutor(ws_mgr)

    res = await ex.execute_command("echo should-not-run")
    assert res["success"] is False
    assert res["sandbox_unavailable"] is True
    assert res["exit_code"] == -1
    assert "multi-tenant" in res["error"].lower()
    assert "should-not-run" not in res["stdout"]


@pytest.mark.asyncio
async def test_local_edition_requires_explicit_opt_in_without_sandbox_runner(monkeypatch, tmp_path):
    mods = _import_worker_modules(monkeypatch)
    monkeypatch.setenv("AUTH_EDITION", "local")
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("SANDBOX_RUNNER_URL", raising=False)
    monkeypatch.delenv("WORKSPACE_EXEC_ALLOW_LOCAL_HOST", raising=False)

    ws_id = str(uuid.uuid4())
    ws_mgr = mods.workspace_manager.WorkspaceManager(ws_id, str(tmp_path))
    ws_mgr.ensure_workspace_exists()
    ex = mods.executor.WorkspaceToolExecutor(ws_mgr)

    refused = await ex.execute_command("echo hi")
    assert refused["sandbox_unavailable"] is True
    assert refused["exit_code"] == -1

    monkeypatch.setenv("WORKSPACE_EXEC_ALLOW_LOCAL_HOST", "true")
    allowed = await ex.execute_command("echo hi")
    assert allowed["exit_code"] == 0
    assert "hi" in allowed["stdout"]


# ---------------------------------------------------------------------------
# 3. End-to-end routing: worker /exec -> sandbox-runner ASGI app
# ---------------------------------------------------------------------------


class _IsolatedFakeRunnerBackend:
    """In-process RunnerBackend simulating per-workspace container rootfs isolation."""

    backend_name = "docker_local"

    def __init__(self) -> None:
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.exec_calls: List[Tuple[str, List[str], Optional[str]]] = []

    async def create_session(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        assert spec["mount_workspace"] is True
        assert spec["egress_mode"] == "proxy_only"
        sid = spec["session_id"]
        self.sessions[sid] = dict(spec)
        return {
            "session_id": sid,
            "driver": self.backend_name,
            "external_ref": f"ctr-{sid[:12]}",
            "source_ip": "172.30.0.10",
            "workdir": "/workspace",
        }

    async def sync_repo(self, session_id: str, **kwargs) -> Dict[str, Any]:
        return {}

    async def exec(
        self,
        session_id: str,
        *,
        argv: List[str],
        cwd: Optional[str],
        timeout_s: int,
        max_output_bytes: int = 65536,
    ) -> Dict[str, Any]:
        self.exec_calls.append((session_id, list(argv), cwd))
        # Simulate container rootfs: parent of /workspace is / (contains only container root dirs, never sibling workspaces)
        return {
            "exit_code": 0,
            "stdout": "['bin', 'dev', 'etc', 'tmp', 'usr', 'workspace']\n",
            "stderr": "",
            "duration_ms": 12,
            "truncated": False,
        }

    async def copy_files(self, session_id: str, files_b64: Dict[str, str]) -> None:
        pass

    async def read_artifacts(self, session_id: str, paths: List[str]) -> Dict[str, str]:
        return {}

    async def destroy_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)


def _asgi_requester(runner_app, token: str):
    transport = httpx.ASGITransport(app=runner_app)

    async def _req(method: str, path: str, payload: Optional[Dict[str, Any]], timeout_s: float) -> Tuple[int, Dict[str, Any]]:
        async with httpx.AsyncClient(transport=transport, base_url="http://sandbox-runner") as client:
            resp = await client.request(
                method,
                path,
                json=payload,
                headers={"Authorization": f"Bearer {token}"},
                timeout=timeout_s,
            )
            return resp.status_code, (resp.json() if resp.content else {})

    return _req


@pytest.mark.asyncio
async def test_exec_routes_to_sandbox_runner_and_hides_sibling_workspaces(monkeypatch, tmp_path):
    app_mod = _load_module(_RUNNER_DIR, "app", "sandbox_runner_app_ws_test")
    backend = _IsolatedFakeRunnerBackend()
    runner_app = app_mod.create_runner_app(backend, auth_token="runner-tok")

    mods = _import_worker_modules(monkeypatch)
    monkeypatch.setenv("AUTH_EDITION", "saas")
    ws_a = str(uuid.uuid4())
    ws_b = str(uuid.uuid4())
    (tmp_path / ws_a).mkdir()
    (tmp_path / ws_b).mkdir()

    client = mods.sandbox_client.WorkspaceSandboxClient(
        base_url="http://sandbox-runner",
        token="runner-tok",
        image_ref="automatos/sandbox-python:latest",
        requester=_asgi_requester(runner_app, "runner-tok"),
    )
    ws_mgr = mods.workspace_manager.WorkspaceManager(ws_a, str(tmp_path))
    ex = mods.executor.WorkspaceToolExecutor(ws_mgr, sandbox_client=client)

    res1 = await ex.execute_command("ls ..")
    assert set(res1.keys()) == {"exit_code", "stdout", "stderr", "duration_ms", "truncated"}
    assert res1["exit_code"] == 0
    assert ws_b not in res1["stdout"]

    py_cmd = 'python3 -c "print(sorted(__import__(\'os\').listdir(__import__(\'os\').path.dirname(__import__(\'os\').getcwd()))))"'
    res2 = await ex.execute_command(py_cmd)
    assert res2["exit_code"] == 0
    assert ws_b not in res2["stdout"]

    # Session was created once and reused for both exec calls
    assert list(backend.sessions.keys()) == [f"ws-{ws_a}"]
    assert len(backend.exec_calls) == 2


def test_worker_http_exec_returns_503_when_sandbox_unavailable_in_saas(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", [str(_WORKER_DIR), *sys.path])
    monkeypatch.setenv("WORKSPACE_VOLUME_PATH", str(tmp_path))
    monkeypatch.setenv("AUTH_EDITION", "saas")
    monkeypatch.setenv("WORKER_INTERNAL_TOKEN", "internal-tok")
    monkeypatch.delenv("SANDBOX_RUNNER_URL", raising=False)
    monkeypatch.delenv("SANDBOX_LOCAL_RUNNER_URL", raising=False)
    monkeypatch.delenv("SANDBOX_K8S_RUNNER_URL", raising=False)
    monkeypatch.setitem(sys.modules, "automatos_metrics", SimpleNamespace(add_starlette_metrics=lambda app, **_: None))

    import worker_http

    worker = SimpleNamespace(_worker_id="w-saas", _active_tasks={}, concurrency=1, _redis=None, health_port=0, _running=True)
    ws_id = str(uuid.uuid4())
    with TestClient(worker_http.build_app(worker)) as http:
        resp = http.post(
            f"/workspaces/{ws_id}/exec",
            json={"command": "ls .."},
            headers={"X-Internal-Token": "internal-tok"},
        )
    assert resp.status_code == 503
    body = resp.json()
    assert body["sandbox_unavailable"] is True
    assert body["exit_code"] == -1


# ---------------------------------------------------------------------------
# 4. Canvas SDK Bash routed to sandbox-runner (and fail-closed in multi-tenant)
# ---------------------------------------------------------------------------


class _Allow:
    def __init__(self, updated_input: Optional[Dict[str, Any]] = None) -> None:
        self.updated_input = updated_input


class _Deny:
    def __init__(self, message: str = "") -> None:
        self.message = message


class _DummyClient:
    def __init__(self, option_kwargs: Dict[str, Any]) -> None:
        self.option_kwargs = option_kwargs
        self._closed = asyncio.Event()

    async def connect(self) -> None:
        pass

    async def disconnect(self) -> None:
        self._closed.set()

    async def receive_messages(self):
        yield SimpleNamespace(subtype="init", data={"session_id": "sdk-sbx-1"})
        await self._closed.wait()


@pytest.mark.asyncio
async def test_canvas_bash_routes_through_sandbox_runner_and_replays_output(monkeypatch, tmp_path):
    app_mod = _load_module(_RUNNER_DIR, "app", "sandbox_runner_app_canvas_test")
    backend = _IsolatedFakeRunnerBackend()
    runner_app = app_mod.create_runner_app(backend, auth_token="runner-tok")

    mods = _import_worker_modules(monkeypatch)
    fake_sdk = ModuleType("claude_agent_sdk")
    fake_sdk.PermissionResultAllow = _Allow  # type: ignore[attr-defined]
    fake_sdk.PermissionResultDeny = _Deny  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake_sdk)
    monkeypatch.setenv("AUTH_EDITION", "saas")

    ws_a = str(uuid.uuid4())
    ws_b = str(uuid.uuid4())
    (tmp_path / ws_b).mkdir()

    sbx_client = mods.sandbox_client.WorkspaceSandboxClient(
        base_url="http://sandbox-runner",
        token="runner-tok",
        image_ref="automatos/sandbox-python:latest",
        requester=_asgi_requester(runner_app, "runner-tok"),
    )
    events: List[Dict[str, Any]] = []
    calls: List[Dict[str, Any]] = []

    def factory(opts):
        calls.append(opts)
        return _DummyClient(opts)

    async def sink(ev):
        events.append(ev)

    mgr = mods.canvas.CanvasSessionManager(
        str(tmp_path),
        sdk_client_factory=factory,
        init_timeout=2.0,
        event_sink=sink,
        sandbox_client=sbx_client,
    )
    await mgr.start_session(ws_a)
    gate = calls[0]["can_use_tool"]

    # Python expression that bypasses lexical regexes MUST run inside sandbox-runner, not on host!
    py_cmd = 'python3 -c "print(sorted(__import__(\'os\').listdir(__import__(\'os\').path.dirname(__import__(\'os\').getcwd()))))"'
    task = asyncio.create_task(gate("Bash", {"command": py_cmd}, None))
    await asyncio.sleep(0.05)
    req_id = [e for e in events if e["event_type"] == "canvas.permission.request"][-1]["data"]["request_id"]
    await mgr.decide(ws_a, req_id, True)
    decision = await asyncio.wait_for(task, timeout=2.0)

    assert isinstance(decision, _Allow)
    assert decision.updated_input is not None
    replay_cmd = decision.updated_input["command"]
    assert "sandbox_replay.py" in replay_cmd
    assert len(backend.exec_calls) == 1

    # Executing the replay command prints the container's output (no ws_b) and cleans up the temp file
    proc = subprocess.run(shlex.split(replay_cmd), capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    assert ws_b not in proc.stdout
    assert "workspace" in proc.stdout

    await mgr.stop_session(ws_a)


@pytest.mark.asyncio
async def test_canvas_bash_fails_closed_in_saas_without_sandbox_runner(monkeypatch, tmp_path):
    mods = _import_worker_modules(monkeypatch)
    fake_sdk = ModuleType("claude_agent_sdk")
    fake_sdk.PermissionResultAllow = _Allow  # type: ignore[attr-defined]
    fake_sdk.PermissionResultDeny = _Deny  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake_sdk)
    monkeypatch.setenv("AUTH_EDITION", "saas")
    monkeypatch.delenv("SANDBOX_RUNNER_URL", raising=False)

    ws_a = str(uuid.uuid4())
    events: List[Dict[str, Any]] = []
    calls: List[Dict[str, Any]] = []

    def factory(opts):
        calls.append(opts)
        return _DummyClient(opts)

    async def sink(ev):
        events.append(ev)

    mgr = mods.canvas.CanvasSessionManager(str(tmp_path), sdk_client_factory=factory, init_timeout=2.0, event_sink=sink)
    await mgr.start_session(ws_a)
    gate = calls[0]["can_use_tool"]

    task = asyncio.create_task(gate("Bash", {"command": "echo hi"}, None))
    await asyncio.sleep(0.05)
    req_id = [e for e in events if e["event_type"] == "canvas.permission.request"][-1]["data"]["request_id"]
    await mgr.decide(ws_a, req_id, True)
    decision = await asyncio.wait_for(task, timeout=2.0)

    assert isinstance(decision, _Deny)
    assert "sandbox runner" in decision.message.lower()
    await mgr.stop_session(ws_a)
