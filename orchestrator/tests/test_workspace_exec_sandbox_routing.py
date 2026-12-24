"""The worker's side of workspace command isolation: opt-in through SANDBOX_RUNNER_URL.

- With no runner configured, every edition runs commands on the worker exactly as
  before: no 503, no deny (hosted runs no runner).
- With a runner configured, commands, the git route's local operations and approved
  Canvas Bash run in the workspace's container. If the runner can't run them, the
  answer is ``sandbox_unavailable`` (503 on the HTTP routes): never the worker host.
- A session the runner hands back must mount this workspace; anything else is refused.
- With a runner, credentials are written outside the mounted workspace.
"""

from __future__ import annotations

import asyncio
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

from tests.helpers_sandbox_runner import load_runner_module

_WORKER_DIR = Path(__file__).resolve().parents[2] / "services" / "workspace-worker"
_WORKER_MODULES = (
    "worker_config", "command_policy", "sandbox_client", "sandbox_git_host", "sandbox_git",
    "executor", "canvas_sandbox_bash", "canvas_session_service", "workspace_manager", "worker_http",
)
_RUNNER_ENV = ("SANDBOX_RUNNER_URL", "SANDBOX_LOCAL_RUNNER_URL", "SANDBOX_K8S_RUNNER_URL")
_KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nnot-a-real-key\n-----END OPENSSH PRIVATE KEY-----\n"


def _worker(monkeypatch) -> SimpleNamespace:
    monkeypatch.setattr(sys, "path", [str(_WORKER_DIR), *sys.path])
    for name in _WORKER_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    import canvas_session_service
    import executor
    import sandbox_client
    import workspace_manager

    return SimpleNamespace(executor=executor, sandbox_client=sandbox_client,
                           canvas=canvas_session_service, workspace_manager=workspace_manager)


def _no_runner(monkeypatch) -> None:
    for name in _RUNNER_ENV:
        monkeypatch.delenv(name, raising=False)


def _workspace(mods, tmp_path):
    ws = mods.workspace_manager.WorkspaceManager(str(uuid.uuid4()), str(tmp_path))
    ws.ensure_workspace_exists()
    return ws


# ── no runner: today's behaviour in every edition ────────────────────────────


@pytest.mark.parametrize("edition,extra_env", [
    ("local", {}),
    ("saas", {"ENVIRONMENT": "production"}),
    ("saas", {"RAILWAY_ENVIRONMENT": "production"}),
    ("enterprise", {"ENVIRONMENT": "staging"}),
    ("saas", {"SANDBOX_RUNNER_URL": "", "SANDBOX_LOCAL_RUNNER_URL": "http://runner:8090"}),
])
@pytest.mark.asyncio
async def test_without_a_runner_commands_run_on_the_worker_as_before(monkeypatch, tmp_path, edition, extra_env):
    mods = _worker(monkeypatch)
    _no_runner(monkeypatch)
    monkeypatch.setenv("AUTH_EDITION", edition)
    for name, value in extra_env.items():
        monkeypatch.setenv(name, value)
    ws = _workspace(mods, tmp_path)

    result = await mods.executor.WorkspaceToolExecutor(ws).execute_command("touch ran-on-host && echo hi")

    assert result["exit_code"] == 0 and "hi" in result["stdout"]
    assert "sandbox_unavailable" not in result
    assert (ws.root / "ran-on-host").exists()
    assert ws.credentials_root == ws.root


def test_without_a_runner_the_exec_route_answers_200_on_hosted(monkeypatch, tmp_path):
    _worker(monkeypatch)
    _no_runner(monkeypatch)
    for name, value in {"WORKSPACE_VOLUME_PATH": str(tmp_path), "AUTH_EDITION": "saas",
                        "RAILWAY_ENVIRONMENT": "production", "WORKER_INTERNAL_TOKEN": "internal-tok"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(sys.modules, "automatos_metrics", SimpleNamespace(add_starlette_metrics=lambda app, **_: None))
    import worker_http

    worker = SimpleNamespace(_worker_id="w", _active_tasks={}, concurrency=1, _redis=None, health_port=0, _running=True)
    with TestClient(worker_http.build_app(worker)) as http:
        resp = http.post(f"/workspaces/{uuid.uuid4()}/exec", json={"command": "echo hosted"},
                         headers={"X-Internal-Token": "internal-tok"})
    assert resp.status_code == 200
    assert resp.json()["exit_code"] == 0 and "hosted" in resp.json()["stdout"]


# ── runner configured ────────────────────────────────────────────────────────


class _FakeRunnerBackend:
    """In-process runner backend: records what reaches the 'container'."""

    backend_name = "docker_local"

    def __init__(self, mounted: bool = True) -> None:
        self.specs: List[Dict[str, Any]] = []
        self.exec_calls: List[Tuple[str, List[str], Optional[str]]] = []
        self.mounted = mounted

    async def create_session(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        self.specs.append(dict(spec))
        return {"session_id": spec["session_id"], "driver": self.backend_name,
                "workdir": "/workspace" if self.mounted else "/workspace/repo",
                "workspace_id": spec["workspace_id"], "workspace_mounted": self.mounted}

    async def exec(self, session_id: str, *, argv: List[str], cwd: Optional[str], timeout_s: int,
                   max_output_bytes: int = 65536) -> Dict[str, Any]:
        self.exec_calls.append((session_id, list(argv), cwd))
        return {"exit_code": 0, "stdout": "['bin', 'tmp', 'workspace']\n", "stderr": "",
                "duration_ms": 5, "truncated": False}

    async def destroy_session(self, session_id: str) -> None:
        return None


def _requester(backend, token: str = "runner-tok"):
    app = load_runner_module("app", "sbx_route_app").create_runner_app(backend, auth_token=token)
    transport = httpx.ASGITransport(app=app)

    async def _req(method: str, path: str, payload: Optional[Dict[str, Any]], timeout_s: float):
        async with httpx.AsyncClient(transport=transport, base_url="http://runner") as client:
            resp = await client.request(method, path, json=payload, timeout=timeout_s,
                                        headers={"Authorization": f"Bearer {token}"})
            return resp.status_code, (resp.json() if resp.content else {})

    return _req


def _client(mods, requester):
    return mods.sandbox_client.WorkspaceSandboxClient(
        base_url="http://runner", token="runner-tok", image_ref="automatos/sandbox-python:latest", requester=requester)


@pytest.mark.asyncio
async def test_with_a_runner_commands_run_in_the_workspace_container(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    monkeypatch.setenv("SANDBOX_RUNNER_URL", "http://runner")
    backend = _FakeRunnerBackend()
    ws = _workspace(mods, tmp_path)
    (ws.root / "reports").mkdir(exist_ok=True)
    ex = mods.executor.WorkspaceToolExecutor(ws, sandbox_client=_client(mods, _requester(backend)))

    first = await ex.execute_command("touch not-on-host && ls ..", cwd="reports")
    await ex.execute_command("echo again")
    refused = await ex.execute_command("sudo id")

    assert set(first) == {"exit_code", "stdout", "stderr", "duration_ms", "truncated"}
    assert not (ws.root / "reports" / "not-on-host").exists()
    assert [c[2] for c in backend.exec_calls] == ["reports", "."]
    assert backend.exec_calls[0][1] == ["sh", "-c", "touch not-on-host && ls .."]
    assert "blocked by security policy" in refused["error"]  # the allowlist still applies first
    spec = backend.specs[0]
    assert len(backend.specs) == 1
    assert (spec["session_id"], spec["mount_workspace"], spec["egress_mode"]) == (f"ws-{ws.workspace_id}", True, "proxy_only")
    assert (ws.root / ".canvas").is_dir() and (ws.root / ".workspace_meta.json").is_file()


@pytest.mark.asyncio
async def test_with_a_runner_a_search_runs_in_the_container_with_its_pattern_as_one_argument(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    monkeypatch.setenv("SANDBOX_RUNNER_URL", "http://runner")
    backend = _FakeRunnerBackend()
    ws = _workspace(mods, tmp_path)
    ex = mods.executor.WorkspaceToolExecutor(ws, sandbox_client=_client(mods, _requester(backend)))

    await ex.search_files("mount'; touch x | sudo id", include="*.py", path="reports")

    (_, argv, cwd), = backend.exec_calls
    assert argv[:2] == ["sh", "-c"] and cwd == "reports"
    assert shlex.split(argv[2]) == ["grep", "-rnsE", "--include=*.py", "--", "mount'; touch x | sudo id", "."]


@pytest.mark.asyncio
async def test_a_configured_but_unreachable_runner_fails_closed(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    monkeypatch.setenv("AUTH_EDITION", "local")
    monkeypatch.setenv("SANDBOX_RUNNER_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("SANDBOX_RUNNER_TOKEN", "tok")
    monkeypatch.setenv("SANDBOX_WORKSPACE_IMAGE", "automatos/sandbox-python:latest")
    ws = _workspace(mods, tmp_path)

    result = await mods.executor.WorkspaceToolExecutor(ws).execute_command("touch must-not-exist")

    assert result["sandbox_unavailable"] is True and result["exit_code"] == -1
    assert "127.0.0.1" not in result["error"]
    assert not (ws.root / "must-not-exist").exists()


def test_the_exec_route_answers_503_when_the_runner_is_unreachable(monkeypatch, tmp_path):
    _worker(monkeypatch)
    for name, value in {"WORKSPACE_VOLUME_PATH": str(tmp_path), "AUTH_EDITION": "local",
                        "WORKER_INTERNAL_TOKEN": "internal-tok", "SANDBOX_RUNNER_URL": "http://127.0.0.1:9",
                        "SANDBOX_RUNNER_TOKEN": "tok", "SANDBOX_WORKSPACE_IMAGE": "img:1"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(sys.modules, "automatos_metrics", SimpleNamespace(add_starlette_metrics=lambda app, **_: None))
    import worker_http

    worker = SimpleNamespace(_worker_id="w", _active_tasks={}, concurrency=1, _redis=None, health_port=0, _running=True)
    with TestClient(worker_http.build_app(worker)) as http:
        resp = http.post(f"/workspaces/{uuid.uuid4()}/exec", json={"command": "echo x"},
                         headers={"X-Internal-Token": "internal-tok"})
    assert resp.status_code == 503 and resp.json()["sandbox_unavailable"] is True


@pytest.mark.parametrize("status,body,message", [
    (200, {"workdir": "/workspace/repo", "workspace_mounted": False}, "could not run"),
    (502, {"detail": "Conflict. The container name is already in use"}, "could not run"),
    (429, {"detail": "at its limit"}, "at capacity"),
])
@pytest.mark.asyncio
async def test_a_session_that_does_not_mount_this_workspace_is_refused(monkeypatch, tmp_path, status, body, message):
    """The old client took 'already in use' as success and could reuse a stale session."""
    mods = _worker(monkeypatch)
    ws = _workspace(mods, tmp_path)
    calls: List[str] = []

    async def requester(method, path, payload, timeout_s):
        calls.append(path)
        return status, {**body, "workspace_id": ws.workspace_id}

    ex = mods.executor.WorkspaceToolExecutor(ws, sandbox_client=_client(mods, requester))
    result = await ex.execute_command("echo hi")

    assert result["sandbox_unavailable"] is True and message in result["error"].lower()
    assert calls == ["/v1/sessions"]


@pytest.mark.asyncio
async def test_a_reaped_session_is_created_again_once(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    ws = _workspace(mods, tmp_path)
    answers = iter([404, 200])
    calls: List[str] = []

    async def requester(method, path, payload, timeout_s):
        calls.append(path)
        if path == "/v1/sessions":
            return 200, {"workdir": "/workspace", "workspace_mounted": True, "workspace_id": ws.workspace_id}
        status = next(answers)
        return status, ({"exit_code": 0, "stdout": "ok"} if status == 200 else {"detail": "gone"})

    client = _client(mods, requester)
    result = await mods.executor.WorkspaceToolExecutor(ws, sandbox_client=client).execute_command("echo ok")

    assert result["exit_code"] == 0
    assert calls == ["/v1/sessions", f"/v1/sessions/ws-{ws.workspace_id}/exec"] * 2


# ── credentials stay out of the mounted workspace ────────────────────────────


def test_with_a_runner_credentials_are_written_outside_the_workspace(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    monkeypatch.setenv("SANDBOX_RUNNER_URL", "http://runner")
    ws = _workspace(mods, tmp_path)
    (ws.root / ".ssh").mkdir()
    (ws.root / ".ssh" / "id_ed25519").write_text(_KEY)  # left by a run without a runner
    (ws.root / ".task_env_old").write_text("TOKEN=1")

    ws.prepare_for_sandbox()
    ws.inject_credentials("t1", {"ssh_private_key": _KEY, "git_name": "Auto", "env_vars": {"TOKEN": "x"}})

    private = tmp_path / ".worker-private" / ws.workspace_id
    assert ws.credentials_root == private
    assert (private / ".ssh" / "id_ed25519").read_text() == _KEY
    assert (private / ".gitconfig").exists() and (private / ".task_env_t1").exists()
    leaked = [p for p in ws.root.rglob("*") if p.is_file() and _KEY in p.read_text(errors="ignore")]
    assert leaked == [] and not list(ws.root.glob(".task_env_*"))
    ws.cleanup_task("t1", clear_credentials=True)
    assert not (private / ".ssh").exists() and not (private / ".task_env_t1").exists()


# ── Canvas Bash ──────────────────────────────────────────────────────────────


class _Allow:
    def __init__(self, updated_input: Optional[Dict[str, Any]] = None) -> None:
        self.updated_input = updated_input


class _Deny:
    def __init__(self, message: str = "") -> None:
        self.message = message


class _DummySdk:
    def __init__(self, options: Dict[str, Any]) -> None:
        self.options = options
        self._closed = asyncio.Event()

    async def connect(self) -> None:
        return None

    async def disconnect(self) -> None:
        self._closed.set()

    async def receive_messages(self):
        yield SimpleNamespace(subtype="init", data={"session_id": "sdk-1"})
        await self._closed.wait()


async def _approved_bash(mods, tmp_path, monkeypatch, tool_input, client=None):
    sdk = ModuleType("claude_agent_sdk")
    sdk.PermissionResultAllow, sdk.PermissionResultDeny = _Allow, _Deny  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    events: List[Dict[str, Any]] = []
    calls: List[Dict[str, Any]] = []

    async def sink(event):
        events.append(event)

    mgr = mods.canvas.CanvasSessionManager(str(tmp_path), sdk_client_factory=lambda o: calls.append(o) or _DummySdk(o),
                                           init_timeout=2.0, event_sink=sink, sandbox_client=client)
    ws_id = str(uuid.uuid4())
    await mgr.start_session(ws_id)
    task = asyncio.create_task(calls[0]["can_use_tool"]("Bash", tool_input, None))
    await asyncio.sleep(0.05)
    request = [e for e in events if e["event_type"] == "canvas.permission.request"][-1]
    await mgr.decide(ws_id, request["data"]["request_id"], True)
    decision = await asyncio.wait_for(task, timeout=2.0)
    await mgr.stop_session(ws_id)
    return decision


@pytest.mark.asyncio
async def test_without_a_runner_canvas_bash_is_allowed_as_before(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    _no_runner(monkeypatch)
    monkeypatch.setenv("AUTH_EDITION", "saas")

    decision = await _approved_bash(mods, tmp_path, monkeypatch, {"command": "echo hi"})

    assert isinstance(decision, _Allow) and decision.updated_input is None


@pytest.mark.asyncio
async def test_with_a_runner_canvas_bash_runs_in_the_container_and_replays_its_output(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    backend = _FakeRunnerBackend()

    decision = await _approved_bash(mods, tmp_path, monkeypatch, {"command": "ls", "cwd": "reports"},
                                    client=_client(mods, _requester(backend)))

    assert isinstance(decision, _Allow) and "sandbox_replay.py" in decision.updated_input["command"]
    assert backend.exec_calls[0][1:] == (["sh", "-c", "ls"], "reports")
    replay = subprocess.run(shlex.split(decision.updated_input["command"]), capture_output=True, text=True, check=False)
    assert replay.returncode == 0 and "workspace" in replay.stdout


def test_canvas_bash_cwd_is_taken_from_the_workspace_root_not_the_worker_cwd(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    import canvas_sandbox_bash

    ws = _workspace(mods, tmp_path)
    elsewhere = tmp_path / "worker-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    assert canvas_sandbox_bash.sandbox_cwd(ws, "reports") == "reports"
    assert canvas_sandbox_bash.sandbox_cwd(ws, str(ws.root / "reports")) == "reports"
    assert canvas_sandbox_bash.sandbox_cwd(ws, None) == "."
    for outside in (str(tmp_path), "../other", "/etc"):
        with pytest.raises(ValueError):
            canvas_sandbox_bash.sandbox_cwd(ws, outside)


@pytest.mark.asyncio
async def test_canvas_bash_with_a_cwd_outside_the_workspace_is_denied_not_raised(monkeypatch, tmp_path):
    mods = _worker(monkeypatch)
    import canvas_sandbox_bash

    backend = _FakeRunnerBackend()
    ws = _workspace(mods, tmp_path)

    decision = await canvas_sandbox_bash.run_bash_in_sandbox(
        ws, {"command": "ls", "cwd": "../other"}, _client(mods, _requester(backend)), _Allow, _Deny)

    assert isinstance(decision, _Deny) and "inside this workspace" in decision.message
    assert backend.exec_calls == []
