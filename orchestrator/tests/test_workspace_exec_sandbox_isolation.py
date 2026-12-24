"""The sandbox runner's side of workspace command isolation (opt-in, SANDBOX_RUNNER_URL).

- Each workspace container mounts that workspace alone, and both backends mask the
  same list (``workspace_masks``) whether or not the entries exist yet.
- A create request only reuses a live container or pod built from the same spec;
  one left with another spec (no workspace mount, another image) is replaced.
- A container that is really gone answers 404, so the worker recreates it; a
  command that merely prints "No such container" is not mistaken for that.
- Workspace sessions are capped (429) and idle ones are destroyed.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pytest

from tests.helpers_sandbox_runner import load_runner_module, runner_sibling

_IMAGE = "automatos/sandbox-python:latest"
_PINNED = "registry.internal/sandbox@sha256:" + "a" * 64


def _docker_cfg(docker_mod, root: Optional[str] = "/srv/automatos/workspaces"):
    return docker_mod.DockerRunnerConfig(
        network_name="automatos-sandbox-internal", allowed_images=(_IMAGE,), workspaces_host_root=root,
    )


def _ws_spec(ws_id: str, image: str = _IMAGE, **extra: Any) -> Dict[str, Any]:
    return {"session_id": f"ws-{ws_id}", "workspace_id": ws_id, "image_ref": image,
            "mount_workspace": True, "egress_mode": "proxy_only", **extra}


def _mounts_of(argv: List[str]) -> List[str]:
    return [argv[i + 1] for i, a in enumerate(argv[:-1]) if a in ("--volume", "--tmpfs")]


# ── mounts and masks ─────────────────────────────────────────────────────────


def test_docker_mounts_only_the_workspace_and_masks_the_shared_list_even_before_it_exists():
    docker_mod = load_runner_module("docker_backend", "sbx_iso_docker_mounts")
    masks = runner_sibling("workspace_masks")
    ws_a, ws_b = str(uuid.uuid4()), str(uuid.uuid4())

    _, argv = docker_mod.build_docker_run_argv(_ws_spec(ws_a, pids_limit=128), _docker_cfg(docker_mod))

    mounts = _mounts_of(argv)
    assert f"/srv/automatos/workspaces/{ws_a}:/workspace:rw" in mounts
    assert not any(m.startswith("/srv/automatos/workspaces:") for m in mounts)
    assert not any(ws_b in a for a in argv)
    for path in masks.masked_dir_paths():
        assert f"{path}:ro,noexec,nosuid,size=64k,mode=0000" in mounts
    for path in masks.masked_file_paths():
        assert f"/dev/null:{path}:ro" in mounts
    assert masks.masked_dir_paths() == ("/workspace/.canvas",)
    assert masks.masked_file_paths() == ("/workspace/.workspace_meta.json",)
    for flag in ("--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only"):
        assert flag in argv
    assert f"automatos.sandbox.spec={masks.spec_fingerprint(_ws_spec(ws_a, pids_limit=128))}" in argv


def test_docker_workspace_mount_fails_closed_on_bad_root_or_workspace_id():
    docker_mod = load_runner_module("docker_backend", "sbx_iso_docker_refusals")
    ws = str(uuid.uuid4())
    for root, message in ((None, "SANDBOX_WORKSPACES_HOST_ROOT"), ("relative/dir", "absolute host path")):
        with pytest.raises(docker_mod.RunnerConfigError, match=message):
            docker_mod.build_docker_run_argv(_ws_spec(ws), _docker_cfg(docker_mod, root))
    for bad in ("../escape", "not-a-uuid", ws.upper(), ""):
        with pytest.raises(docker_mod.RunnerConfigError, match="canonical lowercase UUID"):
            docker_mod.build_docker_run_argv({**_ws_spec(ws), "workspace_id": bad}, _docker_cfg(docker_mod))


def _k8s_manifest(k8s_mod, ws_id: str, pvc: Optional[str] = "automatos-workspaces"):
    cfg = k8s_mod.K8sRunnerConfig(namespace="automatos-sandboxes", allowed_images=(_PINNED,), workspaces_pvc_name=pvc)
    return k8s_mod.build_k8s_pod_manifest(_ws_spec(ws_id, _PINNED), cfg)


def test_k8s_mounts_the_workspace_subpath_and_masks_the_same_list_as_docker():
    k8s_mod = load_runner_module("k8s_backend", "sbx_iso_k8s_masks")
    docker_mod = load_runner_module("docker_backend", "sbx_iso_docker_same_list")
    masks = runner_sibling("workspace_masks")
    ws = str(uuid.uuid4())

    manifest = _k8s_manifest(k8s_mod, ws)
    mounts = manifest["spec"]["containers"][0]["volumeMounts"]
    volumes = {v["name"]: v for v in manifest["spec"]["volumes"]}
    workspace = next(m for m in mounts if m["name"] == "workspace")
    assert (workspace["mountPath"], workspace["subPath"]) == ("/workspace", ws)
    masked = {m["mountPath"]: m for m in mounts if m["name"].startswith("mask-")}
    for path in masks.masked_dir_paths():
        assert masked[path]["readOnly"] is True and "emptyDir" in volumes[masked[path]["name"]]
    for path in masks.masked_file_paths():
        assert masked[path]["readOnly"] is True and masked[path]["subPath"]
        assert "downwardAPI" in volumes[masked[path]["name"]]
    _, argv = docker_mod.build_docker_run_argv(_ws_spec(ws), _docker_cfg(docker_mod))
    docker_masked = {m.split(":")[0] for m in _mounts_of(argv) if m.startswith("/workspace/")}
    docker_masked |= {m.split(":")[1] for m in _mounts_of(argv) if m.startswith("/dev/null:")}
    assert set(masked) == docker_masked
    assert manifest["metadata"]["labels"]["automatos.ai/sandbox-spec"] == masks.spec_fingerprint(_ws_spec(ws, _PINNED))

    with pytest.raises(k8s_mod.K8sRunnerConfigError, match="SANDBOX_WORKSPACES_PVC_NAME"):
        _k8s_manifest(k8s_mod, ws, pvc=None)


# ── a create request reuses only the same spec ──────────────────────────────


class _FakeDocker:
    """Answers the docker CLI calls the backend makes."""

    def __init__(self, existing_label: Optional[str], running: bool = True, exec_err: bytes = b"") -> None:
        self.existing_label = existing_label
        self.running = running
        self.exec_err = exec_err
        self.calls: List[List[str]] = []

    async def __call__(self, argv, **_kw) -> Tuple[int, bytes, bytes, int, bool]:
        self.calls.append(list(argv))
        verb = argv[1]
        if verb == "network":
            return 0, b"true\n", b"", 1, False
        if verb == "inspect" and "{{.State.Running}}" in argv[3]:
            if self.existing_label is None:
                return 1, b"", b"Error: No such object", 1, False
            return 0, f"{self.existing_label}|{str(self.running).lower()}\n".encode(), b"", 1, False
        if verb == "inspect":
            return 0, b"172.30.0.9 \n", b"", 1, False
        if verb == "rm":
            self.existing_label = None
            return 0, b"", b"", 1, False
        if verb == "exec":
            return (1 if self.exec_err else 0), b"", self.exec_err, 3, False
        return 0, b"cid-123\n", b"", 1, False  # docker run


def _docker_backend(docker_mod, fake: _FakeDocker, monkeypatch):
    monkeypatch.setattr(docker_mod, "_run_cmd", fake)
    return docker_mod.DockerRunnerBackend(_docker_cfg(docker_mod))


@pytest.mark.asyncio
async def test_docker_create_reuses_a_container_built_from_the_same_spec(monkeypatch):
    docker_mod = load_runner_module("docker_backend", "sbx_iso_docker_reuse")
    masks = runner_sibling("workspace_masks")
    ws = str(uuid.uuid4())
    fake = _FakeDocker(existing_label=masks.spec_fingerprint(_ws_spec(ws)))

    info = await _docker_backend(docker_mod, fake, monkeypatch).create_session(_ws_spec(ws))

    assert info["workspace_mounted"] is True and info["workspace_id"] == ws and info["workdir"] == "/workspace"
    assert not any(call[1] in ("run", "rm") for call in fake.calls)


@pytest.mark.parametrize("label,running", [("0" * 40, True), (None, True), ("", False)])
@pytest.mark.asyncio
async def test_docker_create_replaces_a_container_from_another_spec(monkeypatch, label, running):
    """The stale-session case: a container left without the workspace mount is never reused."""
    docker_mod = load_runner_module("docker_backend", "sbx_iso_docker_replace")
    ws = str(uuid.uuid4())
    fake = _FakeDocker(existing_label=label, running=running)

    await _docker_backend(docker_mod, fake, monkeypatch).create_session(_ws_spec(ws))

    verbs = [call[1] for call in fake.calls]
    assert "run" in verbs
    if label is not None:
        assert verbs.index("rm") < verbs.index("run")


@pytest.mark.asyncio
async def test_docker_exec_reports_a_gone_container_but_not_a_command_that_says_so(monkeypatch):
    docker_mod = load_runner_module("docker_backend", "sbx_iso_docker_gone")
    limits = runner_sibling("session_limits")
    ws = str(uuid.uuid4())
    gone = _FakeDocker(existing_label=None, exec_err=b"Error response from daemon: No such container: x")
    with pytest.raises(limits.SandboxSessionNotFound):
        await _docker_backend(docker_mod, gone, monkeypatch).exec(f"ws-{ws}", argv=["true"], cwd=".")

    alive = _FakeDocker(existing_label="x", exec_err=b"No such container")
    result = await _docker_backend(docker_mod, alive, monkeypatch).exec(f"ws-{ws}", argv=["sh"], cwd=".")
    assert result["exit_code"] == 1 and "No such container" in result["stderr"]


def _k8s_backend(k8s_mod, handler):
    cfg = k8s_mod.K8sRunnerConfig(namespace="automatos-sandboxes", allowed_images=(_PINNED,),
                                  workspaces_pvc_name="automatos-workspaces", pod_poll_interval_s=0.01)
    return k8s_mod.K8sRunnerBackend(cfg=cfg, sa_token="t", transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("same_spec", [True, False])
@pytest.mark.asyncio
async def test_k8s_create_reuses_a_matching_pod_and_replaces_another(same_spec):
    k8s_mod = load_runner_module("k8s_backend", "sbx_iso_k8s_conflict")
    masks = runner_sibling("workspace_masks")
    ws = str(uuid.uuid4())
    label = masks.spec_fingerprint(_ws_spec(ws, _PINNED)) if same_spec else "stale"
    state = {"posts": 0, "deleted": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            state["posts"] += 1
            if state["posts"] == 1:
                return httpx.Response(409, json={"reason": "AlreadyExists"})
            body = json.loads(request.content)
            return httpx.Response(201, json={"metadata": body["metadata"], "status": {"phase": "Running", "podIP": "10.0.0.8"}})
        if request.method == "DELETE":
            state["deleted"] = True
            return httpx.Response(200, json={})
        if state["deleted"]:
            return httpx.Response(404, json={})
        pod = {"metadata": {"labels": {"automatos.ai/sandbox-spec": label}},
               "status": {"phase": "Running", "podIP": "10.0.0.7"}}
        return httpx.Response(200, json=pod)

    info = await _k8s_backend(k8s_mod, handler).create_session(_ws_spec(ws, _PINNED))

    assert info["workspace_mounted"] is True and info["workspace_id"] == ws
    assert (state["posts"], state["deleted"], info["source_ip"]) == (
        (1, False, "10.0.0.7") if same_spec else (2, True, "10.0.0.8"))


# ── caps, idle teardown and 404 through the app ──────────────────────────────


class _CountingBackend:
    backend_name = "docker_local"

    def __init__(self, gone: Optional[set] = None) -> None:
        self.created: List[str] = []
        self.destroyed: List[str] = []
        self.gone = gone or set()

    async def create_session(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        self.created.append(spec["session_id"])
        return {"session_id": spec["session_id"], "workdir": "/workspace", "workspace_mounted": True,
                "workspace_id": spec["workspace_id"]}

    async def exec(self, session_id: str, **_kw) -> Dict[str, Any]:
        if session_id in self.gone:
            raise runner_sibling("session_limits").SandboxSessionNotFound(session_id)
        return {"exit_code": 0, "stdout": "", "stderr": "", "duration_ms": 1, "truncated": False}

    async def destroy_session(self, session_id: str) -> None:
        self.destroyed.append(session_id)


def _runner_client(app_mod, backend, max_sessions: int = 2):
    limits = runner_sibling("session_limits")
    app = app_mod.create_runner_app(backend, auth_token="tok",
                                    limits=limits.RunnerLimits(max_workspace_sessions=max_sessions))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://runner",
                               headers={"Authorization": "Bearer tok"})
    return app, client


@pytest.mark.asyncio
async def test_app_caps_workspace_sessions_and_answers_404_for_a_gone_session():
    app_mod = load_runner_module("app", "sbx_iso_app_caps")
    ws1, ws2, ws3 = (str(uuid.uuid4()) for _ in range(3))
    backend = _CountingBackend(gone={f"ws-{ws2}"})
    _, client = _runner_client(app_mod, backend)
    async with client:
        assert (await client.post("/v1/sessions", json=_ws_spec(ws1))).status_code == 200
        assert (await client.post("/v1/sessions", json=_ws_spec(ws2))).status_code == 200
        assert (await client.post("/v1/sessions", json=_ws_spec(ws1))).status_code == 200  # same session: no new slot
        refused = await client.post("/v1/sessions", json=_ws_spec(ws3))
        assert refused.status_code == 429
        gone = await client.post(f"/v1/sessions/ws-{ws2}/exec", json={"argv": ["true"]})
        assert gone.status_code == 404
        assert (await client.post("/v1/sessions", json=_ws_spec(ws3))).status_code == 200  # ws2's slot freed
    assert f"ws-{ws3}" in backend.created


@pytest.mark.asyncio
async def test_idle_workspace_sessions_are_destroyed_and_used_ones_kept():
    limits = runner_sibling("session_limits")
    now = [1000.0]
    tracker = limits.WorkspaceSessionTracker(limits.RunnerLimits(workspace_idle_seconds=60), clock=lambda: now[0])
    tracker.admit("ws-idle")
    tracker.admit("ws-busy")
    now[0] += 50
    tracker.touch("ws-busy")
    now[0] += 20
    backend = _CountingBackend()

    reaped = await limits.reap_idle_sessions(backend, tracker)

    assert reaped == ["ws-idle"] and backend.destroyed == ["ws-idle"]
    assert tracker.live_count() == 1


@pytest.mark.parametrize("fault", [httpx.ConnectError("cluster API is away"), OSError("cannot fork")])
@pytest.mark.asyncio
async def test_a_teardown_the_network_or_the_host_refused_is_tried_again_next_pass(fault):
    limits = runner_sibling("session_limits")
    now = [1000.0]
    tracker = limits.WorkspaceSessionTracker(limits.RunnerLimits(workspace_idle_seconds=60), clock=lambda: now[0])
    tracker.admit("ws-first")
    tracker.admit("ws-second")
    now[0] += 61
    backend = _CountingBackend()
    destroy, faults = backend.destroy_session, [fault]

    async def refused_once(session_id):
        if faults:
            raise faults.pop()
        await destroy(session_id)

    backend.destroy_session = refused_once

    assert await limits.reap_idle_sessions(backend, tracker) == ["ws-second"]
    assert await limits.reap_idle_sessions(backend, tracker) == ["ws-first"]
    assert tracker.live_count() == 0


def test_runner_limits_come_from_the_environment_with_safe_defaults():
    limits = runner_sibling("session_limits")
    env = {"SANDBOX_MAX_WORKSPACE_SESSIONS": "5", "SANDBOX_WORKSPACE_IDLE_SECONDS": "",
           "SANDBOX_REAPER_INTERVAL_SECONDS": "-3"}
    assert limits.RunnerLimits.from_env(env) == limits.RunnerLimits(max_workspace_sessions=5)
