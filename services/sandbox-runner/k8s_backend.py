"""Hardened Enterprise Kubernetes Pod backend for ``sandbox-runner`` (PRD-296 Wave 3 · S3.2).

Lives exclusively in the dedicated ``sandbox-runner`` service — NEVER imported by the core
Automatos API. Holds a narrow namespace-scoped Kubernetes Role in ``automatos-sandboxes``
only, enforces Kubernetes ``restricted`` PodSecurity, fails closed when
``SANDBOX_ALLOWED_IMAGES`` is unset, defaults to ``@sha256:`` image digest pinning, and
polls newly created pods until ``Running`` with a real ``podIP`` (so ``gtok_*`` grants are
always IP-bound).
"""

from __future__ import annotations

import asyncio
import inspect
import os
import posixpath
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

import httpx
from k8s_exec_bridge import K8sPodExecBridge, _default_pod_exec
from session_limits import SandboxSessionNotFound, collect_safe_env, evict_terminal_jobs
from workspace_masks import (
    WORKSPACE_MOUNT_PATH,
    is_canonical_workspace_id,
    masked_dir_paths,
    masked_file_paths,
    spec_fingerprint,
)

_SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,80}$")
_SAFE_IMAGE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/@-]{1,240}$")
_FORBIDDEN_NAMESPACES = frozenset({"default", "kube-system", "kube-public", "kube-node-lease"})
_ALLOWED_EGRESS_MODES = frozenset({"none", "proxy_only", "mirror_allowlist"})
_SA_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
_SA_CA_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
_SPEC_LABEL = "automatos.ai/sandbox-spec"
# An empty read-only file for each masked file: a one-item downwardAPI volume
# mounted by subPath (allowed under ``restricted`` PodSecurity, holds no secret).
_MASK_FILE_ITEM = "masked"


class K8sRunnerConfigError(ValueError):
    """Raised when a Kubernetes sandbox pod request violates hardening invariants."""


class K8sRunnerApiError(RuntimeError):
    """Raised when the Kubernetes API returns an error for a sandbox pod operation."""


@dataclass(frozen=True)
class K8sRunnerConfig:
    namespace: str = "automatos-sandboxes"
    allowed_images: Tuple[str, ...] = ()
    require_pinned_digest: bool = True
    api_base_url: str = "https://kubernetes.default.svc"
    ephemeral_storage_mb: int = 2048
    ca_bundle_configmap: Optional[str] = None
    pod_ready_timeout_s: float = 60.0
    pod_poll_interval_s: float = 0.5
    workspaces_pvc_name: Optional[str] = None
    package_mirror_url: Optional[str] = None

    @classmethod
    def from_env(cls) -> "K8sRunnerConfig":
        ns = (os.getenv("SANDBOX_K8S_NAMESPACE") or "automatos-sandboxes").strip()
        raw_imgs = (os.getenv("SANDBOX_ALLOWED_IMAGES") or "").strip()
        allowed = tuple(i.strip() for i in raw_imgs.split(",") if i.strip())
        require_digest = (os.getenv("SANDBOX_REQUIRE_IMAGE_DIGEST") or "true").strip().lower() in ("1", "true", "yes")
        host = (os.getenv("KUBERNETES_SERVICE_HOST") or "kubernetes.default.svc").strip()
        port = (os.getenv("KUBERNETES_SERVICE_PORT") or "443").strip()
        ca_cm = (os.getenv("SANDBOX_GIT_PROXY_CA_CONFIGMAP") or "").strip() or None
        ws_pvc = (os.getenv("SANDBOX_WORKSPACES_PVC_NAME") or "").strip() or None
        mirror = (os.getenv("SANDBOX_PACKAGE_MIRROR_URL") or "").strip().rstrip("/") or None
        return cls(
            namespace=ns,
            allowed_images=allowed,
            require_pinned_digest=require_digest,
            api_base_url=f"https://{host}:{port}",
            ca_bundle_configmap=ca_cm,
            workspaces_pvc_name=ws_pvc,
            package_mirror_url=mirror,
        )


def _pod_name(session_id: str) -> str:
    clean = str(session_id or "").strip().lower()
    if not _SAFE_SESSION_RE.match(clean):
        raise K8sRunnerConfigError("Invalid sandbox session_id.")
    slug = re.sub(r"[^a-z0-9-]", "-", clean)[:45].strip("-")
    return f"sbx-{slug}"


def _validate_namespace(namespace: str) -> str:
    clean = str(namespace or "").strip()
    if not clean or clean in _FORBIDDEN_NAMESPACES:
        raise K8sRunnerConfigError(f"Sandbox namespace '{clean}' is forbidden.")
    return clean


def _validate_image(image_ref: str, cfg: K8sRunnerConfig) -> str:
    clean = str(image_ref or "").strip()
    if not clean or not _SAFE_IMAGE_RE.match(clean):
        raise K8sRunnerConfigError("Invalid sandbox container image reference.")
    if not cfg.allowed_images:
        raise K8sRunnerConfigError("SANDBOX_ALLOWED_IMAGES must be configured (fail-closed).")
    if clean not in cfg.allowed_images:
        raise K8sRunnerConfigError(f"Image '{clean}' is not in configured SANDBOX_ALLOWED_IMAGES.")
    if cfg.require_pinned_digest and "@sha256:" not in clean:
        raise K8sRunnerConfigError("Sandbox image must be pinned by @sha256 digest.")
    return clean


def _validate_rel_path(path: str, *, allow_dot: bool = False) -> str:
    raw = str(path or "").strip()
    if allow_dot and raw == ".":
        return "."
    if not raw or raw.startswith("/") or "\x00" in raw or "\\" in raw:
        raise K8sRunnerConfigError(f"Invalid relative sandbox path: {path!r}")
    norm = posixpath.normpath(raw)
    if norm in ("", ".", "..") or norm.startswith("../"):
        raise K8sRunnerConfigError(f"Path traversal forbidden in sandbox path: {path!r}")
    return norm


def _validate_workspace_id(workspace_id: str) -> str:
    clean = str(workspace_id or "").strip()
    if not is_canonical_workspace_id(clean):
        raise K8sRunnerConfigError("workspace_id must be a canonical lowercase UUID.")
    return clean


def _workspace_mask_volumes() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Mask the worker's own state with the list the Docker backend uses too."""
    volumes: List[Dict[str, Any]] = []
    mounts: List[Dict[str, Any]] = []
    for idx, path in enumerate(masked_dir_paths()):
        volumes.append({"name": f"mask-dir-{idx}", "emptyDir": {"sizeLimit": "1Mi"}})
        mounts.append({"name": f"mask-dir-{idx}", "mountPath": path, "readOnly": True})
    for idx, path in enumerate(masked_file_paths()):
        item = {"path": _MASK_FILE_ITEM, "fieldRef": {"fieldPath": "metadata.namespace"}}
        volumes.append({"name": f"mask-file-{idx}", "downwardAPI": {"items": [item]}})
        mounts.append({"name": f"mask-file-{idx}", "mountPath": path, "subPath": _MASK_FILE_ITEM, "readOnly": True})
    return volumes, mounts


def _pod_volumes_and_mounts(
    cfg: K8sRunnerConfig,
    *,
    mount_workspace: bool = False,
    workspace_id: str = "",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, str]]]:
    if mount_workspace:
        if not cfg.workspaces_pvc_name:
            raise K8sRunnerConfigError("SANDBOX_WORKSPACES_PVC_NAME must be configured to mount a workspace.")
        ws_id = _validate_workspace_id(workspace_id)
        mask_volumes, mask_mounts = _workspace_mask_volumes()
        volumes: List[Dict[str, Any]] = [
            {"name": "workspace", "persistentVolumeClaim": {"claimName": cfg.workspaces_pvc_name}},
            {"name": "tmp", "emptyDir": {"sizeLimit": "256Mi"}},
            *mask_volumes,
        ]
        mounts: List[Dict[str, Any]] = [
            {"name": "workspace", "mountPath": WORKSPACE_MOUNT_PATH, "subPath": ws_id},
            {"name": "tmp", "mountPath": "/tmp"},
            *mask_mounts,
        ]
    else:
        volumes = [
            {"name": "workspace", "emptyDir": {"sizeLimit": f"{cfg.ephemeral_storage_mb}Mi"}},
            {"name": "tmp", "emptyDir": {"sizeLimit": "256Mi"}},
        ]
        mounts = [
            {"name": "workspace", "mountPath": "/workspace"},
            {"name": "tmp", "mountPath": "/tmp"},
        ]
    env: List[Dict[str, str]] = [{"name": "HOME", "value": "/tmp"}]
    if cfg.ca_bundle_configmap:
        volumes.append({"name": "git-proxy-ca", "configMap": {"name": cfg.ca_bundle_configmap}})
        mounts.append({"name": "git-proxy-ca", "mountPath": "/etc/ssl/automatos", "readOnly": True})
        env.extend([
            {"name": "GIT_SSL_CAINFO", "value": "/etc/ssl/automatos/ca.crt"},
            {"name": "SSL_CERT_FILE", "value": "/etc/ssl/automatos/ca.crt"},
        ])
    return volumes, mounts, env


def _sandbox_container_spec(
    *,
    image_ref: str,
    ttl_s: int,
    cpu_limit: float,
    memory_mb: int,
    ephemeral_storage_mb: int,
    mounts: List[Dict[str, Any]],
    env: List[Dict[str, str]],
) -> Dict[str, Any]:
    return {
        "name": "sandbox",
        "image": image_ref,
        "command": ["sleep", str(ttl_s)],
        "workingDir": "/workspace",
        "env": env,
        "securityContext": {
            "allowPrivilegeEscalation": False,
            "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]},
        },
        "resources": {
            "requests": {"cpu": "250m", "memory": f"{min(memory_mb, 512)}Mi", "ephemeral-storage": "512Mi"},
            "limits": {
                "cpu": f"{int(cpu_limit * 1000)}m",
                "memory": f"{memory_mb}Mi",
                "ephemeral-storage": f"{ephemeral_storage_mb}Mi",
            },
        },
        "volumeMounts": mounts,
    }


def _pod_metadata(pod_name: str, namespace: str, spec: Mapping[str, Any], egress_mode: str) -> Dict[str, Any]:
    session_id = str(spec.get("session_id") or "")
    return {
        "name": pod_name,
        "namespace": namespace,
        "labels": {
            "app.kubernetes.io/component": "coding-sandbox",
            "app.kubernetes.io/managed-by": "automatos-sandbox-runner",
            "automatos.ai/sandbox-session": session_id[:63],
            "automatos.ai/egress-mode": egress_mode,
            _SPEC_LABEL: spec_fingerprint(spec),
        },
    }


def _pod_security_context() -> Dict[str, Any]:
    return {
        "runAsNonRoot": True,
        "runAsUser": 1000,
        "runAsGroup": 1000,
        "fsGroup": 1000,
        "seccompProfile": {"type": "RuntimeDefault"},
    }


def _extra_container_env(spec: Mapping[str, Any], cfg: K8sRunnerConfig) -> List[Dict[str, str]]:
    mirror = str(spec.get("package_mirror_url") or cfg.package_mirror_url or "").strip().rstrip("/") or None
    try:
        merged = collect_safe_env(spec.get("env"), mirror_url=mirror)
    except ValueError as exc:
        raise K8sRunnerConfigError(str(exc)) from None
    return [{"name": key, "value": merged[key]} for key in sorted(merged)]


def _truncate_utf8(text: str, max_bytes: int) -> Tuple[str, bool]:
    encoded = (text or "").encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text or "", False
    return encoded[:max(0, max_bytes)].decode("utf-8", errors="ignore"), True


def build_k8s_pod_manifest(spec: Mapping[str, Any], cfg: K8sRunnerConfig) -> Dict[str, Any]:
    """Build a Kubernetes Pod manifest conforming strictly to ``restricted`` PodSecurity."""
    namespace = _validate_namespace(cfg.namespace)
    session_id = str(spec.get("session_id") or "")
    pod_name = _pod_name(session_id)
    image_ref = _validate_image(str(spec.get("image_ref") or ""), cfg)
    egress_mode = str(spec.get("egress_mode") or "proxy_only").strip()
    if egress_mode not in _ALLOWED_EGRESS_MODES:
        raise K8sRunnerConfigError(f"Unsupported sandbox egress_mode '{egress_mode}'.")
    cpu_limit = max(0.25, min(float(spec.get("cpu_limit") or 2.0), 8.0))
    memory_mb = max(256, min(int(spec.get("memory_mb") or 2048), 16384))
    ttl_s = max(60, min(int(spec.get("ttl_seconds") or 3600), 14400))
    volumes, mounts, base_env = _pod_volumes_and_mounts(
        cfg,
        mount_workspace=bool(spec.get("mount_workspace")),
        workspace_id=str(spec.get("workspace_id") or ""),
    )
    # Apply caller/mirror env BEFORE HOME and CA cert env so operator CA settings always win.
    env = [*_extra_container_env(spec, cfg), *base_env]
    container = _sandbox_container_spec(
        image_ref=image_ref, ttl_s=ttl_s, cpu_limit=cpu_limit,
        memory_mb=memory_mb, ephemeral_storage_mb=cfg.ephemeral_storage_mb, mounts=mounts, env=env,
    )
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": _pod_metadata(pod_name, namespace, spec, egress_mode),
        "spec": {
            "restartPolicy": "Never",
            "activeDeadlineSeconds": ttl_s,
            "automountServiceAccountToken": False,
            "hostNetwork": False,
            "hostPID": False,
            "hostIPC": False,
            "securityContext": _pod_security_context(),
            "containers": [container],
            "volumes": volumes,
        },
    }


def _scrub_gtok(text: str) -> str:
    return re.sub(r"gtok_[A-Za-z0-9._-]+", "gtok_[REDACTED]", text)


def build_k8s_exec_argv(
    argv: Sequence[str],
    *,
    cwd: Optional[str],
    timeout_s: int,
    env: Optional[Mapping[str, str]] = None,
    default_workdir: str = "/workspace",
) -> List[str]:
    """Build shell-free ``env --chdir=<dir> -- [K=V...] timeout -s KILL -- <t> <argv...>`` command."""
    if not argv or isinstance(argv, (str, bytes)):
        raise K8sRunnerConfigError("argv must be a non-empty list of strings.")
    workdir = default_workdir
    if cwd:
        rel = _validate_rel_path(cwd, allow_dot=True)
        workdir = "/workspace" if rel == "." else posixpath.join("/workspace", rel)
    clamped = max(1, min(int(timeout_s), 3600))
    env_pairs = [
        f"{item['name']}={item['value']}"
        for item in _extra_container_env({"env": dict(env or {})}, K8sRunnerConfig(package_mirror_url=None))
    ]
    return ["env", f"--chdir={workdir}", "--", *env_pairs, "timeout", "-s", "KILL", "--", str(clamped), *argv]


class K8sRunnerBackend:
    """Kubernetes Pod API backend for ``k8s_sandbox_runner`` (Enterprise edition)."""

    backend_name = "k8s_sandbox_runner"

    def __init__(
        self,
        cfg: Optional[K8sRunnerConfig] = None,
        *,
        sa_token: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        exec_executor: Any = None,
        pod_exec: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._cfg = cfg or K8sRunnerConfig.from_env()
        self._sa_token = sa_token
        self._transport = transport
        self._exec_executor = exec_executor if exec_executor is not None else K8sPodExecBridge(pod_exec or _default_pod_exec)
        self._pods: Dict[str, str] = {}
        self._pod_gens: Dict[str, int] = {}
        self._gen_seq: int = 0
        self._synced: Dict[str, bool] = {}
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def _bearer_token(self) -> str:
        if self._sa_token is not None:
            return self._sa_token
        try:
            with open(_SA_TOKEN_PATH, "r", encoding="utf-8") as fh:
                return fh.read().strip()
        except OSError as exc:
            raise K8sRunnerApiError("Kubernetes ServiceAccount token unavailable.") from exc

    def _client_kwargs(self, timeout_s: float) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "base_url": self._cfg.api_base_url,
            "timeout": timeout_s,
            "headers": {"Authorization": f"Bearer {self._bearer_token()}", "Accept": "application/json"},
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        elif os.path.exists(_SA_CA_PATH):
            kwargs["verify"] = _SA_CA_PATH
        return kwargs

    async def _poll_pod_running_ip(self, client: httpx.AsyncClient, ns: str, pod_name: str) -> str:
        deadline = time.monotonic() + max(1.0, self._cfg.pod_ready_timeout_s)
        while time.monotonic() < deadline:
            resp = await client.get(f"/api/v1/namespaces/{ns}/pods/{pod_name}")
            if resp.status_code >= 400:
                raise K8sRunnerApiError(f"K8s pod poll failed ({resp.status_code}): {_scrub_gtok(resp.text[:300])}")
            status = (resp.json() or {}).get("status") or {}
            phase = str(status.get("phase") or "")
            pod_ip = str(status.get("podIP") or "").strip()
            if phase == "Running" and pod_ip:
                return pod_ip
            if phase in ("Failed", "Succeeded"):
                raise K8sRunnerApiError(f"Sandbox pod terminated unexpectedly in phase '{phase}'.")
            await asyncio.sleep(self._cfg.pod_poll_interval_s)
        raise K8sRunnerApiError("Timed out waiting for sandbox pod to reach Running with podIP.")

    async def _wait_until_deleted(self, client: httpx.AsyncClient, ns: str, pod_name: str) -> None:
        deadline = time.monotonic() + max(1.0, self._cfg.pod_ready_timeout_s)
        while time.monotonic() < deadline:
            resp = await client.get(f"/api/v1/namespaces/{ns}/pods/{pod_name}")
            if resp.status_code == 404:
                return
            await asyncio.sleep(self._cfg.pod_poll_interval_s)
        raise K8sRunnerApiError("Timed out waiting for a stale sandbox pod to be deleted.")

    async def _reuse_or_replace(
        self, client: httpx.AsyncClient, manifest: Mapping[str, Any],
    ) -> Optional[str]:
        """Handle a create that hit an existing pod of the same name.

        The pod is reused (its IP returned) only when it was built from this exact
        spec and is running; otherwise it is deleted and None tells the caller to
        create the pod again. A pod from an older spec is never reused.
        """
        ns, pod_name = manifest["metadata"]["namespace"], manifest["metadata"]["name"]
        resp = await client.get(f"/api/v1/namespaces/{ns}/pods/{pod_name}")
        if resp.status_code < 400:
            pod = resp.json() or {}
            labels = (pod.get("metadata") or {}).get("labels") or {}
            status = pod.get("status") or {}
            pod_ip = str(status.get("podIP") or "").strip()
            wanted = manifest["metadata"]["labels"][_SPEC_LABEL]
            if labels.get(_SPEC_LABEL) == wanted and status.get("phase") == "Running" and pod_ip:
                return pod_ip
        await client.delete(f"/api/v1/namespaces/{ns}/pods/{pod_name}", params={"gracePeriodSeconds": "0"})
        await self._wait_until_deleted(client, ns, pod_name)
        return None

    async def _post_pod(self, client: httpx.AsyncClient, manifest: Mapping[str, Any]) -> str:
        """Create the pod and return its IP once it runs ("" while still pending)."""
        ns = manifest["metadata"]["namespace"]
        resp = await client.post(f"/api/v1/namespaces/{ns}/pods", json=manifest)
        if resp.status_code == 409:
            reused_ip = await self._reuse_or_replace(client, manifest)
            if reused_ip:
                return reused_ip
            resp = await client.post(f"/api/v1/namespaces/{ns}/pods", json=manifest)
        if resp.status_code >= 400:
            raise K8sRunnerApiError(f"K8s pod create failed ({resp.status_code}): {_scrub_gtok(resp.text[:300])}")
        status = (resp.json() if resp.content else {}).get("status") or {}
        return str(status.get("podIP") or "").strip() if status.get("phase") == "Running" else ""

    async def create_session(self, spec: Mapping[str, Any]) -> Dict[str, Any]:
        manifest = build_k8s_pod_manifest(spec, self._cfg)
        ns = manifest["metadata"]["namespace"]
        pod_name = manifest["metadata"]["name"]
        async with httpx.AsyncClient(**self._client_kwargs(60.0)) as client:
            pod_ip = await self._post_pod(client, manifest)
            if not pod_ip:
                try:
                    pod_ip = await self._poll_pod_running_ip(client, ns, pod_name)
                except Exception:
                    await client.delete(f"/api/v1/namespaces/{ns}/pods/{pod_name}", params={"gracePeriodSeconds": "0"})
                    raise
        session_id = str(spec["session_id"])
        self._gen_seq += 1
        self._pods[session_id] = pod_name
        self._pod_gens[session_id] = self._gen_seq
        self._synced[session_id] = False
        return {
            "session_id": session_id,
            "driver": self.backend_name,
            "external_ref": f"{ns}/{pod_name}",
            "source_ip": pod_ip,
            "workdir": WORKSPACE_MOUNT_PATH if spec.get("mount_workspace") else "/workspace/repo",
            "workspace_id": str(spec.get("workspace_id") or ""),
            "workspace_mounted": bool(spec.get("mount_workspace")),
        }

    def _forget_session_state(self, session_id: str, expected_gen: Optional[int] = None) -> None:
        if expected_gen is not None and self._pod_gens.get(session_id) != expected_gen:
            return
        self._pods.pop(session_id, None)
        self._pod_gens.pop(session_id, None)
        self._synced.pop(session_id, None)

    async def sync_repo(
        self,
        session_id: str,
        *,
        proxy_url: str,
        repo: str,
        base_ref: str,
        branch_name: Optional[str] = None,
        depth: Optional[int] = 1,
        checkout_commit: Optional[str] = None,
    ) -> Dict[str, Any]:
        gen = self._pod_gens.get(session_id)
        pod_name = self._pods.get(session_id) or _pod_name(session_id)
        kwargs: Dict[str, Any] = {
            "proxy_url": proxy_url, "repo": repo, "base_ref": base_ref, "branch_name": branch_name, "depth": depth,
        }
        if checkout_commit is not None:
            kwargs["checkout_commit"] = checkout_commit
        try:
            res = await self._exec_executor.sync_repo(self._cfg.namespace, pod_name, **kwargs)
        except SandboxSessionNotFound:
            self._forget_session_state(session_id, expected_gen=gen)
            raise
        if gen is None or self._pod_gens.get(session_id) == gen:
            self._synced[session_id] = True
        return res

    async def exec(
        self,
        session_id: str,
        *,
        argv: Sequence[str],
        cwd: Optional[str] = None,
        timeout_s: int = 120,
        max_output_bytes: int = 65536,
        env: Optional[Mapping[str, str]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        wrapped = build_k8s_exec_argv(argv, cwd=cwd, timeout_s=timeout_s, env=env)
        gen = self._pod_gens.get(session_id)
        pod_name = self._pods.get(session_id) or _pod_name(session_id)
        exec_kwargs: Dict[str, Any] = {"argv": wrapped, "cwd": cwd, "timeout_s": timeout_s}
        if cancel_event is not None and "cancel_event" in inspect.signature(self._exec_executor.exec).parameters:
            exec_kwargs["cancel_event"] = cancel_event
        try:
            res = await self._exec_executor.exec(self._cfg.namespace, pod_name, **exec_kwargs)
        except SandboxSessionNotFound:
            self._forget_session_state(session_id, expected_gen=gen)
            raise
        cap = max(256, min(int(max_output_bytes), 65536))
        out_txt, t_out = _truncate_utf8(_scrub_gtok(str(res.get("stdout") or "")), cap // 2)
        err_cap = max(128, cap - len(out_txt.encode("utf-8")))
        err_txt, t_err = _truncate_utf8(_scrub_gtok(str(res.get("stderr") or "")), err_cap)
        return {
            "exit_code": int(res.get("exit_code", 1)),
            "stdout": out_txt,
            "stderr": err_txt,
            "duration_ms": int(res.get("duration_ms") or 0),
            "truncated": bool(res.get("truncated", False)) or t_out or t_err,
        }

    async def start_exec(
        self,
        session_id: str,
        *,
        argv: Sequence[str],
        cwd: Optional[str] = None,
        timeout_s: int = 300,
        max_output_bytes: int = 65536,
        env: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        # Validate argv, cwd, and env synchronously so bad requests fail immediately with HTTP 400.
        build_k8s_exec_argv(argv, cwd=cwd, timeout_s=timeout_s, env=env)
        job_id = uuid4().hex
        cancel_event = threading.Event()
        job: Dict[str, Any] = {
            "job_id": job_id, "session_id": session_id, "status": "running", "exit_code": None,
            "stdout": "", "stderr": "", "duration_ms": 0, "truncated": False, "started": time.monotonic(),
            "cancel_event": cancel_event,
        }
        job["task"] = asyncio.create_task(
            self._run_async_job(
                job, session_id, argv, cwd=cwd, timeout_s=timeout_s,
                max_output_bytes=max_output_bytes, env=env, cancel_event=cancel_event,
            )
        )
        self._jobs[job_id] = job
        evict_terminal_jobs(self._jobs)
        return {"job_id": job_id, "status": "running"}

    async def _run_async_job(
        self,
        job: Dict[str, Any],
        session_id: str,
        argv: Sequence[str],
        *,
        cwd: Optional[str],
        timeout_s: int,
        max_output_bytes: int,
        env: Optional[Mapping[str, str]],
        cancel_event: threading.Event,
    ) -> None:
        try:
            res = await self.exec(
                session_id, argv=argv, cwd=cwd, timeout_s=timeout_s,
                max_output_bytes=max_output_bytes, env=env, cancel_event=cancel_event,
            )
            rc = int(res.get("exit_code", 1))
            job["exit_code"] = rc
            job["stdout"] = res.get("stdout", "")
            job["stderr"] = res.get("stderr", "")
            job["duration_ms"] = int(res.get("duration_ms") or 0)
            job["truncated"] = bool(res.get("truncated", False))
            if cancel_event.is_set():
                job["status"] = "cancelled"
            else:
                job["status"] = "timed_out" if rc in (124, 137) else ("completed" if rc == 0 else "failed")
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            job["duration_ms"] = int((time.monotonic() - job["started"]) * 1000)
        except Exception as exc:  # noqa: BLE001 — record terminal failure on job
            job["status"] = "failed"
            job["stderr"] = _scrub_gtok(str(exc))
            job["duration_ms"] = int((time.monotonic() - job["started"]) * 1000)

    async def poll_exec(self, session_id: str, job_id: str) -> Dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None or job.get("session_id") != session_id:
            raise KeyError(job_id)
        elapsed = int((time.monotonic() - job["started"]) * 1000)
        return {
            "job_id": job_id,
            "status": job["status"],
            "exit_code": job["exit_code"],
            "stdout": job["stdout"],
            "stderr": job["stderr"],
            "duration_ms": elapsed if job["status"] == "running" else job["duration_ms"],
            "truncated": job["truncated"],
        }

    async def cancel_exec(self, session_id: str, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job is None or job.get("session_id") != session_id:
            raise KeyError(job_id)
        cancel_ev = job.get("cancel_event")
        if cancel_ev is not None:
            cancel_ev.set()
        task = job.get("task")
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        job["status"] = "cancelled"

    async def copy_files(self, session_id: str, files_b64: Mapping[str, str]) -> None:
        cleaned = {_validate_rel_path(k): v for k, v in files_b64.items()}
        gen = self._pod_gens.get(session_id)
        pod_name = self._pods.get(session_id) or _pod_name(session_id)
        try:
            await self._exec_executor.copy_files(self._cfg.namespace, pod_name, cleaned)
        except SandboxSessionNotFound:
            self._forget_session_state(session_id, expected_gen=gen)
            raise

    async def read_artifacts(self, session_id: str, paths: Sequence[str]) -> Dict[str, str]:
        cleaned = [_validate_rel_path(p) for p in paths]
        gen = self._pod_gens.get(session_id)
        pod_name = self._pods.get(session_id) or _pod_name(session_id)
        try:
            return await self._exec_executor.read_artifacts(self._cfg.namespace, pod_name, cleaned)
        except SandboxSessionNotFound:
            self._forget_session_state(session_id, expected_gen=gen)
            raise

    async def destroy_session(self, session_id: str) -> None:
        for job_id, job in list(self._jobs.items()):
            if job.get("session_id") == session_id:
                await self.cancel_exec(session_id, job_id)
                self._jobs.pop(job_id, None)
        self._pod_gens.pop(session_id, None)
        self._synced.pop(session_id, None)
        pod_name = self._pods.pop(session_id, None) or _pod_name(session_id)
        ns = _validate_namespace(self._cfg.namespace)
        async with httpx.AsyncClient(**self._client_kwargs(30.0)) as client:
            resp = await client.delete(
                f"/api/v1/namespaces/{ns}/pods/{pod_name}",
                params={"gracePeriodSeconds": "0"},
            )
        if resp.status_code not in (200, 202, 404):
            raise K8sRunnerApiError(f"K8s pod delete failed ({resp.status_code}): {_scrub_gtok(resp.text[:300])}")
