"""Default Kubernetes Pod-Exec bridge for ``K8sRunnerBackend`` (PRD-321 US-102/103).

Provides ``_default_pod_exec`` backed by ``kubernetes.stream.stream(v1.connect_get_namespaced_pod_exec, ...)``
so ``K8sRunnerBackend`` works live on Kubernetes (e.g. kind/EKS) without injecting a custom
executor, while allowing unit tests to inject a fake ``pod_exec`` callback cleanly.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import posixpath
import re
import tarfile
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from session_limits import SandboxSessionNotFound

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_GTOK_RE = re.compile(r"gtok_[A-Za-z0-9._-]+")
_MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
_DEFAULT_STREAM_CAP_BYTES = 128 * 1024


def _scrub_gtok(text: str) -> str:
    return _GTOK_RE.sub("gtok_[REDACTED]", text or "")


def _parse_exec_exit_code(ws_client: Any) -> int:
    """Fail-closed exit code extraction from the Kubernetes exec v4 status channel."""
    raw = ws_client.read_channel(3) if hasattr(ws_client, "read_channel") else ""
    if not raw or not str(raw).strip():
        return 125
    try:
        payload = json.loads(raw)
    except ValueError:
        return 125
    if not isinstance(payload, dict):
        return 125
    if payload.get("status") == "Success":
        return 0
    for cause in (payload.get("details") or {}).get("causes") or []:
        if cause.get("reason") == "ExitCode" and str(cause.get("message") or "").isdigit():
            return int(cause["message"])
    return 1


def _load_core_v1_api() -> Any:
    """Lazily load in-cluster (or kubeconfig) Kubernetes CoreV1Api client."""
    from kubernetes import client, config as k8s_config

    try:
        k8s_config.load_incluster_config()
    except Exception:  # noqa: BLE001 — fall back to kubeconfig for local kind clusters
        k8s_config.load_kube_config()
    return client.CoreV1Api()


def _append_bounded(parts: list[str], total_bytes: int, chunk: str, cap_bytes: int) -> int:
    if not chunk or total_bytes >= cap_bytes:
        return total_bytes
    encoded = chunk.encode("utf-8", errors="replace")
    remaining = cap_bytes - total_bytes
    if len(encoded) <= remaining:
        parts.append(chunk)
        return total_bytes + len(encoded)
    parts.append(encoded[:remaining].decode("utf-8", errors="ignore"))
    return cap_bytes


def _write_stdin_safe(ws: Any, stdin_bytes: bytes) -> None:
    try:
        payload: Any = stdin_bytes.decode("ascii")
    except UnicodeDecodeError:
        payload = stdin_bytes
    try:
        ws.write_stdin(payload)
    except (TypeError, AttributeError):
        ws.write_channel(0, stdin_bytes)


def _drain_ws_all_buffer(ws: Any) -> None:
    """Clear WSClient's unbounded aggregate ``_all`` buffer while keeping channels 1/2/3 intact."""
    buf = getattr(ws, "_all", None)
    if isinstance(buf, list):
        buf.clear()
    elif hasattr(buf, "truncate") and hasattr(buf, "seek"):
        buf.truncate(0)
        buf.seek(0)
    elif isinstance(buf, str) and buf:
        ws._all = ""


def _set_ws_sock_timeout(ws: Any, seconds: float) -> None:
    sock = getattr(ws, "sock", None)
    if sock is not None and hasattr(sock, "settimeout"):
        try:
            sock.settimeout(seconds)
        except OSError:
            pass


def _pump_ws_streams(
    ws: Any,
    *,
    cap: int,
    deadline: float,
    cancel_event: Optional[threading.Event],
) -> Tuple[int, str, str]:
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    out_bytes, err_bytes = 0, 0
    while ws.is_open():
        if cancel_event is not None and cancel_event.is_set():
            return 137, "".join(stdout_parts), "".join(stderr_parts) + "\nexec cancelled"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return 124, "".join(stdout_parts), "".join(stderr_parts) + "\nexec timed out"
        step = min(1.0, max(0.05, remaining))
        _set_ws_sock_timeout(ws, step)
        ws.update(timeout=step)
        if ws.peek_stdout():
            out_bytes = _append_bounded(stdout_parts, out_bytes, ws.read_stdout(), cap)
        if ws.peek_stderr():
            err_bytes = _append_bounded(stderr_parts, err_bytes, ws.read_stderr(), cap)
        _drain_ws_all_buffer(ws)
    return _parse_exec_exit_code(ws), "".join(stdout_parts), "".join(stderr_parts)


def _is_pod_gone_exception(exc: Exception) -> bool:
    """True when Kubernetes exec reports the target pod is missing or already terminated.

    ``kubernetes.stream.ws_client.websocket_call`` wraps WebSocket handshake errors
    (including 404 Not Found and 400 completed-pod errors) into ``ApiException(status=0,
    reason=...)``, so both status codes and the wrapped error text are inspected.
    """
    status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
    text = f"{getattr(exc, 'reason', '')} {exc}".lower()
    if status == 404:
        return True
    if "handshake status 404" in text or "404 not found" in text:
        return True
    if status == 400 or "handshake status 400" in text:
        return any(tok in text for tok in ("completed pod", "container not found", "not running", "terminated"))
    return "pods" in text and "not found" in text


def _default_pod_exec(
    namespace: str,
    pod_name: str,
    argv: Sequence[str],
    *,
    container: str = "sandbox",
    stdin_bytes: Optional[bytes] = None,
    timeout_s: int = 120,
    max_output_bytes: int = _DEFAULT_STREAM_CAP_BYTES,
    cancel_event: Optional[threading.Event] = None,
    v1_api: Any = None,
) -> Tuple[int, str, str]:
    """Execute ``argv`` inside a Kubernetes pod via ``connect_get_namespaced_pod_exec``."""
    from kubernetes.stream import stream

    v1 = v1_api or _load_core_v1_api()
    connect_timeout = min(10, max(2, int(timeout_s)))
    read_timeout = max(5, int(timeout_s) + 10)
    deadline = time.monotonic() + max(1, int(timeout_s)) + 5
    try:
        ws = stream(
            v1.connect_get_namespaced_pod_exec,
            pod_name,
            namespace,
            container=container,
            command=list(argv),
            stderr=True,
            stdin=stdin_bytes is not None,
            stdout=True,
            tty=False,
            _preload_content=False,
            _request_timeout=(connect_timeout, read_timeout),
        )
    except Exception as exc:  # noqa: BLE001 — normalize K8s ApiException/WSClient errors into 404 or 502
        if _is_pod_gone_exception(exc):
            raise SandboxSessionNotFound(f"Sandbox pod '{namespace}/{pod_name}' is missing or terminated.") from None
        raise RuntimeError(f"Kubernetes pod exec failed for '{namespace}/{pod_name}': {_scrub_gtok(str(exc))}") from None
    try:
        if stdin_bytes is not None:
            _write_stdin_safe(ws, stdin_bytes)
        return _pump_ws_streams(ws, cap=max(256, int(max_output_bytes)), deadline=deadline, cancel_event=cancel_event)
    finally:
        ws.close()


async def _invoke_pod_exec(
    pod_exec: Callable[..., Any],
    namespace: str,
    pod_name: str,
    argv: Sequence[str],
    *,
    stdin_bytes: Optional[bytes] = None,
    timeout_s: int = 120,
) -> Tuple[int, str, str]:
    result = pod_exec(namespace, pod_name, list(argv), stdin_bytes=stdin_bytes, timeout_s=timeout_s)
    if asyncio.iscoroutine(result):
        result = await result
    if isinstance(result, Mapping):
        return int(result.get("exit_code", 1)), str(result.get("stdout") or ""), str(result.get("stderr") or "")
    rc, out, err = result
    return int(rc), str(out or ""), str(err or "")


class K8sPodExecBridge:
    """Implements sync_repo, exec, copy_files, and read_artifacts over a pod_exec callback."""

    def __init__(self, pod_exec: Optional[Callable[..., Any]] = None) -> None:
        self._pod_exec = pod_exec or _default_pod_exec

    async def _run(
        self,
        namespace: str,
        pod_name: str,
        argv: Sequence[str],
        *,
        stdin_bytes: Optional[bytes] = None,
        timeout_s: int = 120,
        max_output_bytes: int = _DEFAULT_STREAM_CAP_BYTES,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[int, str, str]:
        if self._pod_exec is _default_pod_exec:
            return await asyncio.to_thread(
                _default_pod_exec,
                namespace,
                pod_name,
                list(argv),
                stdin_bytes=stdin_bytes,
                timeout_s=timeout_s,
                max_output_bytes=max_output_bytes,
                cancel_event=cancel_event,
            )
        return await _invoke_pod_exec(
            self._pod_exec, namespace, pod_name, argv, stdin_bytes=stdin_bytes, timeout_s=timeout_s,
        )

    async def _sync_exact_commit(
        self, namespace: str, pod_name: str, *, proxy_url: str, repo: str, commit: str,
    ) -> Dict[str, Any]:
        if not proxy_url.startswith(("http://", "https://")):
            raise ValueError("proxy_url must be an http(s):// Git proxy URL.")
        if not _COMMIT_SHA_RE.match(commit):
            raise ValueError(f"Invalid checkout_commit SHA: {commit!r}")
        steps = (
            (["rm", "-rf", "/workspace/repo"], 30, "clean repo dir"),
            (["git", "init", "/workspace/repo"], 30, "git init"),
            (["git", "-C", "/workspace/repo", "remote", "add", "origin", "--", proxy_url], 30, "git remote add"),
            (["git", "-C", "/workspace/repo", "fetch", "--depth", "1", "origin", commit], 120, "git fetch commit"),
            (["git", "-C", "/workspace/repo", "checkout", "--detach", "FETCH_HEAD"], 30, "git checkout commit"),
        )
        for cmd, timeout_s, label in steps:
            rc, _, err = await self._run(namespace, pod_name, cmd, timeout_s=timeout_s)
            if rc != 0:
                raise RuntimeError(f"{label} failed: {_scrub_gtok(err.strip())}")
        rc, sha_out, err = await self._run(
            namespace, pod_name, ["git", "-C", "/workspace/repo", "rev-parse", "HEAD"], timeout_s=15,
        )
        head_sha = sha_out.strip()
        if rc != 0 or head_sha.lower() != commit.lower():
            raise RuntimeError(f"Checked out HEAD '{head_sha}' does not match '{commit}': {_scrub_gtok(err.strip())}")
        return {"repo": repo, "branch": "HEAD", "base_ref": commit, "head_sha": head_sha, "workdir": "/workspace/repo"}

    async def sync_repo(
        self,
        namespace: str,
        pod_name: str,
        *,
        proxy_url: str,
        repo: str,
        base_ref: str = "main",
        branch_name: Optional[str] = None,
        depth: Optional[int] = 1,
        checkout_commit: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not proxy_url.startswith(("http://", "https://")):
            raise ValueError("proxy_url must be an http(s):// Git proxy URL.")
        if checkout_commit:
            return await self._sync_exact_commit(
                namespace, pod_name, proxy_url=proxy_url, repo=repo, commit=checkout_commit.strip(),
            )
        clone_cmd = ["git", "clone"]
        if depth and depth > 0:
            clone_cmd.extend(["--depth", str(int(depth))])
        clone_cmd.extend(["--branch", base_ref, "--", proxy_url, "/workspace/repo"])
        rc, _, err = await self._run(namespace, pod_name, clone_cmd, timeout_s=120)
        if rc != 0:
            raise RuntimeError(f"git clone failed: {_scrub_gtok(err.strip())}")
        target = branch_name or base_ref
        rc, _, err = await self._run(
            namespace, pod_name, ["git", "-C", "/workspace/repo", "checkout", "-B", target], timeout_s=30,
        )
        if rc != 0:
            raise RuntimeError(f"git checkout failed: {_scrub_gtok(err.strip())}")
        _, sha_out, _ = await self._run(
            namespace, pod_name, ["git", "-C", "/workspace/repo", "rev-parse", "HEAD"], timeout_s=15,
        )
        return {"repo": repo, "branch": target, "base_ref": base_ref, "head_sha": sha_out.strip(), "workdir": "/workspace/repo"}

    async def exec(
        self,
        namespace: str,
        pod_name: str,
        *,
        argv: Sequence[str],
        cwd: Optional[str],
        timeout_s: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        del cwd
        started = time.monotonic()
        rc, out, err = await self._run(namespace, pod_name, argv, timeout_s=timeout_s, cancel_event=cancel_event)
        return {
            "exit_code": rc,
            "stdout": _scrub_gtok(out),
            "stderr": _scrub_gtok(err),
            "duration_ms": int((time.monotonic() - started) * 1000),
        }

    async def copy_files(self, namespace: str, pod_name: str, files_b64: Mapping[str, str]) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for norm, encoded in files_b64.items():
                raw = base64.b64decode(encoded)
                if len(raw) > _MAX_ARTIFACT_BYTES:
                    raise ValueError(f"File '{norm}' exceeds {_MAX_ARTIFACT_BYTES} bytes.")
                info = tarfile.TarInfo(name=norm)
                info.size = len(raw)
                tf.addfile(info, io.BytesIO(raw))
        ascii_tar = base64.b64encode(buf.getvalue())
        cmd = ["sh", "-c", f"head -c {len(ascii_tar)} | base64 -d | tar -x -C /workspace"]
        rc, _, err = await self._run(
            namespace, pod_name, cmd, stdin_bytes=ascii_tar, timeout_s=60,
        )
        if rc != 0:
            raise RuntimeError(f"tar extract failed: {_scrub_gtok(err.strip())}")

    async def read_artifacts(self, namespace: str, pod_name: str, paths: Sequence[str]) -> Dict[str, str]:
        results: Dict[str, str] = {}
        for norm in paths:
            target = posixpath.join("/workspace", norm)
            rc_chk, sz_out, _ = await self._run(namespace, pod_name, ["stat", "-c", "%F:%s", target], timeout_s=15)
            if rc_chk != 0:
                raise ValueError(f"Artifact '{norm}' does not exist in sandbox.")
            kind, _, size_txt = sz_out.strip().partition(":")
            if "regular" not in kind or not size_txt.isdigit() or int(size_txt) > _MAX_ARTIFACT_BYTES:
                raise ValueError(f"Artifact '{norm}' must be a regular file <= {_MAX_ARTIFACT_BYTES} bytes.")
            rc, out, err = await self._run(
                namespace, pod_name, ["base64", "-w", "0", target], timeout_s=30, max_output_bytes=3 * 1024 * 1024,
            )
            if rc != 0:
                raise RuntimeError(f"Failed reading artifact '{norm}': {_scrub_gtok(err.strip())}")
            raw = base64.b64decode(out.strip())
            if len(raw) > _MAX_ARTIFACT_BYTES:
                raise ValueError(f"Artifact '{norm}' exceeds {_MAX_ARTIFACT_BYTES} bytes.")
            results[norm] = base64.b64encode(raw).decode("ascii")
        return results
