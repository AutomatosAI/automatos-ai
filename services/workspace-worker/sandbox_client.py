"""Per-workspace sandbox-runner client for isolated command execution.

Delegates untrusted shell commands from ``workspace-worker`` to per-workspace
containers managed by ``services/sandbox-runner/app.py``. Uses only Python
stdlib (``urllib.request`` in a worker thread) so ``workspace-worker`` takes no
new runtime dependencies.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from worker_config import (
    is_multi_tenant_edition,
    sandbox_exec_limits,
    sandbox_runner_token,
    sandbox_runner_url,
    sandbox_workspace_image,
    workspace_exec_allow_local_host,
)

logger = logging.getLogger("workspace-worker.sandbox")

HttpRequester = Callable[[str, str, Optional[Dict[str, Any]], float], Awaitable[Tuple[int, Dict[str, Any]]]]
LocalFallback = Callable[[], Awaitable[Dict[str, Any]]]

_MAX_OUTPUT_BYTES = 65536


class SandboxUnavailableError(RuntimeError):
    """Raised when sandbox-runner is unconfigured, unreachable, or rejects execution."""


def _session_id_for(workspace_id: str) -> str:
    return f"ws-{workspace_id}"


def _sync_http_json(
    method: str,
    url: str,
    token: str,
    payload: Optional[Dict[str, Any]],
    timeout_s: float,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {"detail": raw or str(exc)}
        return exc.code, body
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SandboxUnavailableError(f"Sandbox runner unreachable: {exc}") from exc


def _normalize_exec_result(data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "exit_code": int(data.get("exit_code", 1)),
        "stdout": str(data.get("stdout") or ""),
        "stderr": str(data.get("stderr") or ""),
        "duration_ms": int(data.get("duration_ms") or 0),
        "truncated": bool(data.get("truncated", False)),
    }


def _fail_closed_response(message: str) -> Dict[str, Any]:
    return {
        "success": False,
        "sandbox_unavailable": True,
        "error": message,
        "exit_code": -1,
        "stdout": "",
        "stderr": message,
        "duration_ms": 0,
        "truncated": False,
    }


class WorkspaceSandboxClient:
    """Manages per-workspace sandbox-runner sessions and executes commands inside them."""

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        token: Optional[str] = None,
        image_ref: Optional[str] = None,
        requester: Optional[HttpRequester] = None,
    ) -> None:
        self._base_url = (base_url if base_url is not None else sandbox_runner_url()).rstrip("/")
        self._token = token if token is not None else sandbox_runner_token()
        self._image_ref = image_ref if image_ref is not None else sandbox_workspace_image()
        self._requester = requester
        self._active_sessions: set[str] = set()
        self._locks: Dict[str, asyncio.Lock] = {}

    def _lock_for(self, workspace_id: str) -> asyncio.Lock:
        lock = self._locks.get(workspace_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[workspace_id] = lock
        return lock

    async def _request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout_s: float = 60.0,
    ) -> Tuple[int, Dict[str, Any]]:
        if self._requester is not None:
            return await self._requester(method, path, payload, timeout_s)
        if not self._base_url:
            raise SandboxUnavailableError("SANDBOX_RUNNER_URL is not configured.")
        if not self._token:
            raise SandboxUnavailableError("SANDBOX_RUNNER_TOKEN is not configured.")
        url = f"{self._base_url}{path}"
        return await asyncio.to_thread(_sync_http_json, method, url, self._token, payload, timeout_s)

    async def ensure_session(self, workspace_id: str) -> str:
        """Ensure an isolated per-workspace container session exists on sandbox-runner."""
        session_id = _session_id_for(workspace_id)
        if session_id in self._active_sessions:
            return session_id
        async with self._lock_for(workspace_id):
            if session_id in self._active_sessions:
                return session_id
            if not self._image_ref:
                raise SandboxUnavailableError("SANDBOX_WORKSPACE_IMAGE is not configured.")
            limits = sandbox_exec_limits()
            spec: Dict[str, Any] = {
                "session_id": session_id,
                "workspace_id": workspace_id,
                "task_id": "workspace-exec",
                "image_ref": self._image_ref,
                "egress_mode": "proxy_only",
                "mount_workspace": True,
                **limits,
            }
            status, body = await self._request("POST", "/v1/sessions", spec, timeout_s=60.0)
            if status >= 400:
                detail = body.get("detail") or body.get("error") or f"HTTP {status}"
                if "already in use" not in str(detail).lower():
                    raise SandboxUnavailableError(f"Failed to start sandbox session: {detail}")
            self._active_sessions.add(session_id)
            return session_id

    async def destroy_session(self, workspace_id: str) -> None:
        """Tear down a workspace's sandbox session if active."""
        session_id = _session_id_for(workspace_id)
        self._active_sessions.discard(session_id)
        try:
            await self._request("DELETE", f"/v1/sessions/{session_id}", None, timeout_s=30.0)
        except SandboxUnavailableError as exc:
            logger.warning("Failed to destroy sandbox session %s: %s", session_id, exc)

    async def execute_command(
        self,
        workspace_id: str,
        command: str,
        *,
        cwd: Optional[str] = None,
        timeout: int = 120,
    ) -> Dict[str, Any]:
        """Run ``command`` inside the workspace's isolated sandbox container."""
        session_id = await self.ensure_session(workspace_id)
        payload: Dict[str, Any] = {
            "argv": ["sh", "-c", command],
            "cwd": cwd or ".",
            "timeout_s": max(1, min(int(timeout), 300)),
            "max_output_bytes": _MAX_OUTPUT_BYTES,
        }
        status, body = await self._request(
            "POST", f"/v1/sessions/{session_id}/exec", payload, timeout_s=float(payload["timeout_s"]) + 15.0
        )
        if status >= 400:
            detail = str(body.get("detail") or body.get("error") or f"HTTP {status}")
            if "no such container" in detail.lower() or status == 404:
                self._active_sessions.discard(session_id)
                session_id = await self.ensure_session(workspace_id)
                status, body = await self._request(
                    "POST", f"/v1/sessions/{session_id}/exec", payload, timeout_s=float(payload["timeout_s"]) + 15.0
                )
        if status >= 400:
            detail = body.get("detail") or body.get("error") or f"HTTP {status}"
            raise SandboxUnavailableError(f"Sandbox runner exec failed ({status}): {detail}")
        return _normalize_exec_result(body)


_default_client: Optional[WorkspaceSandboxClient] = None
_default_client_key: Tuple[str, str, str] = ("", "", "")


def get_sandbox_client() -> WorkspaceSandboxClient:
    """Return a cached WorkspaceSandboxClient matching current env settings."""
    global _default_client, _default_client_key
    key = (sandbox_runner_url(), sandbox_runner_token(), sandbox_workspace_image())
    if _default_client is None or _default_client_key != key:
        _default_client = WorkspaceSandboxClient(base_url=key[0], token=key[1], image_ref=key[2])
        _default_client_key = key
    return _default_client


async def execute_workspace_command(
    workspace_id: str,
    command: str,
    *,
    cwd: Optional[str] = None,
    timeout: int = 120,
    sandbox_client: Optional[WorkspaceSandboxClient] = None,
    local_fallback: Optional[LocalFallback] = None,
) -> Dict[str, Any]:
    """Route a workspace shell command to sandbox-runner or fail closed.

    - When ``sandbox_client`` is injected or ``SANDBOX_RUNNER_URL`` is set:
      always execute inside the per-workspace sandbox container; never fall back
      to host execution if the runner fails.
    - In multi-tenant editions (``saas``, ``enterprise``, prod/staging): fail
      closed with an explicit error when ``sandbox-runner`` is unavailable.
    - In ``AUTH_EDITION=local`` without ``SANDBOX_RUNNER_URL``: allow local host
      execution only when ``WORKSPACE_EXEC_ALLOW_LOCAL_HOST=true`` is explicitly
      opted in.
    """
    runner_configured = sandbox_client is not None or bool(sandbox_runner_url())
    if not runner_configured:
        if workspace_exec_allow_local_host() and local_fallback is not None:
            return await local_fallback()
        if is_multi_tenant_edition():
            msg = "Sandbox runner is required for command execution in multi-tenant editions (fail-closed)."
        else:
            msg = (
                "Sandbox runner is not configured (SANDBOX_RUNNER_URL). "
                "Configure sandbox-runner or set WORKSPACE_EXEC_ALLOW_LOCAL_HOST=true in local edition."
            )
        logger.error("Refusing unsandboxed command in workspace %s: %s", workspace_id[:8], msg)
        return _fail_closed_response(msg)

    client = sandbox_client or get_sandbox_client()
    try:
        return await client.execute_command(workspace_id, command, cwd=cwd, timeout=timeout)
    except SandboxUnavailableError as exc:
        logger.error("Sandbox execution failed for workspace %s: %s", workspace_id[:8], exc)
        return _fail_closed_response(str(exc))
