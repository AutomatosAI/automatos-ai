"""Run workspace commands in a sandbox runner container (opt-in).

Used only when ``SANDBOX_RUNNER_URL`` is set (``worker_config.sandbox_runner_enabled``).
Without it, every caller keeps running commands on the worker as before.

One long-lived container per workspace (session id ``ws-<workspace_id>``) mounts that
workspace alone at ``/workspace``. Once a runner is configured, a command never
falls back to the worker host: if the runner is unreachable, misconfigured or at
capacity the caller gets a ``sandbox_unavailable`` failure.

Pure stdlib (``urllib.request`` in a worker thread): no new dependency.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from worker_config import (
    SANDBOX_WORKSPACE_EGRESS_MODE,
    sandbox_exec_limits,
    sandbox_runner_token,
    sandbox_runner_url,
    sandbox_workspace_image,
)

logger = logging.getLogger("workspace-worker.sandbox")

HttpRequester = Callable[[str, str, Optional[Dict[str, Any]], float], Awaitable[Tuple[int, Dict[str, Any]]]]
Prepare = Callable[[], None]

SANDBOX_WORKDIR = "/workspace"
MAX_OUTPUT_BYTES = 65536
MAX_EXEC_TIMEOUT_S = 300
_HTTP_SLACK_S = 15.0
_UNAVAILABLE = "Command isolation is on, but the sandbox runner could not run this command. It was not run."
_AT_CAPACITY = "The sandbox runner is at capacity. Try again shortly."


class SandboxUnavailableError(RuntimeError):
    """The runner is unconfigured, unreachable, at capacity or refused the request.

    ``public_message`` is safe to return to a caller; the exception text (with
    detail) goes to the log only.
    """

    def __init__(self, detail: str, public_message: str = _UNAVAILABLE) -> None:
        super().__init__(detail)
        self.public_message = public_message


def session_id_for(workspace_id: str) -> str:
    return f"ws-{workspace_id}"


def _sync_http_json(
    method: str, url: str, token: str, payload: Optional[Dict[str, Any]], timeout_s: float,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 — operator-set runner URL
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {"detail": raw or str(exc)}
        return exc.code, body
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise SandboxUnavailableError(f"Sandbox runner unreachable: {exc}") from exc


def _normalize_exec_result(data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "exit_code": int(data.get("exit_code", 1)),
        "stdout": str(data.get("stdout") or ""),
        "stderr": str(data.get("stderr") or ""),
        "duration_ms": int(data.get("duration_ms") or 0),
        "truncated": bool(data.get("truncated", False)),
    }


def _detail(status: int, body: Dict[str, Any]) -> str:
    return str(body.get("detail") or body.get("error") or f"HTTP {status}")


def unavailable_result(message: str) -> Dict[str, Any]:
    """The failure a caller returns when the runner could not run a command."""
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
    """Creates each workspace's runner session and runs commands in it."""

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
        return self._locks.setdefault(workspace_id, asyncio.Lock())

    async def _request(
        self, method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout_s: float = 60.0,
    ) -> Tuple[int, Dict[str, Any]]:
        if self._requester is not None:
            return await self._requester(method, path, payload, timeout_s)
        if not self._base_url:
            raise SandboxUnavailableError("SANDBOX_RUNNER_URL is not configured.")
        if not self._token:
            raise SandboxUnavailableError("SANDBOX_RUNNER_TOKEN is not configured.")
        url = f"{self._base_url}{path}"
        return await asyncio.to_thread(_sync_http_json, method, url, self._token, payload, timeout_s)

    def _session_spec(self, workspace_id: str) -> Dict[str, Any]:
        if not self._image_ref:
            raise SandboxUnavailableError("SANDBOX_WORKSPACE_IMAGE is not configured.")
        return {
            "session_id": session_id_for(workspace_id),
            "workspace_id": workspace_id,
            "task_id": "workspace-exec",
            "image_ref": self._image_ref,
            "egress_mode": SANDBOX_WORKSPACE_EGRESS_MODE,
            "mount_workspace": True,
            **sandbox_exec_limits(),
        }

    @staticmethod
    def _check_session(workspace_id: str, status: int, body: Dict[str, Any]) -> None:
        """Refuse any answer other than a live session mounting this workspace."""
        if status == 429:
            raise SandboxUnavailableError(_detail(status, body), _AT_CAPACITY)
        if status >= 400:
            raise SandboxUnavailableError(f"Failed to start sandbox session: {_detail(status, body)}")
        mounted = body.get("workspace_mounted") is True
        same_workspace = body.get("workspace_id") == workspace_id
        if not (mounted and same_workspace and body.get("workdir") == SANDBOX_WORKDIR):
            raise SandboxUnavailableError(
                f"Sandbox runner returned a session that does not mount workspace {workspace_id[:8]}."
            )

    async def ensure_session(self, workspace_id: str, prepare: Optional[Prepare] = None) -> str:
        """Create (or have the runner hand back) this workspace's container session.

        ``prepare`` runs first, so the workspace holds what the runner masks and no
        stray credential before it is mounted.
        """
        session_id = session_id_for(workspace_id)
        async with self._lock_for(workspace_id):
            if session_id in self._active_sessions:
                return session_id
            spec = self._session_spec(workspace_id)
            if prepare is not None:
                try:
                    prepare()
                except OSError as exc:
                    raise SandboxUnavailableError(f"Could not prepare workspace for the sandbox: {exc}") from exc
            status, body = await self._request("POST", "/v1/sessions", spec, timeout_s=60.0)
            self._check_session(workspace_id, status, body)
            self._active_sessions.add(session_id)
            return session_id

    async def run_argv(
        self,
        workspace_id: str,
        argv: List[str],
        *,
        cwd: Optional[str] = None,
        timeout: int = 120,
        prepare: Optional[Prepare] = None,
    ) -> Dict[str, Any]:
        """Run ``argv`` (no shell) in the workspace's container; recreate a reaped session once."""
        payload: Dict[str, Any] = {
            "argv": list(argv),
            "cwd": cwd or ".",
            "timeout_s": max(1, min(int(timeout), MAX_EXEC_TIMEOUT_S)),
            "max_output_bytes": MAX_OUTPUT_BYTES,
        }
        http_timeout = float(payload["timeout_s"]) + _HTTP_SLACK_S
        for attempt in (1, 2):
            session_id = await self.ensure_session(workspace_id, prepare)
            status, body = await self._request("POST", f"/v1/sessions/{session_id}/exec", payload, http_timeout)
            if status != 404 or attempt == 2:
                break
            self._active_sessions.discard(session_id)  # reaped or past its TTL: start a new one
        if status >= 400:
            raise SandboxUnavailableError(f"Sandbox runner exec failed: {_detail(status, body)}")
        return _normalize_exec_result(body)

    async def execute_command(
        self,
        workspace_id: str,
        command: str,
        *,
        cwd: Optional[str] = None,
        timeout: int = 120,
        prepare: Optional[Prepare] = None,
    ) -> Dict[str, Any]:
        """Run a shell command line in the workspace's container."""
        return await self.run_argv(workspace_id, ["sh", "-c", command], cwd=cwd, timeout=timeout, prepare=prepare)


_default_client: Optional[WorkspaceSandboxClient] = None
_default_client_key: Tuple[str, str, str] = ("", "", "")


def get_sandbox_client() -> WorkspaceSandboxClient:
    """The process-wide client for the configured runner (rebuilt if settings change)."""
    global _default_client, _default_client_key
    key = (sandbox_runner_url(), sandbox_runner_token(), sandbox_workspace_image())
    if _default_client is None or _default_client_key != key:
        _default_client = WorkspaceSandboxClient(base_url=key[0], token=key[1], image_ref=key[2])
        _default_client_key = key
    return _default_client


async def run_in_sandbox(
    ws: Any,
    command: str,
    *,
    cwd: str = ".",
    timeout: int = 120,
    client: Optional[WorkspaceSandboxClient] = None,
) -> Dict[str, Any]:
    """Run ``command`` for workspace manager ``ws`` in its container, or fail closed.

    Callers use this only when a runner is configured (or a client is injected).
    It never runs anything on the worker host.
    """
    sandbox = client or get_sandbox_client()
    try:
        return await sandbox.execute_command(
            ws.workspace_id, command, cwd=cwd, timeout=timeout, prepare=ws.prepare_for_sandbox,
        )
    except SandboxUnavailableError as exc:
        logger.error("Sandbox execution failed for workspace %s: %s", ws.workspace_id[:8], exc)
        return unavailable_result(exc.public_message)
