"""Enterprise ``k8s_sandbox_runner`` client inside core Automatos API (PRD-296 Wave 3 · S3.2).

The core Automatos API holds ZERO Kubernetes ServiceAccount tokens and ZERO pod-creation
privileges. This client talks to the isolated ``k8s_sandbox_runner`` HTTPS endpoint using
fail-closed DNS-pinned outbound requests (``core.security.web_access`` with
``enforce_switch=False`` and explicit ``target.ok`` check) plus optional Plane 1 mTLS
client certificates, propagating the runner-assigned pod IP into ``SandboxHandle.source_ip``
so ``SandboxManager`` binds ``gtok_*`` to that pod.
"""

from __future__ import annotations

import base64
import re
import ssl
from typing import Any, Dict, Mapping, Optional, Sequence
from urllib.parse import quote, urlparse

import httpx

from config import config
from core import editions
from core.security import web_access
from services.git_proxy.grants import IssuedGitGrant
from services.sandbox.protocol import (
    DEFAULT_EXEC_TIMEOUT_S,
    DEFAULT_MAX_OUTPUT_BYTES,
    ExecJobStart,
    ExecJobStatus,
    ExecResult,
    RepoSyncResult,
    SandboxError,
    SandboxHandle,
    SandboxPolicyError,
    SandboxSpec,
    validate_job_id,
)


def _scrub_gtok(text: str) -> str:
    return re.sub(r"gtok_[A-Za-z0-9._-]+", "gtok_[REDACTED]", text)


class K8sSandboxRunnerClient:
    """``SandboxConnector`` client for the isolated Enterprise ``k8s_sandbox_runner``."""

    driver_name = "k8s_sandbox_runner"

    def __init__(
        self,
        *,
        runner_url: Optional[str] = None,
        runner_token: Optional[str] = None,
        ssl_context: Optional[ssl.SSLContext] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._runner_url = runner_url
        self._runner_token = runner_token
        self._ssl_context = ssl_context
        self._transport = transport

    def _assert_permitted(self) -> tuple[str, str]:
        caps = editions.current()
        if not caps.allows_coding_sandboxes or self.driver_name not in caps.allowed_sandbox_drivers:
            raise SandboxPolicyError(
                "The 'k8s_sandbox_runner' driver requires enterprise edition with "
                "ENTERPRISE_CODING_SANDBOXES_ENABLED=true."
            )
        url = (self._runner_url or getattr(config, "SANDBOX_K8S_RUNNER_URL", "") or "").strip().rstrip("/")
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise SandboxPolicyError("SANDBOX_K8S_RUNNER_URL must be a valid https:// URL.")
        token = (self._runner_token or getattr(config, "SANDBOX_RUNNER_TOKEN", "") or "").strip()
        if not token:
            raise SandboxPolicyError("SANDBOX_RUNNER_TOKEN must be configured for k8s_sandbox_runner.")
        return url, token

    async def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Optional[Dict[str, Any]] = None,
        timeout_s: float = 120.0,
    ) -> Dict[str, Any]:
        base_url, token = self._assert_permitted()
        full_url = f"{base_url}{path}"
        headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
        verify_opt: Any = self._ssl_context if self._ssl_context is not None else True
        client_kwargs: Dict[str, Any] = {"timeout": timeout_s, "verify": verify_opt, "follow_redirects": False, "trust_env": False}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                if self._transport is not None:
                    resp = await client.request(method, full_url, json=payload, headers=headers)
                else:
                    target = await web_access.resolve_outbound_async(full_url, purpose="partner", enforce_switch=False)
                    if not target.ok:
                        raise SandboxError(f"k8s_sandbox_runner host refused by outbound policy: {target.reason}")
                    req = web_access.build_pinned_request(client, method, full_url, target, json=payload, headers=headers)
                    resp = await client.send(req)
        except httpx.HTTPError as exc:
            raise SandboxError(f"k8s_sandbox_runner request failed: {_scrub_gtok(type(exc).__name__)}") from None
        if resp.status_code >= 400:
            raise SandboxError(f"k8s_sandbox_runner returned HTTP {resp.status_code}: {_scrub_gtok(resp.text[:300])}")
        if len(resp.content) > 16 * 1024 * 1024:
            raise SandboxError("k8s_sandbox_runner response exceeded 16 MiB safety ceiling.")
        return resp.json() if resp.content else {}

    async def create_session(self, spec: SandboxSpec) -> SandboxHandle:
        data = await self._request(
            "POST",
            "/v1/sessions",
            payload={
                "session_id": spec.session_id,
                "workspace_id": spec.workspace_id,
                "task_id": spec.task_id,
                "image_ref": spec.image_ref,
                "egress_mode": spec.egress_mode,
                "cpu_limit": spec.cpu_limit,
                "memory_mb": spec.memory_mb,
                "pids_limit": spec.pids_limit,
                "ttl_seconds": spec.ttl_seconds,
                "git_proxy_url": spec.git_proxy_url,
                "package_mirror_url": spec.package_mirror_url,
                "allow_public_registries": bool(spec.allow_public_registries),
                "env": dict(spec.env),
            },
            timeout_s=90.0,
        )
        return SandboxHandle(
            session_id=str(data.get("session_id") or spec.session_id),
            driver=self.driver_name,
            external_ref=str(data.get("external_ref") or spec.session_id),
            source_ip=data.get("source_ip"),
            workdir=str(data.get("workdir") or "/workspace/repo"),
        )

    async def sync_repo(
        self,
        handle: SandboxHandle,
        grant: IssuedGitGrant,
        *,
        base_ref: str = "main",
        branch_name: Optional[str] = None,
        depth: Optional[int] = 1,
        checkout_commit: Optional[str] = None,
    ) -> RepoSyncResult:
        target_branch = None if checkout_commit else (branch_name or f"{grant.allowed_branch_prefix}work")
        payload: Dict[str, Any] = {
            "proxy_url": grant.remote_url,
            "repo": grant.repo,
            "base_ref": base_ref,
            "branch_name": target_branch,
            "depth": depth,
        }
        if checkout_commit is not None:
            payload["checkout_commit"] = checkout_commit
        data = await self._request(
            "POST",
            f"/v1/sessions/{handle.session_id}/sync-repo",
            payload=payload,
            timeout_s=150.0,
        )
        return RepoSyncResult(
            repo=str(data.get("repo") or grant.repo),
            branch=str(data.get("branch") or target_branch or "HEAD"),
            base_ref=str(data.get("base_ref") or checkout_commit or base_ref),
            head_sha=str(data.get("head_sha") or ""),
            workdir=str(data.get("workdir") or handle.workdir),
        )

    async def exec(
        self,
        handle: SandboxHandle,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        timeout_s: int = 120,
    ) -> ExecResult:
        data = await self._request(
            "POST",
            f"/v1/sessions/{handle.session_id}/exec",
            payload={
                "argv": list(argv),
                "cwd": cwd,
                "timeout_s": int(timeout_s),
                "max_output_bytes": DEFAULT_MAX_OUTPUT_BYTES,
            },
            timeout_s=float(timeout_s) + 15.0,
        )
        return ExecResult(
            exit_code=int(data.get("exit_code", 1)),
            stdout=str(data.get("stdout") or ""),
            stderr=str(data.get("stderr") or ""),
            duration_ms=int(data.get("duration_ms") or 0),
            truncated=bool(data.get("truncated", False)),
        )

    async def start_exec(
        self,
        handle: SandboxHandle,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
        env: Optional[Mapping[str, str]] = None,
    ) -> ExecJobStart:
        data = await self._request(
            "POST",
            f"/v1/sessions/{handle.session_id}/exec/start",
            payload={
                "argv": list(argv),
                "cwd": cwd,
                "timeout_s": int(timeout_s),
                "max_output_bytes": DEFAULT_MAX_OUTPUT_BYTES,
                "env": dict(env or {}),
            },
            timeout_s=30.0,
        )
        return ExecJobStart(job_id=str(data["job_id"]), status=str(data.get("status") or "running"))

    async def poll_exec(self, handle: SandboxHandle, job_id: str) -> ExecJobStatus:
        clean_id = quote(validate_job_id(job_id), safe="")
        data = await self._request("GET", f"/v1/sessions/{handle.session_id}/exec/{clean_id}", timeout_s=30.0)
        raw_exit = data.get("exit_code")
        return ExecJobStatus(
            job_id=str(data.get("job_id") or job_id),
            status=str(data.get("status") or "running"),
            exit_code=int(raw_exit) if raw_exit is not None else None,
            stdout=str(data.get("stdout") or ""),
            stderr=str(data.get("stderr") or ""),
            duration_ms=int(data.get("duration_ms") or 0),
            truncated=bool(data.get("truncated", False)),
        )

    async def cancel_exec(self, handle: SandboxHandle, job_id: str) -> None:
        clean_id = quote(validate_job_id(job_id), safe="")
        await self._request("DELETE", f"/v1/sessions/{handle.session_id}/exec/{clean_id}", timeout_s=30.0)

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None:
        encoded = {path: base64.b64encode(raw).decode("ascii") for path, raw in files.items()}
        await self._request("POST", f"/v1/sessions/{handle.session_id}/files", payload={"files_b64": encoded}, timeout_s=60.0)

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]:
        data = await self._request("POST", f"/v1/sessions/{handle.session_id}/artifacts", payload={"paths": list(paths)}, timeout_s=60.0)
        return {str(k): base64.b64decode(str(v)) for k, v in (data.get("files_b64") or {}).items()}

    async def destroy_session(self, handle: SandboxHandle) -> None:
        await self._request("DELETE", f"/v1/sessions/{handle.session_id}", timeout_s=30.0)

    async def read_journal(self, session_id: str) -> Optional[str]:
        """Fetch host-side `.atif-e.jsonl` journal with a bounded 5s timeout (returns None if missing)."""
        clean_id = quote(str(session_id or "").strip(), safe="")
        if not clean_id:
            return None
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        url = f"{self._base_url}/v1/sessions/{clean_id}/journal"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url, headers=headers)
            if resp.status_code == 200 and resp.text:
                return resp.text
        except httpx.HTTPError:
            return None
        return None
