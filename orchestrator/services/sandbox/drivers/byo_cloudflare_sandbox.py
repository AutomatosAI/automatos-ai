"""BYO Cloudflare Sandbox Worker connector driver (Track C · IDEA-067).

Protocol-ready HTTP client implementing ``SandboxConnector`` against a customer-deployed
Cloudflare Sandbox Worker (``worker_url``, ``api_token``, ``account_id`` from the workspace's
``cloudflare_sandbox`` credential). Zero Automatos compute or Cloudflare spend required.

Security invariants:
- Resolves ``cloudflare_sandbox`` credential strictly for ``workspace_id`` (never global).
- On multi-tenant editions (``guards_user_endpoints=True``), enforces HTTPS-only (port 443),
  no query/fragment/path traversal, and fail-closed DNS-pinned requests via
  ``core.security.web_access.resolve_outbound_async`` + ``build_pinned_request``
  (``follow_redirects=False``, ``trust_env=False``).
- Streams every HTTP response incrementally with a hard 16 MiB cap before buffering,
  rejects all non-2xx statuses (including 3xx redirects), and validates ``external_ref``
  and ``workdir`` before every URL interpolation.
- Scrubs ``gtok_*``, ``cfut_*``, ``dckr_pat_*``, ``gh*_*``, ``Bearer ...``, and the exact
  active ``api_token`` from all stdout, stderr, and error messages.
"""
from __future__ import annotations

import base64
import json
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote, urlparse

import httpx

from core import editions
from core.security import web_access
from services.git_proxy.grants import IssuedGitGrant
from services.sandbox.protocol import (
    DEFAULT_EXEC_TIMEOUT_S,
    EXEC_JOB_STATUSES,
    MAX_ARTIFACT_FILE_BYTES,
    MAX_ARTIFACT_TOTAL_BYTES,
    ExecJobStart,
    ExecJobStatus,
    ExecResult,
    RepoSyncResult,
    SandboxError,
    SandboxHandle,
    SandboxPathError,
    SandboxPolicyError,
    SandboxSpec,
    validate_commit_sha,
    validate_exec_argv,
    validate_file_transfer,
    validate_job_id,
    validate_relative_sandbox_path,
    validate_sandbox_env,
)

_SECRET_SCRUB_RE = re.compile(
    r"(?:gtok_[A-Za-z0-9._-]+|cfut_[A-Za-z0-9._-]+|dckr_pat_[A-Za-z0-9._-]+"
    r"|github_pat_[A-Za-z0-9_]+|gh[posru]_[A-Za-z0-9._-]+|x-access-token:[^\s@]+@"
    r"|(?i:bearer\s+)[A-Za-z0-9._~+/=-]{8,})",
)
_CTRL_OR_WS_RE = re.compile(r"[\x00-\x1f\x7f\s]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_EXTERNAL_REF_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_ARTIFACT_B64_CHARS = ((MAX_ARTIFACT_FILE_BYTES + 2) // 3) * 4 + 4


def _scrub(text: str, *, extra_secrets: Sequence[str] = ()) -> str:
    cleaned = text or ""
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return _SECRET_SCRUB_RE.sub("[REDACTED]", cleaned)


def _validate_external_ref(ref: str) -> str:
    clean = str(ref or "").strip()
    if not clean or ".." in clean or not _SAFE_EXTERNAL_REF_RE.fullmatch(clean):
        raise SandboxError("Cloudflare Sandbox Worker returned or received an invalid external_ref.")
    return clean


def _validate_workdir(workdir: Any) -> str:
    clean = str(workdir or "/workspace/repo").strip()
    if (
        not clean.startswith("/workspace")
        or ".." in clean.split("/")
        or _CTRL_RE.search(clean)
    ):
        raise SandboxError("Cloudflare Sandbox Worker returned an invalid workdir.")
    return clean


def _session_path(ref: str, suffix: str = "") -> str:
    safe_ref = quote(_validate_external_ref(ref), safe="")
    return f"/v1/sessions/{safe_ref}{suffix}"


async def _read_bounded_body(resp: httpx.Response) -> bytes:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        buf.extend(chunk)
        if len(buf) > _MAX_RESPONSE_BYTES:
            raise SandboxError("Cloudflare Sandbox Worker response exceeded 16 MiB safety ceiling.")
    return bytes(buf)


def _parse_json_object(raw: bytes) -> Dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise SandboxError("Cloudflare Sandbox Worker returned malformed JSON.") from None
    if not isinstance(parsed, dict):
        raise SandboxError("Cloudflare Sandbox Worker response must be a JSON object.")
    return parsed


def _normalize_job_status(raw: Any) -> str:
    status = str(raw or "running").strip().lower()
    if status == "succeeded":
        status = "completed"
    if status not in EXEC_JOB_STATUSES:
        raise SandboxError(f"Cloudflare Sandbox Worker returned unsupported job status '{status}'.")
    return status


def _parse_int_field(value: Any, *, default: int, field_name: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise SandboxError(f"Cloudflare Sandbox returned invalid boolean for '{field_name}'.")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SandboxError(f"Cloudflare Sandbox returned non-integer '{field_name}'.") from exc


class ByoCloudflareSandboxDriver:
    """``SandboxConnector`` talking to a workspace's own Cloudflare Sandbox Worker."""

    driver_name = "byo_cloudflare_sandbox"
    required_credential_type = "cloudflare_sandbox"

    def __init__(
        self,
        *,
        credential_data: Optional[Mapping[str, Any]] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._credential_data: Dict[str, Any] = dict(credential_data or {})
        self._transport = transport

    def for_workspace_credential(self, credential_data: Mapping[str, Any]) -> "ByoCloudflareSandboxDriver":
        return ByoCloudflareSandboxDriver(credential_data=credential_data, transport=self._transport)

    def _active_secrets(self) -> Tuple[str, ...]:
        token = str(self._credential_data.get("api_token") or "").strip()
        return (token,) if token else ()

    def _assert_permitted(self) -> Tuple[str, str, str, bool]:
        caps = editions.current()
        if not caps.allows_byo_sandboxes or self.driver_name not in caps.allowed_byo_sandbox_drivers:
            raise SandboxPolicyError("BYO Cloudflare Sandbox driver is not enabled in this edition.")
        worker_url = str(self._credential_data.get("worker_url") or "").strip().rstrip("/")
        api_token = str(self._credential_data.get("api_token") or "").strip()
        account_id = str(self._credential_data.get("account_id") or "").strip()
        if not worker_url or not api_token:
            raise SandboxPolicyError(
                "Workspace 'cloudflare_sandbox' credential requires worker_url and api_token."
            )
        if _CTRL_OR_WS_RE.search(worker_url) or _CTRL_RE.search(api_token) or _CTRL_RE.search(account_id):
            raise SandboxPolicyError("cloudflare_sandbox credential values contain invalid control characters.")
        parsed = urlparse(worker_url)
        require_https = caps.guards_user_endpoints
        allowed_schemes = ("https",) if require_https else ("https", "http")
        if parsed.scheme not in allowed_schemes or not parsed.hostname:
            raise SandboxPolicyError(
                f"cloudflare_sandbox worker_url must be a valid {'https://' if require_https else 'http(s)://'} URL."
            )
        if parsed.username or parsed.password or "@" in parsed.netloc:
            raise SandboxPolicyError("cloudflare_sandbox worker_url must not embed credentials.")
        if parsed.query or parsed.fragment or ".." in (parsed.path or "").split("/"):
            raise SandboxPolicyError("cloudflare_sandbox worker_url must not contain query, fragment, or '..' segments.")
        try:
            port = parsed.port
        except ValueError:
            raise SandboxPolicyError("cloudflare_sandbox worker_url has an invalid port.") from None
        if require_https and port not in (None, 443):
            raise SandboxPolicyError("cloudflare_sandbox worker_url must use standard HTTPS port 443.")
        return worker_url, api_token, account_id, require_https

    async def _send_stream(
        self,
        client: httpx.AsyncClient,
        method: str,
        full_url: str,
        *,
        guard_outbound: bool,
        payload: Optional[Dict[str, Any]],
        headers: Dict[str, str],
    ) -> Tuple[int, bytes]:
        if self._transport is not None or not guard_outbound:
            async with client.stream(method, full_url, json=payload, headers=headers) as resp:
                return resp.status_code, await _read_bounded_body(resp)
        target = await web_access.resolve_outbound_async(full_url, purpose="partner", enforce_switch=False)
        if not target.ok:
            raise SandboxError("Cloudflare Sandbox Worker host refused by outbound security policy.")
        req = web_access.build_pinned_request(client, method, full_url, target, json=payload, headers=headers)
        resp = await client.send(req, stream=True)
        try:
            return resp.status_code, await _read_bounded_body(resp)
        finally:
            await resp.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Optional[Dict[str, Any]] = None,
        timeout_s: float = 120.0,
        allow_404: bool = False,
    ) -> Dict[str, Any]:
        base_url, api_token, account_id, guard_outbound = self._assert_permitted()
        full_url = f"{base_url}{path}"
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {api_token}",
            **({"X-Cloudflare-Account-Id": account_id} if account_id else {}),
        }
        client_kwargs: Dict[str, Any] = {
            "timeout": timeout_s,
            "follow_redirects": False,
            "trust_env": False,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        secrets = self._active_secrets()
        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                status_code, raw_body = await self._send_stream(
                    client, method, full_url, guard_outbound=guard_outbound, payload=payload, headers=headers,
                )
        except httpx.HTTPError as exc:
            raise SandboxError(
                f"Cloudflare Sandbox Worker request failed: {_scrub(type(exc).__name__, extra_secrets=secrets)}"
            ) from None
        if allow_404 and status_code == 404:
            return {}
        if not (200 <= status_code < 300):
            snippet = _scrub(raw_body[:300].decode("utf-8", errors="replace"), extra_secrets=secrets)
            raise SandboxError(f"Cloudflare Sandbox Worker returned HTTP {status_code}: {snippet}")
        return _parse_json_object(raw_body)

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
                "ttl_seconds": spec.ttl_seconds,
                "git_proxy_url": spec.git_proxy_url,
            },
            timeout_s=60.0,
        )
        ext_ref = _validate_external_ref(str(data.get("external_ref") or spec.session_id))
        workdir = _validate_workdir(data.get("workdir"))
        return SandboxHandle(
            session_id=str(data.get("session_id") or spec.session_id),
            driver=self.driver_name,
            external_ref=ext_ref,
            source_ip=None,
            workdir=workdir,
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
        if checkout_commit:
            payload["checkout_commit"] = validate_commit_sha(checkout_commit)
        data = await self._request(
            "POST",
            _session_path(handle.external_ref, "/sync-repo"),
            payload=payload,
            timeout_s=150.0,
        )
        return RepoSyncResult(
            repo=str(data.get("repo") or grant.repo),
            branch=str(data.get("branch") or target_branch or ""),
            base_ref=str(data.get("base_ref") or base_ref),
            head_sha=str(data.get("head_sha") or ""),
            workdir=_validate_workdir(data.get("workdir") or handle.workdir),
        )

    async def exec(
        self,
        handle: SandboxHandle,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
    ) -> ExecResult:
        clean_argv = validate_exec_argv(argv)
        clean_cwd = validate_relative_sandbox_path(cwd) if cwd and cwd != "." else None
        data = await self._request(
            "POST",
            _session_path(handle.external_ref, "/exec"),
            payload={"argv": list(clean_argv), "cwd": clean_cwd, "timeout_s": int(timeout_s)},
            timeout_s=float(timeout_s) + 15.0,
        )
        secrets = self._active_secrets()
        return ExecResult(
            exit_code=_parse_int_field(data.get("exit_code"), default=1, field_name="exit_code"),
            stdout=_scrub(str(data.get("stdout") or ""), extra_secrets=secrets),
            stderr=_scrub(str(data.get("stderr") or ""), extra_secrets=secrets),
            duration_ms=_parse_int_field(data.get("duration_ms"), default=0, field_name="duration_ms"),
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
        clean_argv = validate_exec_argv(argv)
        clean_cwd = validate_relative_sandbox_path(cwd) if cwd and cwd != "." else None
        clean_env = validate_sandbox_env(env)
        data = await self._request(
            "POST",
            _session_path(handle.external_ref, "/exec/jobs"),
            payload={"argv": list(clean_argv), "cwd": clean_cwd, "timeout_s": int(timeout_s), "env": clean_env},
            timeout_s=30.0,
        )
        return ExecJobStart(
            job_id=validate_job_id(str(data.get("job_id") or "")),
            status=_normalize_job_status(data.get("status") or "running"),
        )

    async def poll_exec(self, handle: SandboxHandle, job_id: str) -> ExecJobStatus:
        clean_id = validate_job_id(job_id)
        data = await self._request(
            "GET",
            _session_path(handle.external_ref, f"/exec/jobs/{clean_id}"),
            timeout_s=30.0,
        )
        secrets = self._active_secrets()
        raw_exit = data.get("exit_code")
        exit_code = None if raw_exit is None else _parse_int_field(raw_exit, default=1, field_name="exit_code")
        return ExecJobStatus(
            job_id=clean_id,
            status=_normalize_job_status(data.get("status") or "running"),
            exit_code=exit_code,
            stdout=_scrub(str(data.get("stdout") or ""), extra_secrets=secrets),
            stderr=_scrub(str(data.get("stderr") or ""), extra_secrets=secrets),
            duration_ms=_parse_int_field(data.get("duration_ms"), default=0, field_name="duration_ms"),
            truncated=bool(data.get("truncated", False)),
        )

    async def cancel_exec(self, handle: SandboxHandle, job_id: str) -> None:
        clean_id = validate_job_id(job_id)
        await self._request(
            "POST",
            _session_path(handle.external_ref, f"/exec/jobs/{clean_id}/cancel"),
            timeout_s=30.0,
        )

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None:
        validated = validate_file_transfer(files)
        if not validated:
            return
        encoded = {path: base64.b64encode(data).decode("ascii") for path, data in validated.items()}
        await self._request(
            "POST",
            _session_path(handle.external_ref, "/files"),
            payload={"files": encoded},
            timeout_s=60.0,
        )

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]:
        clean_paths = [validate_relative_sandbox_path(p) for p in paths]
        if not clean_paths:
            return {}
        data = await self._request(
            "POST",
            _session_path(handle.external_ref, "/artifacts"),
            payload={"paths": clean_paths},
            timeout_s=60.0,
        )
        raw_map = data.get("files") if isinstance(data, dict) else {}
        if not isinstance(raw_map, dict):
            return {}
        result: Dict[str, bytes] = {}
        total = 0
        for rel in clean_paths:
            b64 = raw_map.get(rel)
            if not isinstance(b64, str):
                continue
            if len(b64) > _MAX_ARTIFACT_B64_CHARS:
                raise SandboxPathError(f"Artifact '{rel}' exceeds {MAX_ARTIFACT_FILE_BYTES} byte limit.")
            try:
                decoded = base64.b64decode(b64, validate=True)
            except (ValueError, TypeError):
                raise SandboxError(f"Cloudflare Sandbox Worker returned invalid base64 for '{rel}'.") from None
            if len(decoded) > MAX_ARTIFACT_FILE_BYTES:
                raise SandboxPathError(f"Artifact '{rel}' exceeds {MAX_ARTIFACT_FILE_BYTES} byte limit.")
            total += len(decoded)
            if total > MAX_ARTIFACT_TOTAL_BYTES:
                raise SandboxPathError(f"Total artifacts exceed {MAX_ARTIFACT_TOTAL_BYTES} byte limit.")
            result[rel] = decoded
        return result

    async def destroy_session(self, handle: SandboxHandle) -> None:
        await self._request("DELETE", _session_path(handle.external_ref), timeout_s=60.0, allow_404=True)
