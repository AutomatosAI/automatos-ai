"""AWS Bedrock AgentCore Runtime ``SandboxConnector`` driver (PRD-296 Wave 4).

Executes ephemeral PDLC coding sandboxes inside customer-VPC Firecracker microVMs
hosted on Amazon Bedrock AgentCore Runtime (``networkMode: VPC``), authenticating
exclusively via short-lived EKS Pod Identity / IRSA workload-identity SigV4
signatures (``core.credentials.drivers.aws_iam``, service ``bedrock-agentcore``).

Security invariants verified in Phase 2 live spike (``eu-north-1``):
- Zero static AWS keys (``AKIA*`` and tokenless credentials are refused).
- Every request targets ``https://bedrock-agentcore.<region>.<aws-dns-suffix>`` built
  exclusively from the validated runtime ARN (never user-steerable), supporting both
  public AWS endpoints and PrivateLink Interface VPC Endpoints with TLS verification,
  no redirects, and a streaming 16 MiB response cap.
- Each Automatos sandbox maps 1-to-1 to a dedicated >=33-character
  ``X-Amzn-Bedrock-AgentCore-Runtime-Session-Id`` microVM and is explicitly
  torn down via ``POST .../stopruntimesession``.
- Silent microVM recycle (``{"ok": false, "code": "session_recycled"}`` or HTTP
  ``410``) raises ``SandboxSessionRecycledError`` so ``SandboxManager`` marks the
  session failed and revokes its ``gtok_*`` grants instead of running in an empty
  workspace.
- Any ``gtok_*`` Git proxy grant is scrubbed from raised errors.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote

import httpx

from config import config
from core import editions
from core.credentials.drivers.aws_iam import (
    AwsAmbientCredentials,
    AwsIamDriverError,
    load_ambient_workload_credentials,
    sign_aws_sigv4_headers,
)
from services.git_proxy.grants import IssuedGitGrant
from services.sandbox.protocol import (
    ALLOWED_EGRESS_MODES,
    DEFAULT_EXEC_TIMEOUT_S,
    DEFAULT_MAX_OUTPUT_BYTES,
    MAX_ARTIFACT_FILE_BYTES,
    MAX_ARTIFACT_TOTAL_BYTES,
    MAX_EXEC_TIMEOUT_S,
    ExecJobStart,
    ExecJobStatus,
    ExecResult,
    RepoSyncResult,
    SandboxError,
    SandboxHandle,
    SandboxPathError,
    SandboxPolicyError,
    SandboxSessionRecycledError,
    SandboxSpec,
    truncate_output,
    validate_exec_argv,
    validate_file_transfer,
    validate_relative_sandbox_path,
)

AGENTCORE_SERVICE = "bedrock-agentcore"
MIN_RUNTIME_SESSION_ID_LEN = 33
MAX_RESPONSE_BYTES = 16 * 1024 * 1024

_RUNTIME_ARN_RE = re.compile(
    r"^arn:(aws(?:-us-gov|-cn)?):bedrock-agentcore:([a-z]{2}(?:-[a-z]+)+-\d+):\d{12}:runtime/[A-Za-z][A-Za-z0-9_-]{1,80}$"
)
_QUALIFIER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_SESSION_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _scrub_gtok(text: str) -> str:
    return re.sub(r"gtok_[A-Za-z0-9._-]+", "gtok_[REDACTED]", text)


def _partition_dns_suffix(runtime_arn: str) -> str:
    return "amazonaws.com.cn" if runtime_arn.startswith("arn:aws-cn:") else "amazonaws.com"


def parse_agentcore_runtime_arn(runtime_arn: str, *, expected_region: Optional[str] = None) -> Tuple[str, str]:
    """Validate an AgentCore Runtime ARN and return ``(arn, region)``."""
    arn = str(runtime_arn or "").strip()
    match = _RUNTIME_ARN_RE.match(arn)
    if not match:
        raise SandboxPolicyError(
            "SANDBOX_AGENTCORE_RUNTIME_ARN must be a valid Bedrock AgentCore Runtime ARN "
            "(arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>)."
        )
    arn_region = match.group(2)
    explicit = str(expected_region or "").strip().lower()
    if explicit and explicit != arn_region:
        raise SandboxPolicyError(
            f"SANDBOX_AGENTCORE_REGION '{explicit}' does not match runtime ARN region '{arn_region}'."
        )
    return arn, arn_region


def build_runtime_session_id(session_id: str) -> str:
    """Build a deterministic >=33-char AgentCore ``runtimeSessionId`` from a sandbox session ID."""
    cleaned = _SAFE_SESSION_CHARS_RE.sub("-", str(session_id or "").strip()).strip("-")
    if not cleaned:
        raise SandboxError("Sandbox session_id cannot be empty.")
    candidate = cleaned if cleaned.startswith("automatos-sbx-") else f"automatos-sbx-{cleaned}"
    if len(candidate) < MIN_RUNTIME_SESSION_ID_LEN:
        candidate = candidate.ljust(MIN_RUNTIME_SESSION_ID_LEN, "0")
    return candidate[:128]


def _agentcore_url(region: str, runtime_arn: str, action: str, qualifier: str) -> str:
    encoded_arn = quote(runtime_arn, safe="")
    encoded_q = quote(qualifier, safe="")
    dns_suffix = _partition_dns_suffix(runtime_arn)
    return f"https://bedrock-agentcore.{region}.{dns_suffix}/runtimes/{encoded_arn}/{action}?qualifier={encoded_q}"


async def _read_bounded_body(resp: httpx.Response) -> bytes:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        if len(buf) + len(chunk) > MAX_RESPONSE_BYTES:
            raise SandboxError("AgentCore runtime response exceeded 16 MiB safety ceiling.")
        buf.extend(chunk)
    return bytes(buf)


def _decode_artifacts(raw_map: Mapping[str, Any]) -> Dict[str, bytes]:
    total = 0
    decoded: Dict[str, bytes] = {}
    for raw_path, encoded in raw_map.items():
        norm = validate_relative_sandbox_path(str(raw_path))
        data = base64.b64decode(str(encoded))
        if len(data) > MAX_ARTIFACT_FILE_BYTES:
            raise SandboxPathError(f"Artifact '{norm}' exceeds {MAX_ARTIFACT_FILE_BYTES} byte limit.")
        total += len(data)
        if total > MAX_ARTIFACT_TOTAL_BYTES:
            raise SandboxPathError(f"Total artifact payload exceeds {MAX_ARTIFACT_TOTAL_BYTES} byte limit.")
        decoded[norm] = data
    return decoded


class AgentCoreSandboxDriver:
    """``SandboxConnector`` backed by AWS Bedrock AgentCore Runtime Firecracker microVMs."""

    driver_name = "agentcore"

    def __init__(
        self,
        *,
        runtime_arn: Optional[str] = None,
        region: Optional[str] = None,
        qualifier: Optional[str] = None,
        credentials_loader: Optional[Callable[[], AwsAmbientCredentials]] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._runtime_arn = runtime_arn
        self._region = region
        self._qualifier = qualifier
        self._credentials_loader = credentials_loader or load_ambient_workload_credentials
        self._transport = transport

    def _assert_permitted(self) -> Tuple[str, str, str]:
        caps = editions.current()
        if not caps.allows_coding_sandboxes or self.driver_name not in caps.allowed_sandbox_drivers:
            raise SandboxPolicyError(
                "The 'agentcore' driver requires enterprise edition with "
                "ENTERPRISE_CODING_SANDBOXES_ENABLED=true."
            )
        raw_arn = self._runtime_arn or getattr(config, "SANDBOX_AGENTCORE_RUNTIME_ARN", "")
        raw_region = self._region or getattr(config, "SANDBOX_AGENTCORE_REGION", "")
        arn, region = parse_agentcore_runtime_arn(raw_arn, expected_region=raw_region or None)
        qualifier = str(self._qualifier or getattr(config, "SANDBOX_AGENTCORE_QUALIFIER", "DEFAULT") or "DEFAULT").strip()
        if not _QUALIFIER_RE.match(qualifier):
            raise SandboxPolicyError(f"Invalid SANDBOX_AGENTCORE_QUALIFIER: {qualifier!r}")
        return arn, region, qualifier

    async def _signed_headers(self, url: str, *, region: str, body: bytes, runtime_session_id: str) -> Dict[str, str]:
        base_headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": runtime_session_id,
        }
        try:
            creds = await asyncio.to_thread(self._credentials_loader)
            sig_headers = sign_aws_sigv4_headers(
                "POST",
                url,
                service=AGENTCORE_SERVICE,
                region=region,
                credentials=creds,
                body=body,
                headers=base_headers,
            )
        except AwsIamDriverError as exc:
            raise SandboxPolicyError(f"AgentCore workload-identity auth failed: {exc}") from None
        return {**base_headers, **sig_headers}

    async def _post_agentcore(
        self,
        action: str,
        *,
        runtime_session_id: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout_s: float = 120.0,
        allow_404: bool = False,
    ) -> Dict[str, Any]:
        arn, region, qualifier = self._assert_permitted()
        url = _agentcore_url(region, arn, action, qualifier)
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else b""
        headers = await self._signed_headers(url, region=region, body=body, runtime_session_id=runtime_session_id)
        status_code, raw_body = await self._send_http(url, body=body, headers=headers, timeout_s=timeout_s)
        if allow_404 and status_code == 404:
            return {}
        if status_code == 410:
            detail = _scrub_gtok(raw_body[:300].decode("utf-8", errors="replace"))
            raise SandboxSessionRecycledError(f"AgentCore runtime microVM recycled (HTTP 410): {detail}")
        if status_code >= 400:
            detail = _scrub_gtok(raw_body[:300].decode("utf-8", errors="replace"))
            if status_code == 424 and "session_recycled" in detail:
                raise SandboxSessionRecycledError(f"AgentCore runtime microVM recycled (HTTP 424): {detail}")
            raise SandboxError(f"AgentCore runtime returned HTTP {status_code}: {detail}")
        data = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        if isinstance(data, dict) and data.get("ok") is False:
            err = _scrub_gtok(str(data.get("error") or data.get("code") or "sandbox error")[:300])
            if data.get("code") == "session_recycled":
                raise SandboxSessionRecycledError(f"AgentCore runtime microVM recycled: {err}")
            raise SandboxError(f"AgentCore sandbox operation failed: {err}")
        return data

    async def _send_http(
        self,
        url: str,
        *,
        body: bytes,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> Tuple[int, bytes]:
        # Host is constructed solely from the validated ARN partition and region, so private
        # AWS PrivateLink Interface VPC Endpoint IPs are permitted alongside public endpoints.
        client_kwargs: Dict[str, Any] = {"timeout": timeout_s, "follow_redirects": False, "trust_env": False}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                async with client.stream("POST", url, content=body, headers=headers) as resp:
                    return resp.status_code, await _read_bounded_body(resp)
        except httpx.HTTPError as exc:
            raise SandboxError(f"AgentCore runtime request failed: {_scrub_gtok(type(exc).__name__)}") from None

    async def create_session(self, spec: SandboxSpec) -> SandboxHandle:
        if spec.egress_mode not in ALLOWED_EGRESS_MODES or (
            spec.egress_mode == "mirror_allowlist" and not spec.package_mirror_url
        ):
            raise SandboxPolicyError(
                "AgentCore driver supports egress_mode='proxy_only', 'none', or 'mirror_allowlist' "
                f"with an explicit package_mirror_url (got {spec.egress_mode!r})."
            )
        runtime_session_id = build_runtime_session_id(spec.session_id)
        data = await self._post_agentcore(
            "invocations",
            runtime_session_id=runtime_session_id,
            payload={
                "op": "create_session",
                "session_id": spec.session_id,
                "workspace_id": spec.workspace_id,
                "task_id": spec.task_id,
                "egress_mode": spec.egress_mode,
                "ttl_seconds": spec.ttl_seconds,
                "package_mirror_url": spec.package_mirror_url,
                "allow_public_registries": bool(spec.allow_public_registries),
                "env": dict(spec.env),
            },
            timeout_s=90.0,
        )
        return SandboxHandle(
            session_id=spec.session_id,
            driver=self.driver_name,
            external_ref=runtime_session_id,
            source_ip=None,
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
        runtime_session_id = handle.external_ref or build_runtime_session_id(handle.session_id)
        payload: Dict[str, Any] = {
            "op": "sync_repo",
            "session_id": handle.session_id,
            "proxy_url": grant.remote_url,
            "repo": grant.repo,
            "base_ref": base_ref,
            "branch_name": target_branch,
            "depth": depth,
        }
        if checkout_commit is not None:
            payload["checkout_commit"] = checkout_commit
        data = await self._post_agentcore(
            "invocations",
            runtime_session_id=runtime_session_id,
            payload=payload,
            timeout_s=180.0,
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
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
    ) -> ExecResult:
        cleaned_argv = list(validate_exec_argv(argv))
        bounded_timeout = min(max(int(timeout_s), 1), MAX_EXEC_TIMEOUT_S)
        runtime_session_id = handle.external_ref or build_runtime_session_id(handle.session_id)
        data = await self._post_agentcore(
            "invocations",
            runtime_session_id=runtime_session_id,
            payload={
                "op": "exec",
                "session_id": handle.session_id,
                "argv": cleaned_argv,
                "cwd": cwd,
                "timeout_s": bounded_timeout,
                "max_output_bytes": DEFAULT_MAX_OUTPUT_BYTES,
            },
            timeout_s=float(bounded_timeout) + 15.0,
        )
        stdout, out_trunc = truncate_output(str(data.get("stdout") or ""), DEFAULT_MAX_OUTPUT_BYTES)
        stderr, err_trunc = truncate_output(str(data.get("stderr") or ""), DEFAULT_MAX_OUTPUT_BYTES)
        return ExecResult(
            exit_code=int(data.get("exit_code", 1)),
            stdout=stdout,
            stderr=stderr,
            duration_ms=int(data.get("duration_ms") or 0),
            truncated=bool(data.get("truncated", False) or out_trunc or err_trunc),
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
        cleaned_argv = list(validate_exec_argv(argv))
        runtime_session_id = handle.external_ref or build_runtime_session_id(handle.session_id)
        data = await self._post_agentcore(
            "invocations",
            runtime_session_id=runtime_session_id,
            payload={
                "op": "start_exec",
                "session_id": handle.session_id,
                "argv": cleaned_argv,
                "cwd": cwd,
                "timeout_s": max(1, int(timeout_s)),
                "max_output_bytes": DEFAULT_MAX_OUTPUT_BYTES,
                "env": dict(env or {}),
            },
            timeout_s=30.0,
        )
        return ExecJobStart(job_id=str(data["job_id"]), status=str(data.get("status") or "running"))

    async def poll_exec(self, handle: SandboxHandle, job_id: str) -> ExecJobStatus:
        runtime_session_id = handle.external_ref or build_runtime_session_id(handle.session_id)
        data = await self._post_agentcore(
            "invocations",
            runtime_session_id=runtime_session_id,
            payload={"op": "poll_exec", "session_id": handle.session_id, "job_id": str(job_id)},
            timeout_s=30.0,
        )
        stdout, out_trunc = truncate_output(str(data.get("stdout") or ""), DEFAULT_MAX_OUTPUT_BYTES)
        stderr, err_trunc = truncate_output(str(data.get("stderr") or ""), DEFAULT_MAX_OUTPUT_BYTES)
        raw_exit = data.get("exit_code")
        return ExecJobStatus(
            job_id=str(data.get("job_id") or job_id),
            status=str(data.get("status") or "running"),
            exit_code=int(raw_exit) if raw_exit is not None else None,
            stdout=stdout,
            stderr=stderr,
            duration_ms=int(data.get("duration_ms") or 0),
            truncated=bool(data.get("truncated", False) or out_trunc or err_trunc),
        )

    async def cancel_exec(self, handle: SandboxHandle, job_id: str) -> None:
        runtime_session_id = handle.external_ref or build_runtime_session_id(handle.session_id)
        await self._post_agentcore(
            "invocations",
            runtime_session_id=runtime_session_id,
            payload={"op": "cancel_exec", "session_id": handle.session_id, "job_id": str(job_id)},
            timeout_s=30.0,
        )

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None:
        cleaned = validate_file_transfer(files)
        encoded = {path: base64.b64encode(raw).decode("ascii") for path, raw in cleaned.items()}
        runtime_session_id = handle.external_ref or build_runtime_session_id(handle.session_id)
        await self._post_agentcore(
            "invocations",
            runtime_session_id=runtime_session_id,
            payload={"op": "copy_files", "session_id": handle.session_id, "files_b64": encoded},
            timeout_s=60.0,
        )

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]:
        cleaned_paths = [validate_relative_sandbox_path(p) for p in paths]
        runtime_session_id = handle.external_ref or build_runtime_session_id(handle.session_id)
        data = await self._post_agentcore(
            "invocations",
            runtime_session_id=runtime_session_id,
            payload={"op": "read_artifacts", "session_id": handle.session_id, "paths": cleaned_paths},
            timeout_s=60.0,
        )
        return _decode_artifacts(data.get("files_b64") or {})

    async def destroy_session(self, handle: SandboxHandle) -> None:
        runtime_session_id = handle.external_ref or build_runtime_session_id(handle.session_id)
        await self._post_agentcore(
            "stopruntimesession",
            runtime_session_id=runtime_session_id,
            payload=None,
            timeout_s=30.0,
            allow_404=True,
        )
