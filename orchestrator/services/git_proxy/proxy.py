"""Smart-HTTP Git Branch-Guard Proxy upstream forwarding & fail-closed audit (PRD-296 S1.1)."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

import httpx
from sqlalchemy.orm import Session

from core.credentials.drivers.audit import DriverAuditError, record_driver_audit
from core.credentials.drivers.github_app import GitHubAppError, mint_installation_token
from core.credentials.encryption import get_encryption_service
from core.models.credentials import Credential
from core.models.sandbox_git_grants import SandboxGitGrant
from core.security import web_access
from services.git_proxy.grants import GitGrantAuthError, verify_git_grant
from services.git_proxy.pktline import (
    DEFAULT_MAX_BODY_BYTES,
    PayloadTooLargeError,
    PktLineError,
    RefUpdateViolation,
    decompress_body_capped,
    filter_receive_pack_refs,
    parse_and_validate_receive_pack,
)

logger = logging.getLogger(__name__)

UPSTREAM_TIMEOUT_SECONDS = 120.0
ALLOWED_SERVICES = frozenset({"git-upload-pack", "git-receive-pack"})


class GitProxyError(RuntimeError):
    """Raised when upstream Git forwarding or fail-closed auditing fails."""

    def __init__(self, message: str, *, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class UpstreamResult:
    status_code: int
    content_type: str
    body: bytes


def _derive_git_web_base(api_base_url: Optional[str]) -> str:
    """Map GitHub API base URL (github.com or GHES ``/api/v3``) to Git Smart-HTTP base URL."""
    cleaned = (api_base_url or "").strip().rstrip("/")
    if not cleaned:
        return "https://github.com"
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if host == "api.github.com":
        return "https://github.com"
    port_suffix = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{host}{port_suffix}"


def _audit_proxy_event(
    db: Session,
    grant: SandboxGitGrant,
    *,
    action: str,
    success: bool,
    error_message: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    try:
        record_driver_audit(
            db,
            credential_id=grant.credential_id,
            action=action,
            success=success,
            error_message=error_message,
            metadata={
                "grant_id": str(grant.id),
                "task_id": grant.task_id,
                "session_id": grant.session_id,
                "repo": grant.repo,
                **(metadata or {}),
            },
        )
    except DriverAuditError as exc:
        raise GitProxyError(f"Fail-closed audit logging failed: {exc}", status_code=503) from exc


async def _mint_upstream_auth(
    db: Session,
    grant: SandboxGitGrant,
    *,
    write: bool,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Tuple[str, str]:
    """Mint a single-repo, workflow-free GitHub App token and return ``(git_base_url, token)``."""
    cred = (
        db.query(Credential)
        .filter(
            Credential.id == grant.credential_id,
            Credential.workspace_id == grant.workspace_id,
            Credential.is_active.is_(True),
        )
        .first()
    )
    if cred is None:
        raise GitGrantAuthError("Bound GitHub App credential is missing or inactive.")
    from core.credentials.resolver import get_credential_resolver
    data = await get_credential_resolver().resolve_credential_by_id_async(
        db, cred.workspace_id, cred.id, service_name="git_proxy"
    )
    perm_level = "write" if write else "read"
    try:
        minted = await mint_installation_token(
            app_id=str(data.get("app_id") or ""),
            private_key_pem=str(data.get("private_key_pem") or ""),
            installation_id=str(data.get("installation_id") or ""),
            api_base_url=data.get("api_base_url"),
            repository=grant.repo,
            permissions={"contents": perm_level},
            allowed_repositories=data.get("allowed_repositories"),
            transport=transport,
            db=db,
            credential=cred,
            workspace_id=grant.workspace_id,
        )
    except GitHubAppError as exc:
        raise GitProxyError(f"GitHub App token mint failed: {exc}", status_code=502) from exc
    return _derive_git_web_base(data.get("api_base_url")), minted.token


def _basic_auth_header(token: str) -> str:
    raw = f"x-access-token:{token}".encode("utf-8")
    return "Basic " + base64.b64encode(raw).decode("ascii")


async def _read_response_capped(resp: httpx.Response, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_bytes():
        total += len(chunk)
        if total > max_bytes:
            raise GitProxyError(f"Git upstream response exceeded {max_bytes} byte cap.", status_code=502)
        chunks.append(chunk)
    return b"".join(chunks)


async def _forward_upstream(
    method: str,
    url: str,
    *,
    token: str,
    headers: Dict[str, str],
    body: Optional[bytes] = None,
    max_response_bytes: int = DEFAULT_MAX_BODY_BYTES,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> UpstreamResult:
    upstream_headers = {
        "Authorization": _basic_auth_header(token),
        "User-Agent": headers.get("user-agent") or "Automatos-GitProxy/1.0",
    }
    for src_key, dst_key in (("content-type", "Content-Type"), ("accept", "Accept"), ("git-protocol", "Git-Protocol")):
        if src_key in headers:
            upstream_headers[dst_key] = headers[src_key]

    client_kwargs: Dict[str, Any] = {"timeout": UPSTREAM_TIMEOUT_SECONDS, "follow_redirects": False, "trust_env": False}
    if transport is not None:
        client_kwargs["transport"] = transport
        async with httpx.AsyncClient(**client_kwargs) as client:
            async with client.stream(method, url, headers=upstream_headers, content=body) as resp:
                data = await _read_response_capped(resp, max_response_bytes)
                return UpstreamResult(resp.status_code, resp.headers.get("content-type", "application/octet-stream"), data)

    target = await web_access.resolve_outbound_async(url, purpose="git_proxy", enforce_switch=False)
    if not target.ok:
        raise GitProxyError(f"Git upstream host refused by outbound policy: {target.reason}", status_code=403)
    async with httpx.AsyncClient(**client_kwargs) as client:
        req = web_access.build_pinned_request(client, method, url, target, headers=upstream_headers, content=body)
        resp = await client.send(req, stream=True)
        try:
            data = await _read_response_capped(resp, max_response_bytes)
            return UpstreamResult(resp.status_code, resp.headers.get("content-type", "application/octet-stream"), data)
        finally:
            await resp.aclose()


async def handle_info_refs(
    db: Session,
    *,
    grant_id: str,
    raw_token: str,
    owner: str,
    repo: str,
    service: str,
    git_protocol: Optional[str] = None,
    source_ip: Optional[str] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    token_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> UpstreamResult:
    """Handle Smart-HTTP ``GET /info/refs?service=git-upload-pack|git-receive-pack``."""
    if service not in ALLOWED_SERVICES:
        raise GitProxyError(f"Unsupported Git Smart-HTTP service: {service!r}", status_code=400)
    is_write = service == "git-receive-pack"
    grant = verify_git_grant(
        db,
        grant_id=grant_id,
        raw_token=raw_token,
        repo=f"{owner}/{repo}",
        require_write=is_write,
        source_ip=source_ip,
    )
    git_base, token = await _mint_upstream_auth(db, grant, write=is_write, transport=token_transport)
    headers: Dict[str, str] = {"accept": f"application/x-{service}-advertisement"}
    if not is_write and git_protocol:
        headers["git-protocol"] = git_protocol
    upstream_url = f"{git_base}/{grant.repo}.git/info/refs?service={service}"
    res = await _forward_upstream("GET", upstream_url, token=token, headers=headers, transport=transport)
    if is_write and 200 <= res.status_code < 300:
        filtered = filter_receive_pack_refs(res.body, allowed_branch_prefix=grant.allowed_branch_prefix)
        return UpstreamResult(status_code=res.status_code, content_type=res.content_type, body=filtered)
    return res


async def handle_upload_pack(
    db: Session,
    *,
    grant_id: str,
    raw_token: str,
    owner: str,
    repo: str,
    raw_body: bytes,
    content_type: str,
    content_encoding: Optional[str] = None,
    git_protocol: Optional[str] = None,
    source_ip: Optional[str] = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    token_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> UpstreamResult:
    """Handle Smart-HTTP ``POST /git-upload-pack`` (clone/fetch), decoding optional gzip."""
    grant = verify_git_grant(
        db, grant_id=grant_id, raw_token=raw_token, repo=f"{owner}/{repo}", require_write=False, source_ip=source_ip,
    )
    try:
        decoded_body = decompress_body_capped(raw_body, content_encoding, max_bytes=max_body_bytes)
    except PayloadTooLargeError as exc:
        raise GitProxyError(str(exc), status_code=413) from exc
    except PktLineError as exc:
        raise GitProxyError(str(exc), status_code=400) from exc
    git_base, token = await _mint_upstream_auth(db, grant, write=False, transport=token_transport)
    headers = {
        "content-type": content_type or "application/x-git-upload-pack-request",
        "accept": "application/x-git-upload-pack-result",
    }
    if git_protocol:
        headers["git-protocol"] = git_protocol
    res = await _forward_upstream(
        "POST", f"{git_base}/{grant.repo}.git/git-upload-pack",
        token=token, headers=headers, body=decoded_body, max_response_bytes=max_body_bytes, transport=transport,
    )
    _audit_proxy_event(db, grant, action="git_proxy_fetch", success=200 <= res.status_code < 300, metadata={"status": res.status_code})
    return res


def _inspect_or_audit_refusal(
    db: Session,
    grant: SandboxGitGrant,
    *,
    raw_body: bytes,
    content_encoding: Optional[str],
    max_body_bytes: int,
):
    try:
        return parse_and_validate_receive_pack(
            raw_body,
            allowed_branch_prefix=grant.allowed_branch_prefix,
            allow_delete=grant.allow_delete,
            content_encoding=content_encoding,
            max_body_bytes=max_body_bytes,
        )
    except RefUpdateViolation as exc:
        _audit_proxy_event(
            db, grant, action="git_proxy_push_refused", success=False, error_message=exc.reason,
            metadata={"ref": exc.refname, "old_oid": exc.old_oid, "new_oid": exc.new_oid},
        )
        raise GitProxyError(exc.reason, status_code=403) from exc
    except PayloadTooLargeError as exc:
        _audit_proxy_event(db, grant, action="git_proxy_push_refused", success=False, error_message=str(exc))
        raise GitProxyError(str(exc), status_code=413) from exc
    except PktLineError as exc:
        _audit_proxy_event(db, grant, action="git_proxy_push_refused", success=False, error_message=str(exc))
        raise GitProxyError(str(exc), status_code=400) from exc


async def handle_receive_pack(
    db: Session,
    *,
    grant_id: str,
    raw_token: str,
    owner: str,
    repo: str,
    raw_body: bytes,
    content_encoding: Optional[str] = None,
    source_ip: Optional[str] = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    token_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> UpstreamResult:
    """Inspect pkt-line ref updates BEFORE contacting GitHub, then forward exact inspected bytes."""
    grant = verify_git_grant(
        db, grant_id=grant_id, raw_token=raw_token, repo=f"{owner}/{repo}", require_write=True, source_ip=source_ip,
    )
    # Git >1 MiB push pre-flight auth probe sends a bare 4-byte flush-pkt (0000).
    if not content_encoding and raw_body == b"0000":
        return UpstreamResult(status_code=200, content_type="application/x-git-receive-pack-result", body=b"")
    inspected = _inspect_or_audit_refusal(
        db, grant, raw_body=raw_body, content_encoding=content_encoding, max_body_bytes=max_body_bytes,
    )
    refs_meta = [{"ref": u.refname, "old_oid": u.old_oid, "new_oid": u.new_oid} for u in inspected.updates]
    # Fail-closed audit BEFORE forwarding upstream so no push escapes unaudited.
    _audit_proxy_event(
        db, grant, action="git_proxy_push_attempt", success=True,
        metadata={"refs": refs_meta, "shallow_count": len(inspected.shallow_oids)},
    )
    git_base, token = await _mint_upstream_auth(db, grant, write=True, transport=token_transport)
    headers = {
        "content-type": "application/x-git-receive-pack-request",
        "accept": "application/x-git-receive-pack-result",
    }
    res = await _forward_upstream(
        "POST", f"{git_base}/{grant.repo}.git/git-receive-pack",
        token=token, headers=headers, body=inspected.decoded_body,
        max_response_bytes=max_body_bytes, transport=transport,
    )
    _audit_proxy_event(
        db, grant, action="git_proxy_push", success=200 <= res.status_code < 300,
        metadata={"status": res.status_code, "refs": refs_meta, "shallow_count": len(inspected.shallow_oids)},
    )
    return res
