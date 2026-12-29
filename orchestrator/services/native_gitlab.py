"""PRD-323 Wave 3: Native GitLab Merge Request API client (SSRF-pinned, workspace-scoped).

Supports GitLab SaaS (``https://gitlab.com``) and self-hosted HTTPS GitLab instances using
the workspace's active ``gitlab`` credential (``access_token`` + ``server``).
All outbound calls go through ``core.security.pinned_http.pinned_client`` so private/loopback/
link-local/metadata IPs, plaintext ``http://``, and 3xx redirects are strictly refused.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote, urlparse
from uuid import UUID

import httpx

from core.security.call_limits import AnswerCompressed, AnswerTooLarge, CallLimitReached, CallLimits
from core.security.pinned_http import AddressRefused, limit_reached, pinned_client, refused_by_the_pin
from services.pdlc.app_check import redact_secrets
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.sandbox.protocol import SandboxError, validate_commit_sha

logger = logging.getLogger(__name__)

DEFAULT_GITLAB_SERVER = "https://gitlab.com"
_PROJECT_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
_DISCUSSION_ID_RE = re.compile(r"^[0-9a-fA-F]{16,64}$")
_ALLOWED_STATUS_STATES = frozenset({"pending", "running", "success", "failed", "canceled"})
_MAX_PROJECT_SEGMENTS = 6
_MAX_RESPONSE_BYTES = 2_000_000
_MAX_DIFF_FILES = 150
_MAX_DISCUSSIONS_PAGES = 5
_HTTP_TIMEOUT_SECONDS = 25.0
_GITLAB_MAX_IN_FLIGHT = 8


class GitLabError(RuntimeError):
    """Base error for native GitLab API failures."""


class GitLabConfigError(GitLabError):
    """Invalid GitLab server URL, project path, MR IID, or missing credential."""


class GitLabTransientError(GitLabError):
    """Transient network, rate-limit, or 5xx GitLab error."""


@dataclass(frozen=True)
class GitLabMrAddress:
    """Parsed GitLab merge request coordinates."""

    server: str
    project_path: str
    mr_iid: int


def _extract_safe_port(parsed: Any) -> Optional[int]:
    try:
        port = parsed.port
    except ValueError as exc:
        raise GitLabConfigError("GitLab server URL has an invalid port.") from exc
    if port is not None and not (1 <= port <= 65535):
        raise GitLabConfigError("GitLab server URL port must be in 1..65535.")
    return port


def validate_gitlab_server(raw_server: Optional[str]) -> str:
    """Validate and normalize a GitLab HTTPS base URL (no userinfo, params, query, fragment, or traversal)."""
    text = str(raw_server or "").strip().rstrip("/") or DEFAULT_GITLAB_SERVER
    parsed = urlparse(text)
    if parsed.scheme != "https" or not parsed.hostname:
        raise GitLabConfigError("GitLab server URL must use https:// with a valid hostname.")
    if parsed.username or parsed.password or parsed.params or parsed.query or parsed.fragment:
        raise GitLabConfigError("GitLab server URL must not include credentials, params, query, or fragment.")
    if ".." in parsed.path or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise GitLabConfigError("GitLab server URL contains disallowed characters.")
    port_num = _extract_safe_port(parsed)
    host = parsed.hostname.lower()
    host_fmt = f"[{host}]" if ":" in host else host
    port = f":{port_num}" if port_num and port_num != 443 else ""
    path = parsed.path.rstrip("/")
    return f"https://{host_fmt}{port}{path}"


def validate_gitlab_project_path(raw_path: str) -> str:
    """Validate a GitLab project path (``group/project`` or ``group/subgroup/project``)."""
    text = str(raw_path or "").strip().strip("/")
    if not text or len(text) > 256:
        raise GitLabConfigError("GitLab project path must be 1..256 characters (group/project).")
    segments = text.split("/")
    if len(segments) < 2 or len(segments) > _MAX_PROJECT_SEGMENTS:
        raise GitLabConfigError("GitLab project path must have 2..6 '/'-separated segments.")
    for seg in segments:
        if seg in (".", "..") or not _PROJECT_SEGMENT_RE.match(seg):
            raise GitLabConfigError(f"Invalid GitLab project path segment '{seg[:40]}'.")
    return "/".join(segments)


def parse_gitlab_mr_url(raw_url: str) -> GitLabMrAddress:
    """Parse ``https://<host>/<group>[/<subgroup>]/<project>/-/merge_requests/<iid>``."""
    text = str(raw_url or "").strip()
    parsed = urlparse(text)
    if parsed.scheme != "https" or not parsed.hostname:
        raise GitLabConfigError("GitLab MR URL must use https://.")
    if parsed.username or parsed.password or parsed.params or parsed.query or parsed.fragment:
        raise GitLabConfigError("GitLab MR URL must not contain credentials, params, query, or fragment.")
    marker = "/-/merge_requests/"
    if marker not in parsed.path:
        raise GitLabConfigError("URL is not a GitLab merge request URL (missing '/-/merge_requests/<iid>').")
    proj_raw, _, tail = parsed.path.partition(marker)
    iid_str = tail.strip("/").split("/", 1)[0]
    if not iid_str.isdigit() or int(iid_str) < 1:
        raise GitLabConfigError("GitLab MR URL must end with a positive numeric merge request IID.")
    port_num = _extract_safe_port(parsed)
    host = parsed.hostname.lower()
    host_fmt = f"[{host}]" if ":" in host else host
    server = validate_gitlab_server(f"https://{host_fmt}" + (f":{port_num}" if port_num else ""))
    project_path = validate_gitlab_project_path(proj_raw)
    return GitLabMrAddress(server=server, project_path=project_path, mr_iid=int(iid_str))


def validate_mr_iid(raw: Any) -> int:
    if isinstance(raw, bool):
        raise GitLabConfigError("Merge request IID must be a positive integer.")
    try:
        iid = int(raw)
    except (TypeError, ValueError) as exc:
        raise GitLabConfigError("Merge request IID must be a positive integer.") from exc
    if iid < 1:
        raise GitLabConfigError("Merge request IID must be >= 1.")
    return iid


def validate_discussion_id(raw: Any) -> str:
    did = str(raw or "").strip()
    if not _DISCUSSION_ID_RE.match(did):
        raise GitLabConfigError("Invalid GitLab discussion ID.")
    return did


def _encode_project(project_path: str) -> str:
    return quote(validate_gitlab_project_path(project_path), safe="")


_GITLAB_CREDENTIAL_TYPE_NAMES = ("gitlab_api", "gitlab", "gitlabApi")


def _resolve_gitlab_credential_sync(workspace_id: UUID) -> Tuple[str, str]:
    """Load the active workspace GitLab credential (prioritizing seeded ``gitlab_api``)."""
    from core.credentials.resolver import resolve_credential_row_sync
    from core.database.database import SessionLocal
    from core.models.credentials import Credential, CredentialType

    with SessionLocal() as db:
        rows = (
            db.query(Credential, CredentialType.name)
            .join(CredentialType, Credential.credential_type_id == CredentialType.id)
            .filter(
                Credential.workspace_id == workspace_id,
                Credential.is_active.is_(True),
                CredentialType.name.in_(_GITLAB_CREDENTIAL_TYPE_NAMES),
            )
            .order_by(Credential.id.asc())
            .all()
        )
        if not rows:
            raise GitLabConfigError("No active GitLab credential is configured for this workspace.")
        rank = {name: idx for idx, name in enumerate(_GITLAB_CREDENTIAL_TYPE_NAMES)}
        cred = min(rows, key=lambda pair: (rank.get(pair[1], 99), pair[0].id))[0]
        fields = resolve_credential_row_sync(db, cred, service_name="native_gitlab")
    token = str(fields.get("access_token") or "").strip()
    if not token:
        raise GitLabConfigError("GitLab credential is missing access_token.")
    server = validate_gitlab_server(fields.get("server"))
    return token, server


def _format_gitlab_diffs_as_unified(diffs: Sequence[Mapping[str, Any]]) -> str:
    """Convert GitLab ``/merge_requests/{iid}/diffs`` entries into unified diff text for ``pr_diff_mapper``."""
    blocks: List[str] = []
    for entry in list(diffs)[:_MAX_DIFF_FILES]:
        if not isinstance(entry, Mapping):
            continue
        new_path = str(entry.get("new_path") or entry.get("old_path") or "").strip()
        if not new_path:
            continue
        status = "modified"
        if entry.get("new_file"):
            status = "added"
        elif entry.get("deleted_file"):
            status = "removed"
        elif entry.get("renamed_file"):
            status = "renamed"
        patch = str(entry.get("diff") or "").strip()
        if not patch:
            continue
        blocks.append(f"--- {new_path} ({status})\n{patch}")
    return "\n\n".join(blocks)


class NativeGitLabClient:
    """Async wrapper over SSRF-pinned ``httpx.Client`` for GitLab REST v4 MR operations."""

    def __init__(
        self,
        *,
        token: str,
        server: str = DEFAULT_GITLAB_SERVER,
        workspace_id: Optional[UUID] = None,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self._token = token.strip()
        self.server = validate_gitlab_server(server)
        self._api_base = f"{self.server}/api/v4"
        self._owner = f"gitlab:{workspace_id}" if workspace_id is not None else None
        self._injected_client = client

    @classmethod
    async def for_workspace(cls, workspace_id: UUID) -> "NativeGitLabClient":
        token, server = await asyncio.to_thread(_resolve_gitlab_credential_sync, workspace_id)
        return cls(token=token, server=server, workspace_id=workspace_id)

    def _headers(self) -> Dict[str, str]:
        return {
            "PRIVATE-TOKEN": self._token,
            "Accept": "application/json",
            "User-Agent": "Automatos-PR-Review-Bot/1.0",
        }

    def _request_sync(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        json_body: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[int, Any]:
        url = f"{self._api_base}{path}"
        limits = CallLimits(
            max_seconds=30.0,
            max_bytes=_MAX_RESPONSE_BYTES,
            in_flight=_GITLAB_MAX_IN_FLIGHT,
            owner=self._owner,
        )
        client = self._injected_client or pinned_client(
            timeout=_HTTP_TIMEOUT_SECONDS, limits=limits, purpose="git_proxy",
        )
        owns = self._injected_client is None
        try:
            resp = client.request(method, url, headers=self._headers(), params=params, json=json_body)
            status = resp.status_code
            try:
                body: Any = resp.json() if resp.content else {}
            except ValueError:
                body = {"message": resp.text[:300]}
            return status, body
        except AddressRefused as exc:
            raise GitLabConfigError(f"GitLab server address refused by SSRF guard: {exc}") from None
        except CallLimitReached as exc:
            if isinstance(exc, (AnswerTooLarge, AnswerCompressed)):
                raise GitLabError(f"GitLab response rejected by size/compression limit: {exc}") from None
            raise GitLabTransientError(f"GitLab request hit call limit: {exc}") from None
        except httpx.HTTPError as exc:
            if refused_by_the_pin(exc):
                raise GitLabConfigError("GitLab server address refused by SSRF guard.") from None
            hit = limit_reached(exc)
            if hit is not None:
                if isinstance(hit, (AnswerTooLarge, AnswerCompressed)):
                    raise GitLabError(f"GitLab response rejected by size/compression limit: {hit}") from None
                raise GitLabTransientError(f"GitLab request hit call limit: {hit}") from None
            raise GitLabTransientError(f"GitLab HTTP transport error: {type(exc).__name__}") from None
        finally:
            if owns:
                client.close()

    async def _call(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        json_body: Optional[Mapping[str, Any]] = None,
        allow_404: bool = False,
    ) -> Optional[Any]:
        status, body = await asyncio.to_thread(
            self._request_sync, method, path, params=params, json_body=json_body,
        )
        if allow_404 and status == 404:
            return None
        if 300 <= status < 400:
            raise GitLabConfigError(f"GitLab API returned redirect HTTP {status}; redirects are refused.")
        if status == 429 or status >= 500:
            raise GitLabTransientError(f"GitLab API returned transient HTTP {status}.")
        if status >= 400:
            msg = body.get("message") if isinstance(body, Mapping) else str(body)
            safe_msg = redact_secrets(str(msg or "")[:240])
            raise GitLabError(f"GitLab API HTTP {status}: {safe_msg}")
        return body

    async def get_current_user(self) -> Dict[str, Any]:
        data = await self._call("GET", "/user")
        return dict(data) if isinstance(data, Mapping) else {}

    async def get_merge_request(self, project_path: str, mr_iid: int) -> Dict[str, Any]:
        proj = _encode_project(project_path)
        iid = validate_mr_iid(mr_iid)
        data = await self._call("GET", f"/projects/{proj}/merge_requests/{iid}")
        if not isinstance(data, Mapping):
            raise GitLabError("Unexpected GitLab merge request response payload.")
        return dict(data)

    async def get_mr_diffs_unified(self, project_path: str, mr_iid: int) -> str:
        proj = _encode_project(project_path)
        iid = validate_mr_iid(mr_iid)
        all_entries: List[Mapping[str, Any]] = []
        for page in range(1, _MAX_DISCUSSIONS_PAGES + 1):
            data = await self._call(
                "GET",
                f"/projects/{proj}/merge_requests/{iid}/diffs",
                params={"per_page": 100, "page": page},
            )
            batch = [x for x in data if isinstance(x, Mapping)] if isinstance(data, list) else []
            all_entries.extend(batch)
            if len(batch) < 100 or len(all_entries) >= _MAX_DIFF_FILES:
                break
        return _format_gitlab_diffs_as_unified(all_entries)

    async def get_file_content(self, project_path: str, file_path: str, ref: str) -> Optional[str]:
        proj = _encode_project(project_path)
        clean_file = str(file_path or "").strip().lstrip("/")
        if not clean_file or ".." in clean_file.split("/"):
            raise GitLabConfigError("Invalid repository file path.")
        encoded_file = quote(clean_file, safe="")
        data = await self._call(
            "GET",
            f"/projects/{proj}/repository/files/{encoded_file}",
            params={"ref": ref},
            allow_404=True,
        )
        if not isinstance(data, Mapping):
            return None
        raw_content = data.get("content")
        encoding = str(data.get("encoding") or "").lower()
        if not isinstance(raw_content, str):
            return None
        if encoding == "base64":
            return base64.b64decode(raw_content, validate=False).decode("utf-8", errors="replace")
        return raw_content

    async def create_mr_note(self, project_path: str, mr_iid: int, body: str) -> Dict[str, Any]:
        proj = _encode_project(project_path)
        iid = validate_mr_iid(mr_iid)
        data = await self._call(
            "POST", f"/projects/{proj}/merge_requests/{iid}/notes", json_body={"body": body},
        )
        return dict(data) if isinstance(data, Mapping) else {}

    async def create_mr_discussion(
        self,
        project_path: str,
        mr_iid: int,
        *,
        body: str,
        position: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        proj = _encode_project(project_path)
        iid = validate_mr_iid(mr_iid)
        payload: Dict[str, Any] = {"body": body}
        if position is not None:
            payload["position"] = dict(position)
        data = await self._call(
            "POST", f"/projects/{proj}/merge_requests/{iid}/discussions", json_body=payload,
        )
        return dict(data) if isinstance(data, Mapping) else {}

    async def list_mr_discussions(self, project_path: str, mr_iid: int) -> Tuple[List[Dict[str, Any]], bool]:
        """List MR discussions up to ``_MAX_DISCUSSIONS_PAGES`` pages; returns ``(items, incomplete)``."""
        proj = _encode_project(project_path)
        iid = validate_mr_iid(mr_iid)
        collected: List[Dict[str, Any]] = []
        incomplete = False
        for page in range(1, _MAX_DISCUSSIONS_PAGES + 1):
            batch = await self._call(
                "GET",
                f"/projects/{proj}/merge_requests/{iid}/discussions",
                params={"per_page": 100, "page": page},
            )
            items = [dict(x) for x in batch if isinstance(x, Mapping)] if isinstance(batch, list) else []
            collected.extend(items)
            if len(items) < 100:
                break
            if page == _MAX_DISCUSSIONS_PAGES:
                incomplete = True
        return collected, incomplete

    async def resolve_mr_discussion(self, project_path: str, mr_iid: int, discussion_id: str) -> Dict[str, Any]:
        proj = _encode_project(project_path)
        iid = validate_mr_iid(mr_iid)
        did = validate_discussion_id(discussion_id)
        data = await self._call(
            "PUT",
            f"/projects/{proj}/merge_requests/{iid}/discussions/{did}",
            json_body={"resolved": True},
        )
        return dict(data) if isinstance(data, Mapping) else {}

    async def list_commit_statuses(self, project_path: str, commit_sha: str) -> Tuple[List[Dict[str, Any]], bool]:
        """List commit statuses up to ``_MAX_DISCUSSIONS_PAGES`` pages; returns ``(items, incomplete)``."""
        proj = _encode_project(project_path)
        try:
            clean_sha = validate_commit_sha(commit_sha)
        except SandboxError as exc:
            raise GitLabConfigError(str(exc)) from None
        collected: List[Dict[str, Any]] = []
        incomplete = False
        for page in range(1, _MAX_DISCUSSIONS_PAGES + 1):
            data = await self._call(
                "GET",
                f"/projects/{proj}/repository/commits/{clean_sha}/statuses",
                params={"per_page": 100, "page": page},
            )
            batch = [dict(x) for x in data if isinstance(x, Mapping)] if isinstance(data, list) else []
            collected.extend(batch)
            if len(batch) < 100:
                break
            if page == _MAX_DISCUSSIONS_PAGES:
                incomplete = True
        return collected, incomplete

    async def set_commit_status(
        self,
        project_path: str,
        commit_sha: str,
        *,
        state: str,
        name: str,
        description: str,
        ref: Optional[str] = None,
        target_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        proj = _encode_project(project_path)
        try:
            clean_sha = validate_commit_sha(commit_sha)
        except SandboxError as exc:
            raise GitLabConfigError(str(exc)) from None
        clean_state = str(state or "").strip().lower()
        if clean_state not in _ALLOWED_STATUS_STATES:
            raise GitLabConfigError(f"GitLab commit status state must be one of {sorted(_ALLOWED_STATUS_STATES)}.")
        clean_name = str(name or "").strip()[:120]
        if not clean_name or clean_name.lower().startswith("automatos/approved"):
            raise GitLabConfigError("GitLab review status cannot use reserved prefix 'automatos/approved'.")
        payload: Dict[str, Any] = {
            "state": clean_state,
            "name": clean_name,
            "description": str(description or "")[:255],
        }
        if ref:
            try:
                payload["ref"] = validate_branch_name(ref, field="branch")
            except AppYamlError as exc:
                raise GitLabConfigError(str(exc)) from None
        if target_url and str(target_url).startswith("https://"):
            payload["target_url"] = str(target_url)[:500]
        data = await self._call("POST", f"/projects/{proj}/statuses/{clean_sha}", json_body=payload)
        return dict(data) if isinstance(data, Mapping) else {}


__all__ = [
    "DEFAULT_GITLAB_SERVER",
    "GitLabConfigError",
    "GitLabError",
    "GitLabMrAddress",
    "GitLabTransientError",
    "NativeGitLabClient",
    "parse_gitlab_mr_url",
    "validate_discussion_id",
    "validate_gitlab_project_path",
    "validate_gitlab_server",
    "validate_mr_iid",
]
