"""Native Plane 1 GitHub App helpers for workspace GitHub browsing, cloning, and PR readiness/merge.

Used by ``api/workspace_github.py`` and ``services/ticket_pr_merge.py`` so GitHub works with zero
Composio dependency when the workspace has an active ``github_app`` credential (PRD-295 S2.3).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import quote, urlparse
from uuid import UUID

import httpx

from core.credentials.drivers.github_app import (
    GitHubAppError,
    mint_installation_token,
    normalize_api_base_url,
)
from core.security import web_access

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 15.0
# What reads a repository's files: the path of each, and the input that is in it.
_READS: Mapping[str, Tuple[str, str]] = {
    "GITHUB_GET_A_BRANCH": ("branches/{}", "branch"), "GITHUB_GET_A_TREE": ("git/trees/{}?recursive=1", "tree_sha"),
    "GITHUB_GET_A_BLOB": ("git/blobs/{}", "file_sha")}


def _uuid(val: Any) -> UUID:
    return val if isinstance(val, UUID) else UUID(str(val))


def expected_git_host(api_base_url: Optional[str]) -> str:
    """Return the exact git HTTPS host corresponding to a GitHub / GHES ``api_base_url``."""
    base = normalize_api_base_url(api_base_url)
    host = (urlparse(base).hostname or "").lower()
    if host == "api.github.com":
        return "github.com"
    return host


def find_workspace_github_app(db: Any, workspace_id: Any) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Return ``(credential, decrypted_fields)`` for the workspace's active ``github_app``, or None."""
    if db is None or workspace_id is None:
        return None
    from core.credentials.encryption import get_encryption_service
    from core.models.credentials import Credential, CredentialType

    row = (
        db.query(Credential)
        .join(CredentialType, Credential.credential_type_id == CredentialType.id)
        .filter(
            Credential.workspace_id == _uuid(workspace_id),
            Credential.is_active.is_(True),
            CredentialType.name == "github_app",
        )
        .order_by(Credential.updated_at.desc(), Credential.id.desc())
        .first()
    )
    if row is None or str(getattr(row, "test_status", "") or "").lower() == "expired":
        return None
    from core.credentials.resolver import resolve_credential_row_sync
    fields = resolve_credential_row_sync(db, row, service_name="native_github")
    if not (fields.get("app_id") and fields.get("installation_id") and fields.get("private_key_pem")):
        return None
    return row, fields


async def _github_request(
    method: str,
    url: str,
    token: str,
    *,
    json_body: Optional[Mapping[str, Any]] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> httpx.Response:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "Automatos-Native-GitHub/1.0",
    }
    req_kwargs: Dict[str, Any] = {"headers": headers}
    if json_body is not None:
        req_kwargs["json"] = dict(json_body)
    if transport is not None:
        async with httpx.AsyncClient(
            transport=transport,
            timeout=REQUEST_TIMEOUT_SECONDS,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            return await client.request(method, url, **req_kwargs)

    target = await web_access.resolve_outbound_async(url, purpose="partner", enforce_switch=False)
    if not target.ok:
        raise GitHubAppError(f"GitHub API host refused by outbound policy: {target.reason}")
    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        req = web_access.build_pinned_request(client, method, url, target, **req_kwargs)
        return await client.send(req)


async def list_installation_repos(
    db: Any,
    credential: Any,
    fields: Mapping[str, Any],
    *,
    workspace_id: Any,
    page: int = 1,
    per_page: int = 30,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> List[Dict[str, Any]]:
    """List repositories accessible to the workspace's GitHub App installation."""
    base = normalize_api_base_url(fields.get("api_base_url"))
    minted = await mint_installation_token(
        app_id=str(fields["app_id"]),
        private_key_pem=str(fields["private_key_pem"]),
        installation_id=str(fields["installation_id"]),
        api_base_url=base,
        permissions={"metadata": "read"},
        allow_installation_wide=True,
        transport=transport,
        db=db,
        credential=credential,
        workspace_id=workspace_id,
    )
    url = f"{base}/installation/repositories?page={int(page)}&per_page={int(per_page)}"
    resp = await _github_request("GET", url, minted.token, transport=transport)
    if not 200 <= resp.status_code < 300:
        raise GitHubAppError(f"GitHub installation repositories request failed (HTTP {resp.status_code}).")
    data = resp.json()
    raw_repos = data.get("repositories") if isinstance(data, Mapping) else []
    return [
        {
            "name": r.get("name", ""),
            "full_name": r.get("full_name", ""),
            "url": r.get("clone_url") or r.get("html_url", ""),
            "description": r.get("description") or "",
            "default_branch": r.get("default_branch", "main"),
            "private": r.get("private", False),
            "language": r.get("language"),
            "updated_at": r.get("updated_at"),
        }
        for r in (raw_repos or ())
        if isinstance(r, Mapping)
    ]


def _repo_from_clone_url(repo_url: str, *, expected_host: Optional[str] = None) -> Optional[str]:
    parsed = urlparse(repo_url or "")
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return None
    if expected_host and parsed.hostname.lower() != expected_host.lower():
        return None
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        return None
    repo_name = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
    return f"{parts[0]}/{repo_name}"


async def mint_read_only_clone_token(
    db: Any,
    credential: Any,
    fields: Mapping[str, Any],
    *,
    repo_url: str,
    workspace_id: Any,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Optional[str]:
    """Mint a single-repo ``contents: read`` installation token for HTTPS cloning on the exact host."""
    host = expected_git_host(fields.get("api_base_url"))
    repo = _repo_from_clone_url(repo_url, expected_host=host)
    if not repo:
        return None
    minted = await mint_installation_token(
        app_id=str(fields["app_id"]),
        private_key_pem=str(fields["private_key_pem"]),
        installation_id=str(fields["installation_id"]),
        api_base_url=fields.get("api_base_url"),
        repository=repo,
        permissions={"contents": "read"},
        allowed_repositories=fields.get("allowed_repositories"),
        transport=transport,
        db=db,
        credential=credential,
        workspace_id=workspace_id,
    )
    return minted.token


def inject_clone_token(repo_url: str, token: str, *, allowed_host: str) -> str:
    """Inject an HTTPS clone token ONLY when ``repo_url``'s exact hostname equals ``allowed_host``."""
    parsed = urlparse(repo_url or "")
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return repo_url
    if parsed.hostname.lower() != allowed_host.lower() or parsed.username or parsed.password:
        return repo_url
    port_part = f":{parsed.port}" if parsed.port else ""
    query_part = f"?{parsed.query}" if parsed.query else ""
    return f"https://x-access-token:{token}@{parsed.hostname}{port_part}{parsed.path}{query_part}"


class NativeGitHubExecutor:
    """Drop-in async executor for ``ticket_pr_merge`` backed by Plane 1 ``github_app``."""

    def __init__(
        self,
        db: Any,
        credential: Any,
        fields: Mapping[str, Any],
        *,
        merge_action: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.db = db
        self.credential = credential
        self.fields = dict(fields)
        self._merge_action = merge_action
        self.transport = transport

    async def execute(
        self,
        *,
        action: str,
        params: Mapping[str, Any],
        agent_id: int = 0,
        workspace_id: Any = None,
        app_name: str = "GITHUB",
        skip_validation: bool = True,
    ) -> Dict[str, Any]:
        from core.composio.deny_list import composio_action_denial_async

        denial = await composio_action_denial_async(action)
        if denial is not None:
            return {"success": False, "error": denial}

        owner = str(params.get("owner") or "").strip()
        repo = str(params.get("repo") or "").strip()
        base = normalize_api_base_url(self.fields.get("api_base_url"))
        repo_full = f"{owner}/{repo}" if owner and repo else None

        method, path, perms, body = self._plan_action(action, params, owner, repo)
        if method is None:
            return {"success": False, "error": f"Unsupported native GitHub action '{action}'."}
        try:
            minted = await mint_installation_token(
                app_id=str(self.fields["app_id"]),
                private_key_pem=str(self.fields["private_key_pem"]),
                installation_id=str(self.fields["installation_id"]),
                api_base_url=base,
                repository=repo_full,
                permissions=perms,
                allowed_repositories=self.fields.get("allowed_repositories"),
                transport=self.transport,
                db=self.db,
                credential=self.credential,
                workspace_id=workspace_id,
            )
            resp = await _github_request(method, f"{base}{path}", minted.token, json_body=body, transport=self.transport)
            data = resp.json() if resp.content else {}
            if 200 <= resp.status_code < 300:
                if isinstance(data, list):
                    return {"success": True, "data": {"files": data}}
                return {"success": True, "data": data}
            err = data.get("message") if isinstance(data, Mapping) else f"HTTP {resp.status_code}"
            return {"success": False, "error": str(err or f"HTTP {resp.status_code}")}
        except Exception as exc:  # noqa: BLE001 — returns structured failure to caller
            return {"success": False, "error": str(exc)}

    def _plan_action(
        self, action: str, params: Mapping[str, Any], owner: str, repo: str
    ) -> Tuple[Optional[str], str, Dict[str, str], Optional[Dict[str, Any]]]:
        if action == "GITHUB_GET_A_REPOSITORY":
            return "GET", f"/repos/{owner}/{repo}", {"metadata": "read"}, None
        if action == "GITHUB_GET_A_PULL_REQUEST":
            num = int(params["pull_number"])
            return "GET", f"/repos/{owner}/{repo}/pulls/{num}", {"pull_requests": "read"}, None
        if action == "GITHUB_LIST_PULL_REQUEST_FILES":
            num = max(1, int(params["pull_number"]))
            per_page = max(1, min(int(params.get("per_page") or 100), 100))
            page = max(1, int(params.get("page") or 1))
            return "GET", f"/repos/{owner}/{repo}/pulls/{num}/files?per_page={per_page}&page={page}", {"pull_requests": "read"}, None
        if action == "GITHUB_LIST_COMMITS_ON_A_PULL_REQUEST":
            num = max(1, int(params["pull_number"]))
            per_page = max(1, min(int(params.get("per_page") or 100), 100))
            page = max(1, int(params.get("page") or 1))
            return "GET", f"/repos/{owner}/{repo}/pulls/{num}/commits?per_page={per_page}&page={page}", {"pull_requests": "read"}, None
        if action == "GITHUB_LIST_CHECK_RUNS_FOR_A_REF":
            ref = str(params["ref"])
            per_page = int(params.get("per_page") or 100)
            return "GET", f"/repos/{owner}/{repo}/commits/{ref}/check-runs?per_page={per_page}", {"checks": "read"}, None
        if action in _READS:  # PRD-320 US-405: the workflow files of a workspace's repository
            path, named = _READS[action]
            return "GET", f"/repos/{owner}/{repo}/{path.format(quote(str(params[named]), safe='/'))}", {"contents": "read"}, None
        if self._merge_action and action == self._merge_action:
            num = int(params["pull_number"])
            body = {
                k: params[k]
                for k in ("sha", "merge_method", "commit_title", "commit_message")
                if params.get(k) is not None
            }
            return "PUT", f"/repos/{owner}/{repo}/pulls/{num}/merge", {"pull_requests": "write", "contents": "write"}, body
        return None, "", {}, None
