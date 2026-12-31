"""Native Plane 1 GitHub App helpers for workspace GitHub browsing, cloning, and PR readiness/merge.

Used by ``api/workspace_github.py`` and ``services/ticket_pr_merge.py`` so GitHub works with zero
Composio dependency when the workspace has an active ``github_app`` credential (PRD-295 S2.3).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import quote, urlencode, urlparse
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
_ATTESTATION_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_GRAPHQL_NODE_ID_RE = re.compile(r"^[A-Za-z0-9_=-]{4,128}$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_REVIEW_EVENTS = frozenset({"COMMENT", "APPROVE", "REQUEST_CHANGES"})
_REVIEW_SIDES = frozenset({"RIGHT", "LEFT"})
_MAX_REVIEW_COMMENTS = 25
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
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


def graphql_api_url(api_base_url: Optional[str]) -> str:
    """Return the GitHub / GHES GraphQL endpoint URL matching ``api_base_url``."""
    base = normalize_api_base_url(api_base_url)
    if base.endswith("/api/v3"):
        return f"{base[:-len('/api/v3')]}/api/graphql"
    return f"{base}/graphql"


_MARK_PR_READY_MUTATION = (
    "mutation MarkPullRequestReadyForReview($id: ID!) { "
    "markPullRequestReadyForReview(input: {pullRequestId: $id}) { "
    "pullRequest { id isDraft } } }"
)
_LIST_PR_THREADS_BY_PR_QUERY = (
    "query ListPrReviewThreads($owner: String!, $repo: String!, $number: Int!, $first: Int!, $after: String) { "
    "viewer { login __typename } "
    "repository(owner: $owner, name: $repo) { "
    "pullRequest(number: $number) { "
    "reviewThreads(first: $first, after: $after) { "
    "pageInfo { hasNextPage endCursor } "
    "nodes { id isResolved path line comments(first: 1) { nodes { author { login __typename } body } } } } } } }"
)
_LIST_PR_THREADS_BY_NODE_QUERY = (
    "query ListPrReviewThreadsByNode($id: ID!, $first: Int!, $after: String) { "
    "viewer { login __typename } "
    "node(id: $id) { ... on PullRequest { "
    "reviewThreads(first: $first, after: $after) { "
    "pageInfo { hasNextPage endCursor } "
    "nodes { id isResolved path line comments(first: 1) { nodes { author { login __typename } body } } } } } } }"
)
_RESOLVE_PR_THREAD_MUTATION = (
    "mutation ResolveReviewThread($threadId: ID!) { "
    "resolveReviewThread(input: {threadId: $threadId}) { "
    "thread { id isResolved } } }"
)


def github_app_credential(db: Any, workspace_id: Any) -> Optional[Any]:
    """The workspace's active ``github_app`` credential row, still sealed, or None. Reads no secret."""
    if db is None or workspace_id is None:
        return None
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
    return None if row is None or str(getattr(row, "test_status", "") or "").lower() == "expired" else row


def find_workspace_github_app(db: Any, workspace_id: Any) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Return ``(credential, decrypted_fields)`` for the workspace's active ``github_app``, or None."""
    row = github_app_credential(db, workspace_id)
    if row is None:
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

        try:
            method, path, perms, body = self._plan_action(action, params, owner, repo)
            if method is None:
                return {"success": False, "error": f"Unsupported native GitHub action '{action}'."}
            is_graphql = path == "/graphql"
            target_url = graphql_api_url(base) if is_graphql else f"{base}{path}"
            is_org_create = action == "GITHUB_CREATE_AN_ORGANIZATION_REPOSITORY"
            minted = await mint_installation_token(
                app_id=str(self.fields["app_id"]),
                private_key_pem=str(self.fields["private_key_pem"]),
                installation_id=str(self.fields["installation_id"]),
                api_base_url=base,
                repository=None if is_org_create else repo_full,
                permissions=perms,
                allow_installation_wide=is_org_create,
                allowed_repositories=None if is_org_create else self.fields.get("allowed_repositories"),
                transport=self.transport,
                db=self.db,
                credential=self.credential,
                workspace_id=workspace_id,
            )
            resp = await _github_request(method, target_url, minted.token, json_body=body, transport=self.transport)
            data = resp.json() if resp.content else {}
            return self._format_response(resp.status_code, data, is_graphql=is_graphql)
        except Exception as exc:  # noqa: BLE001 — returns structured failure to caller
            return {"success": False, "error": str(exc)}

    @staticmethod
    def _format_graphql_response(data: Any) -> Dict[str, Any]:
        if not isinstance(data, Mapping):
            return {"success": False, "error": "GitHub GraphQL response was unreadable."}
        errors = data.get("errors")
        if isinstance(errors, list) and errors:
            first = errors[0]
            msg = first.get("message") if isinstance(first, Mapping) else str(first)
            return {"success": False, "error": str(msg or "GitHub GraphQL error.")}
        payload = data.get("data")
        if not isinstance(payload, Mapping):
            return {"success": False, "error": "GitHub GraphQL response missing 'data' object."}
        return {"success": True, "data": payload}

    @classmethod
    def _format_response(cls, status_code: int, data: Any, *, is_graphql: bool) -> Dict[str, Any]:
        if 200 <= status_code < 300:
            if is_graphql:
                return cls._format_graphql_response(data)
            if isinstance(data, list):
                return {"success": True, "data": {"items": data, "files": data}}
            return {"success": True, "data": data}
        err = data.get("message") if isinstance(data, Mapping) else f"HTTP {status_code}"
        detail = ""
        if isinstance(data, Mapping) and isinstance(data.get("errors"), list) and data["errors"]:
            parts = []
            for item in data["errors"][:3]:
                if isinstance(item, Mapping):
                    parts.append(str(item.get("message") or item.get("code") or item))
                else:
                    parts.append(str(item))
            detail = ": " + "; ".join(p for p in parts if p)
        return {"success": False, "error": f"{err or f'HTTP {status_code}'}{detail}"[:300], "status_code": status_code}

    def _plan_action(
        self, action: str, params: Mapping[str, Any], owner: str, repo: str
    ) -> Tuple[Optional[str], str, Dict[str, str], Optional[Dict[str, Any]]]:
        if action == "GITHUB_GET_A_REPOSITORY":
            return "GET", f"/repos/{owner}/{repo}", {"metadata": "read"}, None
        if action == "GITHUB_GET_A_PULL_REQUEST":
            num = int(params["pull_number"])
            return "GET", f"/repos/{owner}/{repo}/pulls/{num}", {"pull_requests": "read"}, None
        if action in ("GITHUB_LIST_PULL_REQUEST_FILES", "GITHUB_LIST_COMMITS_ON_A_PULL_REQUEST"):
            num = max(1, int(params["pull_number"]))
            per_page = max(1, min(int(params.get("per_page") or 100), 100))
            page = max(1, int(params.get("page") or 1))
            suffix = "files" if action == "GITHUB_LIST_PULL_REQUEST_FILES" else "commits"
            return "GET", f"/repos/{owner}/{repo}/pulls/{num}/{suffix}?per_page={per_page}&page={page}", {"pull_requests": "read"}, None
        if action == "GITHUB_LIST_CHECK_RUNS_FOR_A_REF":
            ref = str(params["ref"])
            per_page = int(params.get("per_page") or 100)
            return "GET", f"/repos/{owner}/{repo}/commits/{ref}/check-runs?per_page={per_page}", {"checks": "read"}, None
        if action == "GITHUB_LIST_ARTIFACT_ATTESTATIONS":
            digest = str(params.get("subject_digest") or "").strip().lower()
            if not _ATTESTATION_DIGEST_RE.match(digest):
                raise GitHubAppError("subject_digest must match sha256:<64-lowercase-hex>.")
            return "GET", f"/repos/{owner}/{repo}/attestations/{digest}?per_page=100", {"attestations": "read"}, None
        if action in _READS:  # PRD-320 US-405: the workflow files of a workspace's repository
            path, named = _READS[action]
            return "GET", f"/repos/{owner}/{repo}/{path.format(quote(str(params[named]), safe='/'))}", {"contents": "read"}, None
        return self._plan_write_or_pr_action(action, params, owner, repo)

    @staticmethod
    def _plan_list_prs(params: Mapping[str, Any], owner: str, repo: str) -> Tuple[str, str, Dict[str, str], None]:
        query_parts: Dict[str, Any] = {
            "state": str(params.get("state") or "open"),
            "per_page": max(1, min(int(params.get("per_page") or 30), 100)),
        }
        for key in ("head", "base"):
            if params.get(key):
                query_parts[key] = str(params[key])
        if params.get("page"):
            query_parts["page"] = max(1, int(params["page"]))
        return "GET", f"/repos/{owner}/{repo}/pulls?{urlencode(query_parts)}", {"pull_requests": "read"}, None

    @staticmethod
    def _plan_create_or_update_pr(
        action: str, params: Mapping[str, Any], owner: str, repo: str,
    ) -> Tuple[str, str, Dict[str, str], Dict[str, Any]]:
        if action == "GITHUB_CREATE_A_PULL_REQUEST":
            body: Dict[str, Any] = {
                "title": str(params["title"]),
                "head": str(params["head"]),
                "base": str(params["base"]),
                "draft": bool(params.get("draft", False)),
            }
            if params.get("body") is not None:
                body["body"] = str(params["body"])
            return "POST", f"/repos/{owner}/{repo}/pulls", {"pull_requests": "write", "contents": "read"}, body
        num = int(params["pull_number"])
        body = {k: params[k] for k in ("title", "body", "state") if params.get(k) is not None}
        return "PATCH", f"/repos/{owner}/{repo}/pulls/{num}", {"pull_requests": "write"}, body

    @staticmethod
    def _plan_content_or_repo_action(
        action: str, params: Mapping[str, Any], owner: str, repo: str,
    ) -> Tuple[Optional[str], str, Dict[str, str], Optional[Dict[str, Any]]]:
        if action == "GITHUB_GET_REPOSITORY_CONTENT":
            raw_path = quote(str(params.get("path") or "").lstrip("/"), safe="/")
            ref = str(params.get("ref") or "").strip()
            suffix = f"?{urlencode({'ref': ref})}" if ref else ""
            return "GET", f"/repos/{owner}/{repo}/contents/{raw_path}{suffix}", {"contents": "read"}, None
        if action == "GITHUB_CREATE_A_REFERENCE":
            body = {"ref": str(params["ref"]), "sha": str(params["sha"])}
            return "POST", f"/repos/{owner}/{repo}/git/refs", {"contents": "write"}, body
        if action == "GITHUB_CREATE_OR_UPDATE_FILE_CONTENTS":
            raw_path = quote(str(params["path"]).lstrip("/"), safe="/")
            body = {
                "message": str(params["message"]),
                "content": str(params["content"]),
                "branch": str(params["branch"]),
            }
            if params.get("sha"):
                body["sha"] = str(params["sha"])
            return "PUT", f"/repos/{owner}/{repo}/contents/{raw_path}", {"contents": "write"}, body
        if action == "GITHUB_CREATE_AN_ORGANIZATION_REPOSITORY":
            org = quote(str(params.get("org") or "").strip(), safe="")
            if not org:
                raise GitHubAppError("org is required to create an organization repository.")
            body = {
                "name": str(params["name"]),
                "private": True,
                "auto_init": bool(params.get("auto_init", True)),
            }
            if params.get("description"):
                body["description"] = str(params["description"])[:300]
            return "POST", f"/orgs/{org}/repos", {"administration": "write"}, body
        return None, "", {}, None

    @staticmethod
    def _validate_positive_int(raw: Any, field: str, *, max_val: Optional[int] = None) -> int:
        if isinstance(raw, bool):
            raise GitHubAppError(f"{field} must be a positive integer.")
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise GitHubAppError(f"{field} must be a positive integer.") from exc
        if value < 1:
            raise GitHubAppError(f"{field} must be a positive integer.")
        if max_val is not None:
            return min(value, max_val)
        return value

    @staticmethod
    def _validate_review_owner_repo(owner: str, repo: str) -> Tuple[str, str]:
        from services.git_proxy.grants import GitGrantError, validate_repo_slug

        try:
            clean = validate_repo_slug(f"{owner}/{repo}")
        except GitGrantError as exc:
            raise GitHubAppError(str(exc)) from exc
        clean_owner, clean_repo = clean.split("/", 1)
        return clean_owner, clean_repo

    @staticmethod
    def _validate_review_comments(raw_comments: Any) -> List[Dict[str, Any]]:
        if raw_comments is None:
            return []
        if not isinstance(raw_comments, list):
            raise GitHubAppError("Review comments must be a list.")
        if len(raw_comments) > _MAX_REVIEW_COMMENTS:
            raise GitHubAppError(f"Review comments exceed maximum of {_MAX_REVIEW_COMMENTS}.")
        validated: List[Dict[str, Any]] = []
        for item in raw_comments:
            if not isinstance(item, Mapping):
                raise GitHubAppError("Each review comment must be an object.")
            path = str(item.get("path") or "").strip()
            if not path or _CTRL_RE.search(path) or path.startswith("/") or ".." in path.split("/"):
                raise GitHubAppError(f"Invalid review comment path '{path}'.")
            raw_line = item.get("line")
            if isinstance(raw_line, bool) or not isinstance(raw_line, int) or raw_line < 1:
                raise GitHubAppError(f"Review comment line must be a positive integer for '{path}'.")
            side = str(item.get("side") or "RIGHT").strip().upper()
            if side not in _REVIEW_SIDES:
                raise GitHubAppError(f"Review comment side '{side}' must be RIGHT or LEFT.")
            body_text = str(item.get("body") or "").strip()
            if not body_text:
                raise GitHubAppError(f"Review comment body cannot be empty for '{path}:{raw_line}'.")
            validated.append({"path": path, "line": raw_line, "side": side, "body": body_text})
        return validated

    @classmethod
    def _plan_create_pr_review(
        cls, params: Mapping[str, Any], owner: str, repo: str,
    ) -> Tuple[str, str, Dict[str, str], Dict[str, Any]]:
        clean_owner, clean_repo = cls._validate_review_owner_repo(owner, repo)
        num = cls._validate_positive_int(params.get("pull_number"), "pull_number")
        event = str(params.get("event") or "COMMENT").strip().upper()
        if event not in _REVIEW_EVENTS:
            raise GitHubAppError(f"Review event '{event}' must be COMMENT, APPROVE, or REQUEST_CHANGES.")
        body: Dict[str, Any] = {"event": event}
        if params.get("commit_id") is not None:
            commit_id = str(params["commit_id"]).strip()
            if not _SHA_RE.match(commit_id):
                raise GitHubAppError("commit_id must be a 40-character hex SHA.")
            body["commit_id"] = commit_id
        if params.get("body") is not None:
            body["body"] = str(params["body"])
        comments = cls._validate_review_comments(params.get("comments"))
        if comments:
            body["comments"] = comments
        return "POST", f"/repos/{clean_owner}/{clean_repo}/pulls/{num}/reviews", {"pull_requests": "write"}, body

    @classmethod
    def _plan_list_pr_threads(
        cls, params: Mapping[str, Any], owner: str, repo: str,
    ) -> Tuple[str, str, Dict[str, str], Dict[str, Any]]:
        first = cls._validate_positive_int(params.get("first") if params.get("first") is not None else 50, "first", max_val=100)
        after = str(params["after"]).strip() if params.get("after") else None
        pr_id = str(params.get("pull_request_id") or "").strip()
        if pr_id:
            if not _GRAPHQL_NODE_ID_RE.match(pr_id):
                raise GitHubAppError("Invalid pull_request_id for listing PR review threads.")
            variables: Dict[str, Any] = {"id": pr_id, "first": first, "after": after}
            return "POST", "/graphql", {"pull_requests": "read"}, {
                "query": _LIST_PR_THREADS_BY_NODE_QUERY,
                "variables": variables,
            }
        clean_owner, clean_repo = cls._validate_review_owner_repo(owner, repo)
        num = cls._validate_positive_int(params.get("pull_number"), "pull_number")
        variables = {"owner": clean_owner, "repo": clean_repo, "number": num, "first": first, "after": after}
        return "POST", "/graphql", {"pull_requests": "read"}, {
            "query": _LIST_PR_THREADS_BY_PR_QUERY,
            "variables": variables,
        }

    @staticmethod
    def _plan_resolve_pr_thread(params: Mapping[str, Any]) -> Tuple[str, str, Dict[str, str], Dict[str, Any]]:
        thread_id = str(params.get("thread_id") or "").strip()
        if not _GRAPHQL_NODE_ID_RE.match(thread_id):
            raise GitHubAppError("thread_id must be a valid GitHub GraphQL node ID.")
        # GitHub GraphQL resolveReviewThread requires BOTH pull_requests:write and contents:write on App tokens.
        return "POST", "/graphql", {"pull_requests": "write", "contents": "write"}, {
            "query": _RESOLVE_PR_THREAD_MUTATION,
            "variables": {"threadId": thread_id},
        }

    @classmethod
    def _plan_review_or_thread_action(
        cls, action: str, params: Mapping[str, Any], owner: str, repo: str,
    ) -> Tuple[Optional[str], str, Dict[str, str], Optional[Dict[str, Any]]]:
        if action == "GITHUB_LIST_PR_REVIEWS":
            clean_owner, clean_repo = cls._validate_review_owner_repo(owner, repo)
            num = cls._validate_positive_int(params.get("pull_number"), "pull_number")
            per_page = cls._validate_positive_int(
                params.get("per_page") if params.get("per_page") is not None else 50, "per_page", max_val=100,
            )
            page = cls._validate_positive_int(
                params.get("page") if params.get("page") is not None else 1, "page",
            )
            return "GET", f"/repos/{clean_owner}/{clean_repo}/pulls/{num}/reviews?per_page={per_page}&page={page}", {"pull_requests": "read"}, None
        if action == "GITHUB_CREATE_PR_REVIEW":
            return cls._plan_create_pr_review(params, owner, repo)
        if action == "GITHUB_LIST_PR_REVIEW_THREADS":
            return cls._plan_list_pr_threads(params, owner, repo)
        if action == "GITHUB_RESOLVE_PR_REVIEW_THREAD":
            return cls._plan_resolve_pr_thread(params)
        return None, "", {}, None

    def _plan_write_or_pr_action(
        self, action: str, params: Mapping[str, Any], owner: str, repo: str
    ) -> Tuple[Optional[str], str, Dict[str, str], Optional[Dict[str, Any]]]:
        planned = self._plan_content_or_repo_action(action, params, owner, repo)
        if planned[0] is not None:
            return planned
        if action == "GITHUB_LIST_PULL_REQUESTS":
            return self._plan_list_prs(params, owner, repo)
        if action in ("GITHUB_CREATE_A_PULL_REQUEST", "GITHUB_UPDATE_A_PULL_REQUEST"):
            return self._plan_create_or_update_pr(action, params, owner, repo)
        review_planned = self._plan_review_or_thread_action(action, params, owner, repo)
        if review_planned[0] is not None:
            return review_planned
        if action == "GITHUB_MARK_PR_READY_FOR_REVIEW":
            pr_id = str(params.get("pull_request_id") or params.get("node_id") or "").strip()
            if not pr_id:
                raise GitHubAppError("pull_request_id is required to mark a pull request ready for review.")
            return "POST", "/graphql", {"pull_requests": "write"}, {
                "query": _MARK_PR_READY_MUTATION,
                "variables": {"id": pr_id},
            }
        if action == "GITHUB_CREATE_ISSUE_COMMENT":
            is_pr = params.get("pull_number") is not None or bool(params.get("is_pull_request"))
            num = int(params["pull_number"] if params.get("pull_number") is not None else params["issue_number"])
            perms = {"pull_requests": "write"} if is_pr else {"issues": "write"}
            return "POST", f"/repos/{owner}/{repo}/issues/{num}/comments", perms, {"body": str(params["body"])}
        if self._merge_action and action == self._merge_action:
            num = int(params["pull_number"])
            body = {
                k: params[k]
                for k in ("sha", "merge_method", "commit_title", "commit_message")
                if params.get(k) is not None
            }
            return "PUT", f"/repos/{owner}/{repo}/pulls/{num}/merge", {"pull_requests": "write", "contents": "write"}, body
        return None, "", {}, None
