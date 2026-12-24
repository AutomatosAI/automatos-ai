"""Wave 1 S1.2 bridge: route ``workspace_git`` clone/push through the Git Branch-Guard Proxy.

When a workspace has an active ``github_app`` credential and ``GIT_PROXY_BASE_URL`` is
configured, ``workspace_git`` issues a short-lived task-bound ``gtok_*`` grant instead of
relying on an on-disk SSH deploy key in ``services/workspace-worker``.
"""

from __future__ import annotations

import logging
import re
import shlex
from typing import Any, Optional, Tuple
from urllib.parse import urlparse

from config import config
from services.git_proxy.grants import GitGrantError, IssuedGitGrant, issue_git_grant, revoke_git_grant

logger = logging.getLogger(__name__)

_HTTPS_GIT_RE = re.compile(r"^https?://([^/\s@]+)/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$")
_SSH_GIT_RE = re.compile(r"^git@([^:\s]+):([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?$")


def extract_repo_slug_from_git_url(url: str, *, allowed_host: str = "github.com") -> Optional[str]:
    """Extract ``owner/repo`` ONLY when the Git URL host matches ``allowed_host``."""
    cleaned = (url or "").strip()
    m = _HTTPS_GIT_RE.match(cleaned) or _SSH_GIT_RE.match(cleaned)
    if not m:
        return None
    host = m.group(1).split(":", 1)[0].lower()
    if host != (allowed_host or "github.com").strip().lower():
        return None
    return m.group(2)


def _find_repo_token_in_args(args: str, *, allowed_host: str = "github.com") -> Tuple[Optional[int], Optional[str], list[str]]:
    try:
        tokens = shlex.split(args or "")
    except ValueError:
        return None, None, []
    for idx, tok in enumerate(tokens):
        slug = extract_repo_slug_from_git_url(tok, allowed_host=allowed_host)
        if slug:
            return idx, slug, tokens
    return None, None, tokens


def _find_workspace_github_app_target(db: Any, workspace_id: Any) -> Tuple[Optional[int], str]:
    """The workspace's GitHub App credential and its git host; no credential when there is none, or when its
    saved API address is not valid: a clone then goes ahead without the proxy."""
    from core.credentials.drivers.github_app import GitHubAppError
    from services.native_github import expected_git_host, find_workspace_github_app

    found = find_workspace_github_app(db, workspace_id)
    if found is None:
        return None, "github.com"
    credential, fields = found
    try:
        return int(credential.id), expected_git_host(fields.get("api_base_url"))
    except GitHubAppError as exc:
        logger.warning("Cloning without the Git proxy: GitHub App credential %s cannot be used: %s", credential.id, exc)
        return None, "github.com"


def derive_task_id_from_context(caller_context: Optional[dict[str, Any]]) -> Optional[str]:
    """Derive a trusted task identifier from server-built ``caller_context``."""
    if not isinstance(caller_context, dict):
        return None
    for key in ("board_task_id", "task_id", "mission_id"):
        val = caller_context.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def maybe_rewrite_workspace_git_clone(
    db: Any,
    *,
    workspace_id: Any,
    task_id: Optional[str],
    args: str,
    proxy_base_url: Optional[str] = None,
) -> Tuple[str, Optional[IssuedGitGrant]]:
    """Rewrite a ``workspace_git clone <url>`` arg list to use a ``gtok_*`` proxy URL.

    Only rewrites URLs whose host matches the workspace's connected GitHub/GHES host so
    clones of public third-party Git hosts (e.g. GitLab/Bitbucket) are never misrouted.
    """
    base = (proxy_base_url if proxy_base_url is not None else getattr(config, "GIT_PROXY_BASE_URL", "") or "").strip()
    if not base:
        return args, None
    cred_id, allowed_host = _find_workspace_github_app_target(db, workspace_id)
    if cred_id is None:
        return args, None
    idx, slug, tokens = _find_repo_token_in_args(args, allowed_host=allowed_host)
    if idx is None or slug is None:
        return args, None
    effective_task = (task_id or "workspace").strip()
    try:
        grant = issue_git_grant(
            db,
            workspace_id=workspace_id,
            task_id=effective_task,
            credential_id=cred_id,
            repo=slug,
            proxy_base_url=base,
            allow_write=True,
        )
    except GitGrantError as exc:
        logger.warning("Skipping Git proxy rewrite for workspace_git clone: %s", exc)
        return args, None
    tokens[idx] = grant.remote_url
    return shlex.join(tokens), grant


def redact_proxy_token(text: str, grant: Optional[IssuedGitGrant]) -> str:
    """Ensure the raw ``gtok_*`` value never leaks in tool output or logs."""
    if not text or grant is None:
        return text
    return text.replace(grant.token, "[gtok_redacted]")


def safe_revoke_grant(db: Any, grant: Optional[IssuedGitGrant]) -> None:
    if grant is None:
        return
    try:
        revoke_git_grant(db, grant.grant_id)
    except Exception as exc:  # noqa: BLE001 — cleanup must not mask git result
        logger.warning("Failed to revoke one-shot Git proxy grant %s: %s", grant.grant_id, type(exc).__name__)


def is_proxy_remote_url(url: str) -> bool:
    parsed = urlparse((url or "").strip())
    return "/api/git-proxy/" in (parsed.path or "")
