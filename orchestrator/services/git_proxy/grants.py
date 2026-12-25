"""Task-bound ``gtok_*`` grant issuance, verification, and revocation (PRD-296 S1.1)."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import quote, urlparse
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from core.models.sandbox_git_grants import SandboxGitGrant

MAX_GRANT_TTL_SECONDS = 3600
DEFAULT_GRANT_TTL_SECONDS = 3600
GRANT_TOKEN_PREFIX = "gtok_"
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_EXACT_BRANCH_RE = re.compile(r"^automatos/task-[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class GitGrantError(ValueError):
    """Raised when a Git grant specification violates security constraints."""


class GitGrantAuthError(PermissionError):
    """Raised when a Git proxy request fails grant authentication or scope checks."""


@dataclass(frozen=True)
class IssuedGitGrant:
    """Returned once when a grant is issued; caller must never log ``token``."""

    grant_id: str
    token: str
    repo: str
    allowed_branch_prefix: str
    allow_write: bool
    allow_delete: bool
    expires_at: datetime
    remote_url: str


def hash_grant_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest persisted in ``sandbox_git_grants``."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def validate_proxy_base_url(url: str) -> str:
    """Require ``https://`` off-loopback; allow ``http://`` only on loopback."""
    cleaned = (url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise GitGrantError("Git proxy base URL must be a valid http(s) URL with a hostname.")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise GitGrantError("Git proxy base URL must not contain credentials, query, or fragment.")
    host = parsed.hostname.lower()
    if parsed.scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise GitGrantError(f"Non-loopback Git proxy URL must use https:// (got http://{host}).")
    return cleaned


def validate_repo_slug(repo: str) -> str:
    """Validate and normalize an exact ``owner/repo`` repository slug."""
    cleaned = (repo or "").strip()
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    if not _REPO_RE.match(cleaned) or ".." in cleaned:
        raise GitGrantError("Repository must be an exact 'owner/name' slug.")
    return cleaned


def validate_task_id(task_id: str) -> str:
    cleaned = str(task_id or "").strip()
    if not _TASK_ID_RE.match(cleaned) or ".." in cleaned:
        raise GitGrantError("task_id must be 1-64 characters of [A-Za-z0-9._-].")
    return cleaned


def validate_branch_prefix(task_id: str, prefix: Optional[str] = None) -> str:
    """Enforce a task-bound, delimiter-terminated branch prefix (PRD-296 D2)."""
    tid = validate_task_id(task_id)
    candidate = (prefix or f"automatos/task-{tid}-").strip()
    if ".." in candidate or any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        raise GitGrantError("allowed_branch_prefix contains forbidden sequences.")
    pattern = re.compile(rf"^automatos/task-{re.escape(tid)}[-/](?:[A-Za-z0-9._/-]*[-/])?$")
    if not pattern.match(candidate) or "//" in candidate:
        raise GitGrantError(
            f"allowed_branch_prefix must start with 'automatos/task-{tid}-' (or '/') and end with '-' or '/'."
        )
    return candidate


def is_exact_branch_scope(branch_spec: Optional[str]) -> bool:
    """Whether ``branch_spec`` locks a grant to one exact branch rather than a delimiter prefix."""
    cleaned = str(branch_spec or "").strip()
    return bool(cleaned) and not cleaned.endswith(("-", "/"))


def validate_exact_branch(branch: str) -> str:
    """Validate an exact single-branch push lock under ``automatos/task-<slug>`` (PRD-321 §4.6 / Rule 3)."""
    cleaned = str(branch or "").strip()
    if (
        not cleaned
        or len(cleaned) > 200
        or ".." in cleaned
        or "//" in cleaned
        or "@{" in cleaned
        or cleaned.endswith(("-", "/", ".", ".lock"))
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
        or not _EXACT_BRANCH_RE.match(cleaned)
    ):
        raise GitGrantError(
            "exact_branch must be a valid single branch under 'automatos/task-<slug>' "
            "without trailing '-', '/', '.', or '.lock'."
        )
    return cleaned


def build_proxy_remote_url(proxy_base_url: str, grant_id: str, repo: str, raw_token: str) -> str:
    """Construct an authenticated Smart-HTTP remote URL carrying only the opaque ``gtok_*``."""
    base = validate_proxy_base_url(proxy_base_url)
    parsed = urlparse(base)
    netloc = parsed.netloc
    encoded_tok = quote(raw_token, safe="")
    path_prefix = parsed.path.rstrip("/")
    return f"{parsed.scheme}://x-access-token:{encoded_tok}@{netloc}{path_prefix}/api/git-proxy/{grant_id}/{repo}.git"


def issue_git_grant(
    db: Session,
    *,
    workspace_id: Any,
    task_id: str,
    credential_id: int,
    repo: str,
    proxy_base_url: str,
    session_id: Optional[str] = None,
    allowed_branch_prefix: Optional[str] = None,
    exact_branch: Optional[str] = None,
    allow_write: bool = True,
    allow_delete: bool = False,
    bound_source_ip: Optional[str] = None,
    ttl_seconds: int = DEFAULT_GRANT_TTL_SECONDS,
) -> IssuedGitGrant:
    """Persist a new hashed ``gtok_*`` grant and return the one-time raw token."""
    base = validate_proxy_base_url(proxy_base_url)
    clean_repo, clean_task = validate_repo_slug(repo), validate_task_id(task_id)
    prefix = (
        validate_exact_branch(exact_branch)
        if exact_branch is not None
        else validate_branch_prefix(clean_task, allowed_branch_prefix)
    )
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=max(60, min(int(ttl_seconds), MAX_GRANT_TTL_SECONDS)))
    raw_token, grant_uuid = f"{GRANT_TOKEN_PREFIX}{secrets.token_urlsafe(32)}", uuid4()
    ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    row = SandboxGitGrant(
        id=grant_uuid, workspace_id=ws_uuid, task_id=clean_task,
        session_id=str(session_id) if session_id else None, credential_id=int(credential_id),
        token_hash=hash_grant_token(raw_token), repo=clean_repo, allowed_branch_prefix=prefix,
        allow_write=bool(allow_write), allow_delete=bool(allow_delete),
        bound_source_ip=(bound_source_ip or "").strip() or None, expires_at=expires_at,
    )
    db.add(row)
    db.commit()
    return IssuedGitGrant(
        grant_id=str(grant_uuid), token=raw_token, repo=clean_repo, allowed_branch_prefix=prefix,
        allow_write=bool(allow_write), allow_delete=bool(allow_delete), expires_at=expires_at,
        remote_url=build_proxy_remote_url(base, str(grant_uuid), clean_repo, raw_token),
    )


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def verify_git_grant(
    db: Session,
    *,
    grant_id: str,
    raw_token: str,
    repo: str,
    require_write: bool = False,
    source_ip: Optional[str] = None,
    now: Optional[datetime] = None,
) -> SandboxGitGrant:
    """Validate an incoming ``gtok_*`` token in constant time against DB grant state."""
    if not raw_token or not raw_token.startswith(GRANT_TOKEN_PREFIX):
        raise GitGrantAuthError("Invalid or missing Git proxy grant token.")
    try:
        gid = UUID(str(grant_id))
    except (TypeError, ValueError) as exc:
        raise GitGrantAuthError("Malformed grant identifier.") from exc
    clean_repo = validate_repo_slug(repo)
    row = db.query(SandboxGitGrant).filter(SandboxGitGrant.id == gid).first()
    if row is None or not hmac.compare_digest(row.token_hash, hash_grant_token(raw_token)):
        raise GitGrantAuthError("Unknown or invalid Git proxy grant.")
    current = _as_utc(now or datetime.now(timezone.utc))
    if row.revoked_at is not None or _as_utc(row.expires_at) <= current:
        raise GitGrantAuthError("Git proxy grant has expired or been revoked.")
    if row.repo.lower() != clean_repo.lower():
        raise GitGrantAuthError("Git proxy grant does not authorize this repository.")
    if require_write and not row.allow_write:
        raise GitGrantAuthError("Git proxy grant is read-only.")
    if row.bound_source_ip and (source_ip or "").strip() != row.bound_source_ip:
        raise GitGrantAuthError("Git proxy grant is bound to a different source IP.")
    return row


def revoke_git_grant(db: Session, grant_id: str) -> bool:
    """Immediately revoke a single grant by ID."""
    try:
        gid = UUID(str(grant_id))
    except (TypeError, ValueError):
        return False
    row = db.query(SandboxGitGrant).filter(SandboxGitGrant.id == gid).first()
    if row is None or row.revoked_at is not None:
        return False
    row.revoked_at = datetime.now(timezone.utc)
    db.commit()
    return True


def revoke_session_grants(db: Session, session_id: str) -> int:
    """Immediately revoke every active Git grant belonging to a sandbox session."""
    if not session_id:
        return 0
    now = datetime.now(timezone.utc)
    rows = (
        db.query(SandboxGitGrant)
        .filter(SandboxGitGrant.session_id == str(session_id), SandboxGitGrant.revoked_at.is_(None))
        .all()
    )
    for row in rows:
        row.revoked_at = now
    if rows:
        db.commit()
    return len(rows)
