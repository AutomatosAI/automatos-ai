"""In-core GitHub App authentication driver (PRD-295 Wave 1 · S1.1).

Mints short-lived, single-repository, minimal-permission GitHub App installation tokens over
DNS-pinned HTTPS (``web_access.resolve_outbound_async(url, purpose="partner")``):
- Supports both ``https://api.github.com`` and custom GitHub Enterprise Server ``api_base_url``
- Requires an explicit non-empty ``permissions`` map and single ``repository`` (unless
  ``allow_installation_wide=True`` with ``permissions={"metadata": "read"}`` for discovery only)
- Refuses ``workflows`` permission unconditionally (and revokes any token GitHub grants with it)
- Enforces ``allowed_repositories`` unconditionally
- Caches minted tokens for at most 45 minutes (2700s), isolated by tenant + credential + key fingerprint
- Writes a fail-closed ``credential_audit_logs`` row before returning a token
- Transitions the credential to ``expired`` (PRD-286 ``notify_expired``) on 401/403/404 revocation,
  and takes the mark off when GitHub next grants a token
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

import httpx
import jwt

from core.credentials.drivers.audit import (
    DriverAuditError,
    clear_credential_expired,
    mark_credential_expired,
    record_driver_audit,
)
from core.security import web_access

logger = logging.getLogger(__name__)

DEFAULT_API_BASE_URL = "https://api.github.com"
MAX_CACHE_TTL_SECONDS = 45 * 60  # 45 minutes hard cap (GitHub installation tokens last 60 min)
MAX_JWT_TTL_SECONDS = 540  # iat is now-60, so exp-iat stays <= 600s per GitHub spec
EXPIRY_SAFETY_MARGIN_SECONDS = 120
REQUEST_TIMEOUT_SECONDS = 15.0
FORBIDDEN_PERMISSIONS = frozenset({"workflows"})
REVOCATION_STATUS_CODES = frozenset({401, 403, 404})
ACCEPTED_AGAIN_MESSAGE = "GitHub accepts this app again."


class GitHubAppError(RuntimeError):
    """Base error for GitHub App authentication failures."""


class GitHubAppRevokedError(GitHubAppError):
    """Raised when the GitHub App installation is revoked, suspended, or missing."""


class GitHubAppAuditError(GitHubAppError):
    """Raised when fail-closed audit logging fails and the token is withheld."""


@dataclass(frozen=True)
class MintedGitHubToken:
    """Short-lived GitHub App installation access token."""

    token: str
    expires_at: float
    repositories: Tuple[str, ...]
    permissions: Dict[str, str]
    api_base_url: str
    cached: bool = False


_TOKEN_CACHE: Dict[Tuple[Any, ...], MintedGitHubToken] = {}


def clear_token_cache() -> None:
    """Clear the in-process GitHub installation token cache (for tests)."""
    _TOKEN_CACHE.clear()


def normalize_api_base_url(api_base_url: Optional[str]) -> str:
    """Validate and normalize a GitHub / GHES API base URL (HTTPS required, no query/fragment)."""
    raw = (api_base_url or DEFAULT_API_BASE_URL).strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise GitHubAppError("GitHub App api_base_url must be a valid https:// URL.")
    if parsed.username or parsed.password:
        raise GitHubAppError("GitHub App api_base_url must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise GitHubAppError("GitHub App api_base_url must not contain query parameters or fragments.")
    return raw


def build_app_jwt(app_id: str, private_key_pem: str, *, ttl_seconds: int = MAX_JWT_TTL_SECONDS) -> str:
    """Build an RS256 GitHub App JWT (valid up to 10 minutes total including 60s clock skew)."""
    cleaned_id = str(app_id or "").strip()
    cleaned_pem = str(private_key_pem or "").strip()
    if not cleaned_id or not cleaned_pem:
        raise GitHubAppError("GitHub App app_id and private_key_pem are required.")
    ttl = max(60, min(int(ttl_seconds), MAX_JWT_TTL_SECONDS))
    now = int(time.time())
    payload = {"iat": now - 60, "exp": now + ttl, "iss": cleaned_id}
    try:
        token = jwt.encode(payload, cleaned_pem, algorithm="RS256")
    except Exception as exc:  # noqa: BLE001 — PyJWT raises varied crypto errors on bad PEM
        raise GitHubAppError("Failed to sign GitHub App JWT; verify private_key_pem.") from exc
    return token if isinstance(token, str) else token.decode("utf-8")


def _validate_permissions(permissions: Optional[Mapping[str, str]]) -> Dict[str, str]:
    if not permissions:
        raise GitHubAppError("GitHub App permissions must be an explicit non-empty map.")
    cleaned: Dict[str, str] = {}
    for key, val in permissions.items():
        k = str(key).strip().lower()
        v = str(val).strip().lower()
        if k in FORBIDDEN_PERMISSIONS:
            raise GitHubAppError(f"Refusing to mint GitHub App token with forbidden '{k}' permission.")
        if v not in ("read", "write"):
            raise GitHubAppError(f"Invalid GitHub App permission level '{v}' for '{k}'.")
        cleaned[k] = v
    return cleaned


def _normalize_repositories(
    repository: Optional[str],
    repositories: Optional[Sequence[str]],
    allowed_repositories: Optional[str],
    validated_perms: Mapping[str, str],
    *,
    allow_installation_wide: bool = False,
) -> Tuple[str, ...]:
    requested: list[str] = []
    if repository:
        requested.append(repository.strip())
    if repositories:
        requested.extend(str(r).strip() for r in repositories if str(r).strip())
    if not requested:
        if (
            allow_installation_wide
            and dict(validated_perms) in ({"metadata": "read"}, {"administration": "write"})
            and not allowed_repositories
        ):
            return ()
        raise GitHubAppError(
            "GitHub App tokens must be scoped to a specific repository "
            "(installation-wide tokens are permitted only for metadata:read discovery or administration:write org repo creation)."
        )
    if allowed_repositories:
        allowed_set = {item.strip().lower() for item in allowed_repositories.split(",") if item.strip()}
        for repo in requested:
            short = repo.split("/", 1)[-1].lower()
            if repo.lower() not in allowed_set and short not in allowed_set:
                raise GitHubAppError(f"Repository '{repo}' is not in this credential's allowed_repositories.")
    short_names = [r.split("/", 1)[-1] for r in requested]
    return tuple(dict.fromkeys(short_names))


def _parse_github_expiry(raw_expires_at: Optional[str], now: float) -> float:
    max_expiry = now + MAX_CACHE_TTL_SECONDS
    if not raw_expires_at:
        return max_expiry
    try:
        parsed = datetime.fromisoformat(str(raw_expires_at).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return min(parsed.timestamp() - EXPIRY_SAFETY_MARGIN_SECONDS, max_expiry)
    except ValueError:
        return max_expiry


def _audit_mint(
    db: Any,
    credential: Any,
    *,
    user_id: Optional[str],
    success: bool,
    error_message: Optional[str],
    metadata: Dict[str, Any],
) -> None:
    if db is None or credential is None:
        return
    try:
        record_driver_audit(
            db,
            credential_id=credential.id,
            action="mint_github_app_token",
            success=success,
            user_id=user_id,
            error_message=error_message,
            metadata=metadata,
        )
    except DriverAuditError as exc:
        raise GitHubAppAuditError(str(exc)) from exc


async def _send_github_request(
    method: str,
    url: str,
    headers: Dict[str, str],
    body: Optional[Dict[str, Any]],
    transport: Optional[httpx.AsyncBaseTransport],
) -> httpx.Response:
    if transport is not None:
        async with httpx.AsyncClient(
            transport=transport,
            timeout=REQUEST_TIMEOUT_SECONDS,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            return await client.request(method, url, headers=headers, json=body)

    target = await web_access.resolve_outbound_async(url, purpose="partner", enforce_switch=False)
    if not target.ok:
        raise GitHubAppError(f"GitHub API host refused by outbound policy: {target.reason}")
    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        req = web_access.build_pinned_request(client, method, url, target, headers=headers, json=body)
        return await client.send(req)


async def _revoke_token_best_effort(
    base: str, token: str, transport: Optional[httpx.AsyncBaseTransport],
) -> None:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "Automatos-Connector/1.0",
    }
    try:
        await _send_github_request("DELETE", f"{base}/installation/token", headers, None, transport)
    except Exception as exc:  # noqa: BLE001 — best-effort revocation before raising refusal
        logger.warning("Failed best-effort revocation of unexpected workflows token: %s", type(exc).__name__)


def _build_cache_key(
    *,
    workspace_id: Any,
    credential: Any,
    app_id: str,
    private_key_pem: str,
    base: str,
    inst_id: str,
    repo_names: Tuple[str, ...],
    validated_perms: Mapping[str, str],
) -> Tuple[Any, ...]:
    pem_fp = hashlib.sha256(str(private_key_pem or "").encode("utf-8")).hexdigest()[:16]
    return (
        str(workspace_id or ""),
        getattr(credential, "id", None),
        str(app_id or "").strip(),
        pem_fp,
        base,
        inst_id,
        repo_names,
        tuple(sorted(validated_perms.items())),
    )


def _check_cached_token(
    cache_key: Tuple[Any, ...],
    now: float,
    *,
    db: Any,
    credential: Any,
    user_id: Optional[str],
    base: str,
    repo_names: Tuple[str, ...],
    validated_perms: Dict[str, str],
) -> Optional[MintedGitHubToken]:
    cached = _TOKEN_CACHE.get(cache_key)
    if cached is None or cached.expires_at <= now:
        return None
    audit_meta = {
        "api_base_url": base,
        "repositories": list(repo_names),
        "permissions": validated_perms,
        "cached": True,
    }
    _audit_mint(db, credential, user_id=user_id, success=True, error_message=None, metadata=audit_meta)
    return MintedGitHubToken(
        token=cached.token,
        expires_at=cached.expires_at,
        repositories=cached.repositories,
        permissions=dict(cached.permissions),
        api_base_url=cached.api_base_url,
        cached=True,
    )


async def _handle_mint_response(
    resp: httpx.Response,
    *,
    base: str,
    inst_id: str,
    repo_names: Tuple[str, ...],
    now: float,
    db: Any,
    credential: Any,
    workspace_id: Any,
    user_id: Optional[str],
    transport: Optional[httpx.AsyncBaseTransport],
) -> MintedGitHubToken:
    if resp.status_code in REVOCATION_STATUS_CODES:
        reason = f"GitHub App installation {inst_id} rejected token mint (HTTP {resp.status_code})."
        if db is not None and credential is not None:
            mark_credential_expired(db, credential=credential, workspace_id=workspace_id, app_name="github", reason=reason)
            _audit_mint(db, credential, user_id=user_id, success=False, error_message=reason,
                        metadata={"api_base_url": base, "status_code": resp.status_code})
        raise GitHubAppRevokedError(reason)
    if not 200 <= resp.status_code < 300:
        reason = f"GitHub App token mint failed with HTTP {resp.status_code}."
        _audit_mint(db, credential, user_id=user_id, success=False, error_message=reason,
                    metadata={"api_base_url": base, "status_code": resp.status_code})
        raise GitHubAppError(reason)

    data = resp.json()
    token = data.get("token")
    if not token:
        raise GitHubAppError("GitHub App token response contained no token.")
    granted_perms = {str(k).lower(): str(v).lower() for k, v in (data.get("permissions") or {}).items()}
    if any(k in FORBIDDEN_PERMISSIONS for k in granted_perms):
        await _revoke_token_best_effort(base, token, transport)
        raise GitHubAppError("Refusing GitHub App token that unexpectedly includes forbidden 'workflows' permission.")
    return MintedGitHubToken(
        token=token,
        expires_at=_parse_github_expiry(data.get("expires_at"), now),
        repositories=repo_names,
        permissions=granted_perms,
        api_base_url=base,
        cached=False,
    )


def _app_headers(app_id: str, private_key_pem: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {build_app_jwt(app_id, private_key_pem)}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "Automatos-Connector/1.0",
    }


def _installation_id(raw: Any) -> str:
    inst_id = str(raw or "").strip()
    if not inst_id.isdigit():
        raise GitHubAppError("GitHub App installation_id must be numeric.")
    return inst_id


async def check_installation(
    fields: Mapping[str, Any], *, transport: Optional[httpx.AsyncBaseTransport] = None,
) -> None:
    """Ask GitHub whether it accepts this App and installation. No token is minted; raises when it does not."""
    base = normalize_api_base_url(fields.get("api_base_url"))
    inst_id = _installation_id(fields.get("installation_id"))
    headers = _app_headers(fields.get("app_id"), fields.get("private_key_pem"))
    resp = await _send_github_request("GET", f"{base}/app/installations/{inst_id}", headers, None, transport)
    if resp.status_code in REVOCATION_STATUS_CODES:
        raise GitHubAppRevokedError(f"GitHub does not accept App installation {inst_id} (HTTP {resp.status_code}).")
    if not 200 <= resp.status_code < 300:
        raise GitHubAppError(f"GitHub could not check the App installation (HTTP {resp.status_code}).")
    data = resp.json()
    if not isinstance(data, Mapping) or str(data.get("id")) != inst_id:
        raise GitHubAppError("the answer is not a GitHub App installation; check api_base_url.")
    if data.get("suspended_at"):
        raise GitHubAppRevokedError(f"GitHub App installation {inst_id} is suspended on GitHub.")


def _mint_request_payload(
    app_id: str,
    private_key_pem: str,
    repo_names: Tuple[str, ...],
    validated_perms: Mapping[str, str],
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    headers = _app_headers(app_id, private_key_pem)
    body: Dict[str, Any] = {"permissions": dict(validated_perms)}
    if repo_names:
        body["repositories"] = list(repo_names)
    return headers, body


async def _mint_and_audit(
    *,
    base: str,
    inst_id: str,
    app_id: str,
    private_key_pem: str,
    repo_names: Tuple[str, ...],
    validated_perms: Mapping[str, str],
    now: float,
    db: Any,
    credential: Any,
    workspace_id: Any,
    user_id: Optional[str],
    transport: Optional[httpx.AsyncBaseTransport],
) -> MintedGitHubToken:
    headers, body = _mint_request_payload(app_id, private_key_pem, repo_names, validated_perms)
    resp = await _send_github_request("POST", f"{base}/app/installations/{inst_id}/access_tokens", headers, body, transport)
    minted = await _handle_mint_response(
        resp, base=base, inst_id=inst_id, repo_names=repo_names, now=now,
        db=db, credential=credential, workspace_id=workspace_id, user_id=user_id, transport=transport,
    )
    audit_meta = {"api_base_url": base, "repositories": list(repo_names), "permissions": minted.permissions, "cached": False}
    _audit_mint(db, credential, user_id=user_id, success=True, error_message=None, metadata=audit_meta)
    clear_credential_expired(db, credential=credential, message=ACCEPTED_AGAIN_MESSAGE)
    return minted


async def mint_installation_token(
    *,
    app_id: str,
    private_key_pem: str,
    installation_id: str,
    api_base_url: Optional[str] = None,
    repository: Optional[str] = None,
    repositories: Optional[Sequence[str]] = None,
    permissions: Optional[Mapping[str, str]] = None,
    allowed_repositories: Optional[str] = None,
    allow_installation_wide: bool = False,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    db: Any = None,
    credential: Any = None,
    workspace_id: Any = None,
    user_id: Optional[str] = None,
    use_cache: bool = True,
) -> MintedGitHubToken:
    """Mint (or return cached <=45 min) minimal-permission GitHub App installation token."""
    base = normalize_api_base_url(api_base_url)
    inst_id = _installation_id(installation_id)
    validated_perms = _validate_permissions(permissions)
    repo_names = _normalize_repositories(
        repository, repositories, allowed_repositories, validated_perms,
        allow_installation_wide=allow_installation_wide,
    )
    cache_key = _build_cache_key(
        workspace_id=workspace_id, credential=credential, app_id=app_id,
        private_key_pem=private_key_pem, base=base, inst_id=inst_id,
        repo_names=repo_names, validated_perms=validated_perms,
    )
    now = time.time()
    if use_cache:
        cached = _check_cached_token(
            cache_key, now, db=db, credential=credential, user_id=user_id,
            base=base, repo_names=repo_names, validated_perms=validated_perms,
        )
        if cached is not None:
            return cached
    minted = await _mint_and_audit(
        base=base, inst_id=inst_id, app_id=app_id, private_key_pem=private_key_pem,
        repo_names=repo_names, validated_perms=validated_perms, now=now,
        db=db, credential=credential, workspace_id=workspace_id, user_id=user_id, transport=transport,
    )
    if use_cache:
        _TOKEN_CACHE[cache_key] = minted
    return minted
