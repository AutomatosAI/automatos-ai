"""In-core OAuth 2.0 Authorization Code + S256 PKCE driver (PRD-295 Wave 1 · S1.1).

Security invariants:
- Single-use 10-minute CSRF ``state`` strictly bound to ``(workspace_id, user_id, credential_id)``,
  persisted encrypted in ``system_settings`` when a DB session is supplied (multi-worker safe)
- Exact redirect-URI allowlist (no prefix/substring matches)
- Explicit ``scope_kind`` (``"workspace"`` vs ``"user"``) rejecting cross-user access and takeover
- Non-blocking per-credential ``asyncio.Lock`` + bounded off-loop Postgres advisory lock on refresh
- DNS-pinned HTTPS via ``web_access.resolve_outbound_async(url, purpose="partner")``
- Fail-closed ``credential_audit_logs`` write before returning a token
- ``invalid_grant`` transitions credential to ``expired`` via PRD-286 ``notify_expired``
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import urlencode, urlparse

import httpx
from sqlalchemy import text

from core.credentials.drivers.audit import (
    DriverAuditError,
    mark_credential_expired,
    record_driver_audit,
)
from core.credentials.encryption import get_encryption_service
from core.security import web_access
from core.workspaces.audit_capture import unrecorded

logger = logging.getLogger(__name__)

STATE_TTL_SECONDS = 600  # 10 minutes
REFRESH_SAFETY_WINDOW_SECONDS = 120
REQUEST_TIMEOUT_SECONDS = 15.0
VALID_SCOPE_KINDS = frozenset({"workspace", "user"})
OAUTH_STATE_CATEGORY = "oauth_pkce_state"
OAUTH_STATE_KEY_PREFIX = "oauth_pkce:"
OAUTH_DRIVER_MANAGED_FIELDS = frozenset({"owner_user_id", "access_token", "refresh_token", "expires_at"})
OAUTH_REDACTED_FIELDS = frozenset({"access_token", "refresh_token"})
FIREBASE_OAUTH_PROTECTED_FIELDS = frozenset({
    "owner_user_id",
    "access_token",
    "refresh_token",
    "expires_at",
    "token_url",
    "authorize_url",
    "client_id",
    "client_secret",
    "required_scope",
    "scope_kind",
    "auth_mode",
})


class OAuth2DriverError(RuntimeError):
    """Base error for OAuth 2.0 PKCE driver operations."""


class OAuthStateError(OAuth2DriverError):
    """Raised when CSRF state is missing, expired, replayed, or bound to another principal."""


class OAuthScopeIsolationError(OAuth2DriverError):
    """Raised when a user attempts to access or take over another user's ``scope_kind='user'`` token."""


class OAuthTokenExpiredError(OAuth2DriverError):
    """Raised when a refresh token is rejected (``invalid_grant``) and requires reconnect."""


class OAuth2AuditError(OAuth2DriverError):
    """Raised when fail-closed audit logging fails and the token is withheld."""


@dataclass(frozen=True)
class PendingOAuthState:
    """Single-use pending OAuth authorization state."""

    state: str
    workspace_id: str
    user_id: str
    credential_id: int
    code_verifier: str
    redirect_uri: str
    created_at: float
    metadata: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class OAuthStartResult:
    """Authorization URL and state token returned to initiate PKCE flow."""

    authorize_url: str
    state: str
    expires_in: int = STATE_TTL_SECONDS


_STATE_LOCK = threading.Lock()
_PENDING_STATES: Dict[str, PendingOAuthState] = {}
_ASYNC_REFRESH_LOCKS: Dict[Tuple[int, int], asyncio.Lock] = {}
_ASYNC_LOCKS_GUARD = threading.Lock()


def clear_pending_states() -> None:
    """Clear in-memory pending OAuth states and async refresh locks (for tests)."""
    with _STATE_LOCK:
        _PENDING_STATES.clear()
    with _ASYNC_LOCKS_GUARD:
        _ASYNC_REFRESH_LOCKS.clear()


def _get_async_refresh_lock(credential_id: int) -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    key = (loop_id, int(credential_id))
    with _ASYNC_LOCKS_GUARD:
        if len(_ASYNC_REFRESH_LOCKS) > 512:
            _ASYNC_REFRESH_LOCKS.clear()
        lock = _ASYNC_REFRESH_LOCKS.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _ASYNC_REFRESH_LOCKS[key] = lock
        return lock


def generate_code_verifier() -> str:
    """Generate an RFC 7636 PKCE code_verifier (43-128 unreserved chars)."""
    return secrets.token_urlsafe(64)


def code_challenge_s256(verifier: str) -> str:
    """Compute the RFC 7636 ``S256`` code_challenge from ``verifier``."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _validate_https_url(url: str, label: str) -> str:
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise OAuth2DriverError(f"{label} must be a valid https:// URL.")
    return cleaned


def _state_db_key(state: str) -> str:
    digest = hashlib.sha256(state.encode("utf-8")).hexdigest()
    return f"{OAUTH_STATE_KEY_PREFIX}{digest}"


def _prune_expired_states(now: float) -> None:
    expired = [k for k, v in _PENDING_STATES.items() if now - v.created_at > STATE_TTL_SECONDS]
    for key in expired:
        _PENDING_STATES.pop(key, None)


def _store_pending_state(pending: PendingOAuthState, db: Any = None) -> None:
    if db is not None and hasattr(db, "query"):
        from core.models.system_settings import SystemSetting

        enc = get_encryption_service()
        payload = enc.encrypt_dict({
            "workspace_id": pending.workspace_id,
            "user_id": pending.user_id,
            "credential_id": pending.credential_id,
            "code_verifier": pending.code_verifier,
            "redirect_uri": pending.redirect_uri,
            "created_at": pending.created_at,
            "metadata": pending.metadata,
        })
        db.add(SystemSetting(
            category=OAUTH_STATE_CATEGORY,
            key=_state_db_key(pending.state),
            value=payload,
            value_type="string",
            is_sensitive=True,
        ))
        db.commit()
        return

    with _STATE_LOCK:
        _prune_expired_states(pending.created_at)
        _PENDING_STATES[pending.state] = pending


def _build_authorize_params(
    *,
    client_id: str,
    redirect_uri: str,
    state: str,
    challenge: str,
    scopes: str,
    extra_params: Optional[Mapping[str, str]],
) -> Dict[str, str]:
    params: Dict[str, str] = {
        "response_type": "code",
        "client_id": client_id.strip(),
        "redirect_uri": redirect_uri,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    if scopes and scopes.strip():
        params["scope"] = scopes.strip()
    if extra_params:
        for k, v in extra_params.items():
            if k not in params and v is not None:
                params[str(k)] = str(v)
    return params


def issue_authorization_url(
    *,
    workspace_id: Any,
    user_id: Any,
    credential_id: int,
    authorize_url: str,
    client_id: str,
    redirect_uri: str,
    scopes: str,
    allowed_redirect_uris: Iterable[str],
    extra_params: Optional[Mapping[str, str]] = None,
    state_metadata: Optional[Dict[str, Any]] = None,
    db: Any = None,
) -> OAuthStartResult:
    """Issue an S256 PKCE authorization URL with a single-use 10-min CSRF state."""
    allowed = {u.strip() for u in allowed_redirect_uris if u and u.strip()}
    cleaned_redirect = (redirect_uri or "").strip()
    if not cleaned_redirect or cleaned_redirect not in allowed:
        raise OAuth2DriverError("redirect_uri is not in the exact allowed redirect URI list.")
    base_url = _validate_https_url(authorize_url, "authorize_url")
    if not (client_id or "").strip():
        raise OAuth2DriverError("client_id is required.")
    ws_str, user_str = str(workspace_id or "").strip(), str(user_id or "").strip()
    if not ws_str or not user_str:
        raise OAuth2DriverError("workspace_id and user_id are required to bind OAuth state.")

    state, verifier = secrets.token_urlsafe(32), generate_code_verifier()
    pending = PendingOAuthState(
        state=state, workspace_id=ws_str, user_id=user_str, credential_id=int(credential_id),
        code_verifier=verifier, redirect_uri=cleaned_redirect, created_at=time.time(),
        metadata=dict(state_metadata) if state_metadata else None,
    )
    _store_pending_state(pending, db=db)
    params = _build_authorize_params(
        client_id=client_id, redirect_uri=cleaned_redirect, state=state,
        challenge=code_challenge_s256(verifier), scopes=scopes, extra_params=extra_params,
    )
    sep = "&" if "?" in base_url else "?"
    return OAuthStartResult(authorize_url=f"{base_url}{sep}{urlencode(params)}", state=state)


def _consume_state_from_db(
    db: Any, state: str, *, ws_str: str, user_str: str, check_now: float,
) -> PendingOAuthState:
    from core.models.system_settings import SystemSetting

    db_key = _state_db_key(state)
    row = (
        db.query(SystemSetting)
        .filter(SystemSetting.category == OAUTH_STATE_CATEGORY, SystemSetting.key == db_key)
        .first()
    )
    if row is None or not row.value:
        raise OAuthStateError("OAuth state is invalid or has already been used.")
    data = get_encryption_service().decrypt_dict(row.value)
    if check_now - float(data["created_at"]) > STATE_TTL_SECONDS:
        db.delete(row)
        db.commit()
        raise OAuthStateError("OAuth state has expired; start the connection flow again.")
    if data["workspace_id"] != ws_str or data["user_id"] != user_str:
        raise OAuthStateError("OAuth state does not match the authenticated workspace and user.")
    deleted = (
        db.query(SystemSetting)
        .filter(SystemSetting.id == row.id)
        .delete(synchronize_session=False)
    )
    db.commit()
    if deleted != 1:
        raise OAuthStateError("OAuth state is invalid or has already been used.")
    return PendingOAuthState(
        state=state, workspace_id=data["workspace_id"], user_id=data["user_id"],
        credential_id=int(data["credential_id"]), code_verifier=data["code_verifier"],
        redirect_uri=data["redirect_uri"], created_at=float(data["created_at"]),
        metadata=data.get("metadata") if isinstance(data.get("metadata"), dict) else None,
    )


def consume_state(
    state: str,
    *,
    workspace_id: Any,
    user_id: Any,
    now: Optional[float] = None,
    db: Any = None,
) -> PendingOAuthState:
    """Validate binding first, then atomically consume a single-use CSRF ``state``."""
    check_now = time.time() if now is None else now
    cleaned_state = (state or "").strip()
    ws_str, user_str = str(workspace_id or "").strip(), str(user_id or "").strip()
    if db is not None and hasattr(db, "query"):
        return _consume_state_from_db(db, cleaned_state, ws_str=ws_str, user_str=user_str, check_now=check_now)

    with _STATE_LOCK:
        pending = _PENDING_STATES.get(cleaned_state)
        if pending is None:
            raise OAuthStateError("OAuth state is invalid or has already been used.")
        if check_now - pending.created_at > STATE_TTL_SECONDS:
            _PENDING_STATES.pop(cleaned_state, None)
            raise OAuthStateError("OAuth state has expired; start the connection flow again.")
        if pending.workspace_id != ws_str or pending.user_id != user_str:
            raise OAuthStateError("OAuth state does not match the authenticated workspace and user.")
        _PENDING_STATES.pop(cleaned_state, None)
        return pending


def assert_token_access_allowed(
    cred_data: Mapping[str, Any],
    *,
    acting_user_id: Optional[str] = None,
) -> None:
    """Enforce ``scope_kind`` isolation (``workspace`` vs ``user``)."""
    scope_kind = str(cred_data.get("scope_kind") or "workspace").strip().lower()
    if scope_kind not in VALID_SCOPE_KINDS:
        raise OAuthScopeIsolationError(f"Unsupported OAuth2 scope_kind '{scope_kind}'.")
    if scope_kind == "user":
        owner = str(cred_data.get("owner_user_id") or "").strip()
        actor = str(acting_user_id or "").strip()
        if not owner or not actor or owner != actor:
            raise OAuthScopeIsolationError(
                "This OAuth connection is personal (scope_kind='user') and cannot be accessed by another user."
            )


def _advisory_lock_key(credential_id: int) -> int:
    digest = hashlib.sha256(f"oauth2_refresh:{credential_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=True)


def _reload_under_pg_lock(db: Any, credential: Any) -> None:
    """Off-loop bounded Postgres advisory lock + refresh so multi-worker refreshes serialize."""
    bind = db.get_bind() if hasattr(db, "get_bind") else None
    if bind is not None and getattr(bind.dialect, "name", "") == "postgresql":
        db.execute(text("SET LOCAL lock_timeout = '5s'"))
        db.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": _advisory_lock_key(credential.id)})
    if hasattr(db, "refresh"):
        try:
            db.refresh(credential)
        except Exception:  # noqa: BLE001 — detached/mock credential in pure unit tests
            pass


def _is_token_fresh(cred_data: Mapping[str, Any], now: Optional[datetime] = None) -> bool:
    token = cred_data.get("access_token")
    if not token:
        return False
    expires_raw = cred_data.get("expires_at")
    if not expires_raw:
        return True
    try:
        exp = datetime.fromisoformat(str(expires_raw).replace("Z", "+00:00"))
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        return exp > current + timedelta(seconds=REFRESH_SAFETY_WINDOW_SECONDS)
    except ValueError:
        return False


def _audit_oauth(
    db: Any,
    credential_id: int,
    *,
    action: str,
    success: bool,
    user_id: Optional[str],
    error_message: Optional[str],
    metadata: Dict[str, Any],
) -> None:
    try:
        record_driver_audit(
            db,
            credential_id=credential_id,
            action=action,
            success=success,
            user_id=user_id,
            error_message=error_message,
            metadata=metadata,
        )
    except DriverAuditError as exc:
        raise OAuth2AuditError(str(exc)) from exc


async def _post_token_form(
    token_url: str,
    form: Dict[str, str],
    transport: Optional[httpx.AsyncBaseTransport],
) -> httpx.Response:
    url = _validate_https_url(token_url, "token_url")
    headers = {"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"}
    if transport is not None:
        async with httpx.AsyncClient(
            transport=transport,
            timeout=REQUEST_TIMEOUT_SECONDS,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            return await client.post(url, headers=headers, data=form)

    target = await web_access.resolve_outbound_async(url, purpose="partner", enforce_switch=False)
    if not target.ok:
        raise OAuth2DriverError(f"OAuth token_url refused by outbound policy: {target.reason}")
    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        req = web_access.build_pinned_request(client, "POST", url, target, headers=headers, data=form)
        return await client.send(req)


def _apply_token_response(cred_data: Dict[str, Any], payload: Mapping[str, Any]) -> Dict[str, Any]:
    access_token = payload.get("access_token")
    if not access_token:
        raise OAuth2DriverError("OAuth token endpoint returned no access_token.")
    updated = dict(cred_data)
    updated["access_token"] = str(access_token)
    if payload.get("refresh_token"):
        updated["refresh_token"] = str(payload["refresh_token"])
    if payload.get("expires_in"):
        try:
            expires_at = datetime.now(timezone.utc) + timedelta(seconds=int(payload["expires_in"]))
            updated["expires_at"] = expires_at.isoformat()
        except (TypeError, ValueError):
            pass
    return updated


def _assert_required_scope(cred_data: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
    required_scope = str(cred_data.get("required_scope") or "").strip()
    if not required_scope:
        return
    granted_scopes = set(str(payload.get("scope") or "").split())
    if required_scope not in granted_scopes:
        raise OAuth2DriverError(
            f"OAuth consent did not grant required scope '{required_scope}'. Reconnect and approve all requested permissions."
        )


def _assert_not_another_users_personal_token(cred_data: Mapping[str, Any], user_id: str) -> None:
    if str(cred_data.get("scope_kind") or "workspace").lower() != "user":
        return
    existing_owner = str(cred_data.get("owner_user_id") or "").strip()
    if existing_owner and existing_owner != str(user_id):
        raise OAuthScopeIsolationError(
            "This personal OAuth connection belongs to another user and cannot be reassigned."
        )


def _merged_oauth_config(
    cred_data: Mapping[str, Any], server_overrides: Optional[Mapping[str, Any]]
) -> Dict[str, Any]:
    merged = dict(cred_data)
    if server_overrides:
        for key, value in server_overrides.items():
            if value is not None:
                merged[key] = value
    return merged


def _strip_server_secrets(
    updated: Dict[str, Any], server_overrides: Optional[Mapping[str, Any]]
) -> Dict[str, Any]:
    if not server_overrides:
        return updated
    cleaned = dict(updated)
    for key in ("client_id", "client_secret", "token_url", "authorize_url", "required_scope"):
        if key in server_overrides:
            cleaned.pop(key, None)
    return cleaned


def _save_code_exchange_sync(
    db: Any, credential: Any, updated: Dict[str, Any], user_id: str
) -> None:
    enc = get_encryption_service()
    credential.encrypted_data = enc.encrypt_dict(updated)
    credential.test_status = "passed"
    credential.test_message = "OAuth connection authorized"
    if hasattr(credential, "updated_at"):
        credential.updated_at = datetime.utcnow()
    db.commit()
    _audit_oauth(
        db, credential.id, action="oauth2_code_exchange", success=True, user_id=user_id,
        error_message=None,
        metadata={"provider": updated.get("provider"), "scope_kind": updated.get("scope_kind", "workspace")},
    )


async def exchange_authorization_code(
    db: Any,
    *,
    credential: Any,
    workspace_id: Any,
    user_id: str,
    code: str,
    state: str,
    server_overrides: Optional[Mapping[str, Any]] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Dict[str, Any]:
    """Verify CSRF state + PKCE verifier, enforce user-scope ownership, and store encrypted tokens."""
    if getattr(credential, "source_kind", "internal_encrypted") != "internal_encrypted":
        raise OAuth2DriverError(
            "OAuth2 PKCE connections require source_kind='internal_encrypted' to persist refreshed tokens."
        )
    cred_data = get_encryption_service().decrypt_dict(credential.encrypted_data)
    _assert_not_another_users_personal_token(cred_data, user_id)
    pending = await asyncio.to_thread(consume_state, state, workspace_id=workspace_id, user_id=user_id, db=db)
    if pending.credential_id != int(credential.id):
        raise OAuthStateError("OAuth state does not match the target credential.")
    effective = _merged_oauth_config(cred_data, server_overrides)
    form = {
        "grant_type": "authorization_code",
        "code": (code or "").strip(),
        "redirect_uri": pending.redirect_uri,
        "client_id": str(effective.get("client_id") or "").strip(),
        "code_verifier": pending.code_verifier,
    }
    if effective.get("client_secret"):
        form["client_secret"] = str(effective["client_secret"])

    resp = await _post_token_form(str(effective.get("token_url") or ""), form, transport)
    if not 200 <= resp.status_code < 300:
        raise OAuth2DriverError(f"OAuth authorization code exchange failed (HTTP {resp.status_code}).")
    payload = resp.json()
    _assert_required_scope(effective, payload)
    updated = _strip_server_secrets(_apply_token_response(cred_data, payload), server_overrides)
    if str(updated.get("scope_kind") or "workspace").lower() == "user":
        updated["owner_user_id"] = str(user_id)
    await asyncio.to_thread(_save_code_exchange_sync, db, credential, updated, user_id)
    return {"connected": True, "provider": updated.get("provider"), "expires_at": updated.get("expires_at")}


def _persist_refreshed_tokens(db: Any, credential: Any, updated: Dict[str, Any], acting_user_id: Optional[str]) -> str:
    from core.credentials.tester import OAUTH_AUTHORIZED_MESSAGE

    with unrecorded(db, "credentials"):  # nobody changed the credential: _audit_oauth logs the refresh
        credential.encrypted_data = get_encryption_service().encrypt_dict(updated)
        credential.test_status = "passed"
        credential.test_message = OAUTH_AUTHORIZED_MESSAGE
    db.commit()
    _audit_oauth(
        db, credential.id, action="oauth2_token_refresh", success=True,
        user_id=acting_user_id, error_message=None,
        metadata={"provider": updated.get("provider"), "refreshed": True},
    )
    return str(updated["access_token"])


def _read_credential_state_sync(
    db: Any, credential: Any, *, refresh: bool = False
) -> Tuple[int, str, Any]:
    """Read primitive credential fields before rolling back so ORM expiry never triggers event-loop SQL."""
    try:
        if refresh and hasattr(db, "refresh"):
            try:
                db.refresh(credential)
            except Exception:  # noqa: BLE001 — detached/mock credential in pure unit tests
                pass
        cred_id = int(credential.id)
        source_kind = getattr(credential, "source_kind", "internal_encrypted") or "internal_encrypted"
        encrypted_data = credential.encrypted_data
        return cred_id, source_kind, encrypted_data
    finally:
        if hasattr(db, "rollback"):
            db.rollback()


def _acquire_pg_advisory_lock_sync(db: Any, cred_id: int) -> Optional[Any]:
    """Acquire a session-level Postgres advisory lock without opening/holding a DB transaction."""
    bind = db.get_bind() if hasattr(db, "get_bind") else None
    engine = getattr(bind, "engine", bind)
    if engine is None or getattr(getattr(engine, "dialect", None), "name", "") != "postgresql":
        return None
    if not hasattr(engine, "connect"):
        return None
    raw_conn = engine.connect()
    try:
        ac_conn = raw_conn.execution_options(isolation_level="AUTOCOMMIT")
        ac_conn.execute(text("SET statement_timeout = '5s'"))
        ac_conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": _advisory_lock_key(cred_id)})
        return ac_conn
    except Exception:
        raw_conn.close()
        raise


def _release_pg_advisory_lock_sync(lock_conn: Optional[Any], cred_id: int) -> None:
    if lock_conn is None:
        return
    try:
        lock_conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": _advisory_lock_key(cred_id)})
    except Exception:  # noqa: BLE001 — connection closing releases session lock regardless
        pass
    finally:
        lock_conn.close()


async def _refresh_locked(
    db: Any,
    *,
    credential: Any,
    cred_data: Dict[str, Any],
    workspace_id: Any,
    acting_user_id: Optional[str],
    cred_id: Optional[int] = None,
    server_overrides: Optional[Mapping[str, Any]] = None,
    transport: Optional[httpx.AsyncBaseTransport],
) -> str:
    resolved_cred_id = cred_id if cred_id is not None else int(credential.id)
    effective = _merged_oauth_config(cred_data, server_overrides)
    refresh_token = str(effective.get("refresh_token") or "").strip()
    provider = str(effective.get("provider") or "oauth2")
    if not refresh_token:
        reason = "OAuth access token expired and no refresh_token is stored."
        await asyncio.to_thread(
            mark_credential_expired, db, credential=credential, workspace_id=workspace_id, app_name=provider, reason=reason
        )
        raise OAuthTokenExpiredError(reason)

    form = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": str(effective.get("client_id") or "").strip(),
    }
    if effective.get("client_secret"):
        form["client_secret"] = str(effective["client_secret"])
    resp = await _post_token_form(str(effective.get("token_url") or ""), form, transport)
    if resp.status_code in (400, 401):
        try:
            err_body = resp.json() if resp.content else {}
        except ValueError:
            err_body = {}
        if err_body.get("error") == "invalid_grant":
            reason = "OAuth refresh rejected (invalid_grant); reconnect required."
            await asyncio.to_thread(
                mark_credential_expired, db, credential=credential, workspace_id=workspace_id, app_name=provider, reason=reason
            )
            await asyncio.to_thread(
                _audit_oauth, db, resolved_cred_id, action="oauth2_token_refresh", success=False,
                user_id=acting_user_id, error_message=reason,
                metadata={"provider": provider, "error": "invalid_grant"},
            )
            raise OAuthTokenExpiredError(reason)
    if not 200 <= resp.status_code < 300:
        raise OAuth2DriverError(f"OAuth token refresh failed (HTTP {resp.status_code}).")

    updated = _strip_server_secrets(_apply_token_response(cred_data, resp.json()), server_overrides)
    return await asyncio.to_thread(_persist_refreshed_tokens, db, credential, updated, acting_user_id)


async def _audit_fresh_token_access(db: Any, cred_id: int, cred_data: Mapping[str, Any], acting_user_id: Optional[str]) -> str:
    await asyncio.to_thread(
        _audit_oauth, db, cred_id, action="oauth2_token_access", success=True,
        user_id=acting_user_id, error_message=None,
        metadata={"provider": cred_data.get("provider"), "refreshed": False},
    )
    return str(cred_data["access_token"])


async def get_or_refresh_access_token(
    db: Any,
    *,
    credential: Any,
    workspace_id: Any,
    acting_user_id: Optional[str] = None,
    server_overrides: Optional[Mapping[str, Any]] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> str:
    """Return a valid OAuth access token serialized across event loops/workers with zero open TX across HTTP."""
    cred_id, source_kind, encrypted_data = await asyncio.to_thread(
        _read_credential_state_sync, db, credential, refresh=False
    )
    if source_kind != "internal_encrypted":
        raise OAuth2DriverError(
            "OAuth2 PKCE connections require source_kind='internal_encrypted' to persist refreshed tokens."
        )
    enc = get_encryption_service()
    cred_data = enc.decrypt_dict(encrypted_data)
    assert_token_access_allowed(cred_data, acting_user_id=acting_user_id)
    if _is_token_fresh(cred_data):
        return await _audit_fresh_token_access(db, cred_id, cred_data, acting_user_id)

    async with _get_async_refresh_lock(cred_id):
        lock_conn = await asyncio.to_thread(_acquire_pg_advisory_lock_sync, db, cred_id)
        try:
            cred_id, _, encrypted_data = await asyncio.to_thread(
                _read_credential_state_sync, db, credential, refresh=True
            )
            cred_data = enc.decrypt_dict(encrypted_data)
            assert_token_access_allowed(cred_data, acting_user_id=acting_user_id)
            if _is_token_fresh(cred_data):
                return await _audit_fresh_token_access(db, cred_id, cred_data, acting_user_id)
            return await _refresh_locked(
                db, credential=credential, cred_id=cred_id, cred_data=cred_data, workspace_id=workspace_id,
                acting_user_id=acting_user_id, server_overrides=server_overrides, transport=transport,
            )
        except Exception:
            if hasattr(db, "rollback"):
                await asyncio.to_thread(db.rollback)
            raise
        finally:
            await asyncio.to_thread(_release_pg_advisory_lock_sync, lock_conn, cred_id)
