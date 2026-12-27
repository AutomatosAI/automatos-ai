"""In-core OAuth 2.0 PKCE start and callback routes (PRD-295 S1.1 + PRD-322 US-202).

- ``POST /api/connectors/oauth/start``: issues S256 PKCE authorization URL with single-use 10-min state
- ``POST /api/connectors/oauth/callback``: verifies state + exchanges code + stores encrypted tokens
- ``GET /api/connectors/oauth/firebase/status``: reports whether Google Firebase OAuth PKCE is configured
- ``POST /api/connectors/oauth/firebase/start``: stages pending ``(project_id, site_id, slot_name)`` inside
  encrypted single-use PKCE state (never clobbering existing credentials before consent completes) and
  never persists server-wide ``GOOGLE_FIREBASE_OAUTH_CLIENT_SECRET`` into per-tenant rows.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.credentials import MANAGERS_STEP_UP, NO_KEY
from api.credentials_guided_setup import _lock_guided_slot
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.credentials.drivers.oauth2_pkce import (
    OAuth2DriverError,
    OAuthScopeIsolationError,
    OAuthStateError,
    _apply_token_response,
    _assert_required_scope,
    _audit_oauth,
    _post_token_form,
    consume_state,
    exchange_authorization_code,
    issue_authorization_url,
)
from core.credentials.encryption import get_encryption_service
from core.credentials.external_sources import SOURCE_INTERNAL
from core.credentials.resolver import get_credential_resolver
from core.database.database import get_db
from core.models.credentials import Credential, CredentialType
from core.workspaces.audit import AuditService
from modules.tools.execution.setup_card import sanitize_slot_name
from services.deploy_targets.firebase_auth import (
    FIREBASE_HOSTING_SCOPE,
    GOOGLE_AUTHORIZE_URI,
    GOOGLE_TOKEN_URI,
    firebase_oauth_server_overrides,
)
from services.deploy_targets.firebase_errors import (
    FirebaseHostingError,
    validate_project_id,
    validate_site_id,
)

router = APIRouter(prefix="/api/connectors/oauth", tags=["Connectors OAuth"])
VIEWERS = [NO_KEY, Depends(require_workspace_permission("playbooks:read"))]

FIREBASE_OAUTH_SCOPE_WARNING = (
    "Google OAuth grants account-wide Firebase Hosting access across projects you manage. "
    "For strict single-project isolation, use a project-scoped Service Account JSON instead."
)
_FIREBASE_TYPE_SCHEMA = [
    {"name": "project_id", "displayName": "Firebase Project ID", "type": "string", "required": True, "encrypted": False},
    {"name": "site_id", "displayName": "Hosting Site ID", "type": "string", "required": False, "encrypted": False},
    {"name": "auth_mode", "displayName": "Authentication Mode", "type": "string", "required": False, "encrypted": False},
    {"name": "service_account_json", "displayName": "Service Account JSON", "type": "password", "required": False, "encrypted": True},
    {"name": "access_token", "displayName": "OAuth Access Token", "type": "password", "required": False, "encrypted": True},
    {"name": "refresh_token", "displayName": "OAuth Refresh Token", "type": "password", "required": False, "encrypted": True},
]


class OAuthStartRequest(BaseModel):
    credential_id: int = Field(..., ge=1)
    redirect_uri: str = Field(..., min_length=8, max_length=500)


class OAuthCallbackRequest(BaseModel):
    credential_id: int = Field(..., ge=0)
    code: str = Field(..., min_length=1, max_length=2000)
    state: str = Field(..., min_length=8, max_length=500)


class FirebaseOAuthStartRequest(BaseModel):
    project_id: str = Field(..., min_length=6, max_length=30)
    site_id: Optional[str] = Field(default=None, max_length=63)
    redirect_uri: str = Field(..., min_length=8, max_length=500)
    slot_name: Optional[str] = Field(default=None, max_length=64)


def allowed_redirect_uris() -> List[str]:
    """Exact allowlist of OAuth callback URLs derived from ``config.FRONTEND_URL``."""
    base = (getattr(config, "FRONTEND_URL", "") or "http://localhost:3000").strip().rstrip("/")
    return [f"{base}/tools/oauth/callback"]


def firebase_oauth_configured() -> bool:
    cid = str(getattr(config, "GOOGLE_FIREBASE_OAUTH_CLIENT_ID", "") or "").strip()
    csec = str(getattr(config, "GOOGLE_FIREBASE_OAUTH_CLIENT_SECRET", "") or "").strip()
    return bool(cid and csec)


def _load_workspace_credential(db: Session, workspace_id: Any, credential_id: int) -> tuple[Credential, str]:
    row = (
        db.query(Credential, CredentialType.name)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.id == credential_id,
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
        )
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Credential not found in this workspace.")
    return row[0], row[1]


def _actor_user_id(ctx: RequestContext) -> str:
    user = getattr(ctx, "user", None)
    user_id = str(getattr(user, "id", "") or getattr(user, "user_id", "") or "").strip()
    if not user_id:
        raise HTTPException(status_code=401, detail="Authenticated user identity is required.")
    return user_id


def _ensure_firebase_cred_type(db: Session) -> CredentialType:
    ctype = db.query(CredentialType).filter(CredentialType.name == "google_firebase_hosting").first()
    if ctype is not None:
        return ctype
    created = CredentialType(
        name="google_firebase_hosting",
        display_name="Google Firebase Hosting",
        category="deploy_target",
        schema_definition=_FIREBASE_TYPE_SCHEMA,
        is_active=True,
    )
    try:
        with db.begin_nested():
            db.add(created)
            db.flush()
        return created
    except IntegrityError:
        return db.query(CredentialType).filter(CredentialType.name == "google_firebase_hosting").one()


def _check_firebase_slot_compatible(db: Session, workspace_id: Any, slot: str) -> None:
    existing = (
        db.query(Credential, CredentialType.name)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.name == slot,
            Credential.environment == "production",
            Credential.is_active.is_(True),
        )
        .first()
    )
    if existing is not None and existing[1] != "google_firebase_hosting":
        raise HTTPException(status_code=409, detail=f"Credential slot '{slot}' belongs to another integration.")


def _upsert_firebase_cred_row(
    db: Session,
    *,
    workspace_id: Any,
    user_id: str,
    ctype: CredentialType,
    slot: str,
    encrypted: str,
) -> tuple[Credential, str]:
    existing = (
        db.query(Credential)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.name == slot,
            Credential.environment == "production",
            Credential.is_active.is_(True),
        )
        .first()
    )
    if existing is not None:
        if existing.credential_type_id != ctype.id:
            raise HTTPException(status_code=409, detail=f"Credential slot '{slot}' belongs to another integration.")
        existing.encrypted_data = encrypted
        existing.source_kind = SOURCE_INTERNAL
        existing.external_source_config = None
        existing.test_status = "passed"
        existing.test_message = "OAuth connection authorized"
        existing.updated_at = datetime.utcnow()
        return existing, "credential:updated"
    saved = Credential(
        workspace_id=workspace_id,
        credential_type_id=ctype.id,
        name=slot,
        environment="production",
        description="Google Firebase Hosting (OAuth 2.0 PKCE)",
        encrypted_data=encrypted,
        source_kind=SOURCE_INTERNAL,
        is_active=True,
        test_status="passed",
        test_message="OAuth connection authorized",
        created_by=user_id,
        tags=["guided-setup", "google_firebase_hosting", "oauth2_pkce"],
    )
    db.add(saved)
    return saved, "credential:created"


def _persist_firebase_oauth_credential_sync(
    db: Session,
    *,
    workspace_id: Any,
    user_id: str,
    actor_uid: Optional[int],
    project_id: str,
    site_id: str,
    slot: str,
    token_payload: Mapping[str, Any],
) -> tuple[int, Optional[str]]:
    _lock_guided_slot(db, workspace_id, slot)
    ctype = _ensure_firebase_cred_type(db)
    base_data = {
        "project_id": project_id,
        "site_id": site_id,
        "auth_mode": "oauth2_pkce",
        "provider": "google_firebase_hosting",
        "scope_kind": "workspace",
    }
    updated = _apply_token_response(base_data, token_payload)
    encrypted = get_encryption_service().encrypt_dict(updated)
    saved, action = _upsert_firebase_cred_row(
        db, workspace_id=workspace_id, user_id=user_id, ctype=ctype, slot=slot, encrypted=encrypted
    )
    db.flush()
    AuditService(db).add(
        workspace_id,
        actor_uid,
        action,
        resource_type="credential",
        resource_id=str(saved.id),
        details={"via": "oauth2_pkce_callback", "provider": "google_firebase_hosting", "project_id": project_id, "site_id": site_id},
    )
    db.commit()
    _audit_oauth(
        db, saved.id, action="oauth2_code_exchange", success=True, user_id=user_id,
        error_message=None, metadata={"provider": "google_firebase_hosting", "scope_kind": "workspace"},
    )
    get_credential_resolver().clear_cache(credential_name=saved.name, workspace_id=workspace_id, credential_id=saved.id)
    return int(saved.id), updated.get("expires_at")


def _validated_firebase_start_inputs(body: FirebaseOAuthStartRequest) -> tuple[str, str, str]:
    try:
        project_id = validate_project_id(body.project_id)
        site_id = validate_site_id(body.site_id or "", fallback_project_id=project_id)
    except FirebaseHostingError as exc:
        raise HTTPException(status_code=400, detail=exc.user_message) from exc
    slot = sanitize_slot_name(body.slot_name) if (body.slot_name and body.slot_name.strip()) else "google_firebase_hosting"
    if slot is None:
        raise HTTPException(status_code=400, detail="Invalid slot_name.")
    return project_id, site_id, slot


@router.get("/firebase/status", dependencies=VIEWERS)
def get_firebase_oauth_status() -> Dict[str, Any]:
    """Read-only availability check for Google Firebase Hosting OAuth 2.0 PKCE."""
    return {
        "oauth_enabled": firebase_oauth_configured(),
        "scope_warning": FIREBASE_OAUTH_SCOPE_WARNING,
    }


@router.post("/firebase/start", dependencies=MANAGERS_STEP_UP)
def start_firebase_oauth_flow(
    body: FirebaseOAuthStartRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Stage Firebase Hosting OAuth PKCE parameters without modifying any live credential until callback."""
    if not firebase_oauth_configured():
        raise HTTPException(
            status_code=503,
            detail="Google OAuth for Firebase Hosting is not configured on this server; use Service Account JSON.",
        )
    user_id = _actor_user_id(ctx)
    project_id, site_id, slot = _validated_firebase_start_inputs(body)
    _check_firebase_slot_compatible(db, ctx.workspace_id, slot)
    try:
        result = issue_authorization_url(
            workspace_id=ctx.workspace_id,
            user_id=user_id,
            credential_id=0,
            authorize_url=GOOGLE_AUTHORIZE_URI,
            client_id=config.GOOGLE_FIREBASE_OAUTH_CLIENT_ID,
            redirect_uri=body.redirect_uri,
            scopes=FIREBASE_HOSTING_SCOPE,
            allowed_redirect_uris=allowed_redirect_uris(),
            extra_params={"access_type": "offline", "prompt": "consent"},
            state_metadata={"firebase_oauth": True, "project_id": project_id, "site_id": site_id, "slot_name": slot},
            db=db,
        )
    except OAuth2DriverError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    AuditService(db).add(
        ctx.workspace_id,
        getattr(ctx.user, "id", None),
        "credential:oauth_started",
        resource_type="credential",
        resource_id=slot,
        details={"credential_type": "google_firebase_hosting", "project_id": project_id, "site_id": site_id},
    )
    db.commit()
    return {
        "authorize_url": result.authorize_url,
        "state": result.state,
        "expires_in": result.expires_in,
        "credential_id": 0,
        "scope_warning": FIREBASE_OAUTH_SCOPE_WARNING,
    }


@router.post("/start", dependencies=MANAGERS_STEP_UP)
def start_oauth_flow(
    body: OAuthStartRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Start an OAuth 2.0 Authorization Code + S256 PKCE flow for a workspace credential."""
    user_id = _actor_user_id(ctx)
    cred, cred_type_name = _load_workspace_credential(db, ctx.workspace_id, body.credential_id)
    if cred_type_name == "google_firebase_hosting":
        raise HTTPException(status_code=400, detail="Use /api/connectors/oauth/firebase/start for Firebase Hosting OAuth.")
    from core.credentials.resolver import resolve_credential_row_sync
    cred_data = resolve_credential_row_sync(db, cred, user_id=user_id, service_name="connectors_oauth")
    try:
        result = issue_authorization_url(
            workspace_id=ctx.workspace_id,
            user_id=user_id,
            credential_id=cred.id,
            authorize_url=str(cred_data.get("authorize_url") or ""),
            client_id=str(cred_data.get("client_id") or ""),
            redirect_uri=body.redirect_uri,
            scopes=str(cred_data.get("scopes") or ""),
            allowed_redirect_uris=allowed_redirect_uris(),
            db=db,
        )
    except OAuth2DriverError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "authorize_url": result.authorize_url,
        "state": result.state,
        "expires_in": result.expires_in,
    }


async def _complete_firebase_staged_callback(
    db: Session,
    *,
    ctx: RequestContext,
    user_id: str,
    code: str,
    state: str,
    transport: Optional[Any] = None,
) -> Dict[str, Any]:
    if not firebase_oauth_configured():
        raise HTTPException(status_code=503, detail="Google OAuth for Firebase Hosting is not configured.")
    pending = await asyncio.to_thread(consume_state, state, workspace_id=ctx.workspace_id, user_id=user_id, db=db)
    meta = pending.metadata or {}
    if pending.credential_id != 0 or not meta.get("firebase_oauth"):
        raise OAuthStateError("OAuth state does not match a pending Firebase Hosting connection.")
    form = {
        "grant_type": "authorization_code",
        "code": (code or "").strip(),
        "redirect_uri": pending.redirect_uri,
        "client_id": config.GOOGLE_FIREBASE_OAUTH_CLIENT_ID,
        "client_secret": config.GOOGLE_FIREBASE_OAUTH_CLIENT_SECRET,
        "code_verifier": pending.code_verifier,
    }
    resp = await _post_token_form(GOOGLE_TOKEN_URI, form, transport)
    if not 200 <= resp.status_code < 300:
        raise OAuth2DriverError(f"OAuth authorization code exchange failed (HTTP {resp.status_code}).")
    payload = resp.json()
    _assert_required_scope({"required_scope": FIREBASE_HOSTING_SCOPE}, payload)
    cred_id, expires_at = await asyncio.to_thread(
        _persist_firebase_oauth_credential_sync,
        db,
        workspace_id=ctx.workspace_id,
        user_id=user_id,
        actor_uid=getattr(ctx.user, "id", None),
        project_id=str(meta["project_id"]),
        site_id=str(meta["site_id"]),
        slot=str(meta["slot_name"]),
        token_payload=payload,
    )
    return {
        "connected": True,
        "credential_id": cred_id,
        "provider": "google_firebase_hosting",
        "expires_at": expires_at,
    }


@router.post("/callback", dependencies=MANAGERS_STEP_UP)
async def complete_oauth_callback(
    body: OAuthCallbackRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Verify single-use CSRF state, exchange code via PKCE, and persist encrypted tokens."""
    user_id = _actor_user_id(ctx)
    try:
        if body.credential_id == 0:
            return await _complete_firebase_staged_callback(
                db, ctx=ctx, user_id=user_id, code=body.code, state=body.state
            )
        cred, cred_type_name = await asyncio.to_thread(
            _load_workspace_credential, db, ctx.workspace_id, body.credential_id
        )
        overrides = firebase_oauth_server_overrides() if cred_type_name == "google_firebase_hosting" else None
        out = await exchange_authorization_code(
            db,
            credential=cred,
            workspace_id=ctx.workspace_id,
            user_id=user_id,
            code=body.code,
            state=body.state,
            server_overrides=overrides,
        )
    except OAuthScopeIsolationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except OAuthStateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OAuth2DriverError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    def _record_callback_audit() -> None:
        AuditService(db).add(
            ctx.workspace_id,
            getattr(ctx.user, "id", None),
            "credential:updated",
            resource_type="credential",
            resource_id=str(cred.id),
            details={"via": "oauth2_pkce_callback", "provider": out.get("provider")},
        )
        db.commit()
        get_credential_resolver().clear_cache(
            credential_name=cred.name, workspace_id=ctx.workspace_id, credential_id=cred.id
        )

    await asyncio.to_thread(_record_callback_audit)
    return out


__all__ = ["FIREBASE_OAUTH_SCOPE_WARNING", "allowed_redirect_uris", "firebase_oauth_configured", "router"]
