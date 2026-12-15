"""In-core OAuth 2.0 PKCE start and callback routes (PRD-295 Wave 1 · S1.1).

- ``POST /api/connectors/oauth/start``: issues S256 PKCE authorization URL with single-use 10-min state
- ``POST /api/connectors/oauth/callback``: verifies state + exchanges code + stores encrypted tokens

Both routes require ``workspace:manage`` permission, bind state strictly to
``(workspace_id, user_id, credential_id)``, enforce exact redirect-URI allowlisting from
``FRONTEND_URL``, and never return raw OAuth access or refresh tokens to the browser.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.credentials.drivers.oauth2_pkce import (
    OAuth2DriverError,
    OAuthScopeIsolationError,
    OAuthStateError,
    exchange_authorization_code,
    issue_authorization_url,
)
from core.credentials.encryption import get_encryption_service
from core.database.database import get_db
from core.models.credentials import Credential

router = APIRouter(prefix="/api/connectors/oauth", tags=["Connectors OAuth"])


class OAuthStartRequest(BaseModel):
    credential_id: int = Field(..., ge=1)
    redirect_uri: str = Field(..., min_length=8, max_length=500)


class OAuthCallbackRequest(BaseModel):
    credential_id: int = Field(..., ge=1)
    code: str = Field(..., min_length=1, max_length=2000)
    state: str = Field(..., min_length=8, max_length=500)


def allowed_redirect_uris() -> List[str]:
    """Exact allowlist of OAuth callback URLs derived from ``config.FRONTEND_URL``."""
    base = (getattr(config, "FRONTEND_URL", "") or "http://localhost:3000").strip().rstrip("/")
    return [f"{base}/tools/oauth/callback"]


def _load_workspace_credential(db: Session, workspace_id: Any, credential_id: int) -> Credential:
    cred = (
        db.query(Credential)
        .filter(
            Credential.id == credential_id,
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
        )
        .first()
    )
    if cred is None:
        raise HTTPException(status_code=404, detail="Credential not found in this workspace.")
    return cred


def _actor_user_id(ctx: RequestContext) -> str:
    user = getattr(ctx, "user", None)
    user_id = str(getattr(user, "id", "") or getattr(user, "user_id", "") or "").strip()
    if not user_id:
        raise HTTPException(status_code=401, detail="Authenticated user identity is required.")
    return user_id


@router.post("/start", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def start_oauth_flow(
    body: OAuthStartRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Start an OAuth 2.0 Authorization Code + S256 PKCE flow for a workspace credential."""
    user_id = _actor_user_id(ctx)
    cred = _load_workspace_credential(db, ctx.workspace_id, body.credential_id)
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


@router.post("/callback", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def complete_oauth_callback(
    body: OAuthCallbackRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Verify single-use CSRF state, exchange code via PKCE, and persist encrypted tokens."""
    user_id = _actor_user_id(ctx)
    cred = await asyncio.to_thread(_load_workspace_credential, db, ctx.workspace_id, body.credential_id)
    try:
        return await exchange_authorization_code(
            db,
            credential=cred,
            workspace_id=ctx.workspace_id,
            user_id=user_id,
            code=body.code,
            state=body.state,
        )
    except OAuthScopeIsolationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except OAuthStateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OAuth2DriverError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


__all__ = ["allowed_redirect_uris", "router"]
