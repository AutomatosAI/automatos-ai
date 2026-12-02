"""
Widget Session Token Exchange
==============================

Lets SDK users exchange a **server-type** API key for a short-lived JWT
session token.  The resulting token can then be passed to browser clients
so they never need direct access to the secret key.

    POST /widgets/auth
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone, timedelta
from typing import List, Optional
from uuid import UUID

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, field_validator
from sqlalchemy.orm import Session

from core.database.database import get_db
from core.auth.module_key_gate import refuse_module_key_on_widget_plane
from core.services.api_key_service import ApiKeyService
from config import config

from api.widgets.config import resolve_widget_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

WIDGET_TOKEN_SECRET: str = config.WIDGET_TOKEN_SECRET or ""
WIDGET_TOKEN_ALGORITHM: str = "HS256"
MAX_EXPIRES_IN: int = 86_400   # 24 hours
DEFAULT_EXPIRES_IN: int = 3_600  # 1 hour

router = APIRouter(tags=["Widget Auth"])

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class SessionTokenRequest(BaseModel):
    """Body sent by a backend server to obtain a browser-safe session token."""

    api_key: str
    user_id: Optional[str] = None
    permissions: Optional[List[str]] = None
    expires_in: int = DEFAULT_EXPIRES_IN

    @field_validator("expires_in")
    @classmethod
    def clamp_expires_in(cls, v: int) -> int:
        return max(60, min(v, MAX_EXPIRES_IN))


class SessionTokenResponse(BaseModel):
    """Returned to the caller after a successful token exchange."""

    session_token: str
    expires_at: str
    permissions: List[str]
    workspace_id: str
    widget_config: Optional[dict] = None


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


def _exchange_session_token_permissions(api_key_record, request: SessionTokenRequest) -> List[str]:
    """Effective permissions: the request's, each one granted by the key, or the key's own.

    Each requested permission is judged by the platform's one authority
    (``modules.policy.roles.has_permission``, PRD-195 S1): a key grants what it lists,
    or everything when it lists ``"*"``, and a key that lists nothing grants nothing.
    A token never carries a permission its key does not grant.
    """
    from modules.policy.roles import has_permission

    key_permissions: List[str] = api_key_record.permissions or []
    if request.permissions is None:
        return key_permissions
    extra = sorted(p for p in set(request.permissions) if not has_permission(key_permissions, p))
    if extra:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Requested permissions not granted by API key: {extra}",
        )
    return request.permissions


def _exchange_session_token_sign(api_key_record, request: SessionTokenRequest, effective_permissions: List[str]):
    """Build and sign the session JWT. Returns (session_token, exp)."""
    now = datetime.now(timezone.utc)
    exp = now + timedelta(seconds=request.expires_in)

    payload: dict = {
        "workspace_id": str(api_key_record.workspace_id),
        "api_key_id": str(api_key_record.id),
        "permissions": effective_permissions,
        "exp": exp,
        "iat": now,
    }

    if request.user_id is not None:
        payload["user_id"] = request.user_id

    if api_key_record.default_agent_id is not None:
        payload["default_agent_id"] = api_key_record.default_agent_id

    # PRD-124: Include team lock in JWT so widget requests are team-scoped
    api_key_team = getattr(api_key_record, "team", None)
    if api_key_team:
        payload["team"] = api_key_team

    session_token = jwt.encode(
        payload,
        WIDGET_TOKEN_SECRET,
        algorithm=WIDGET_TOKEN_ALGORITHM,
    )
    return session_token, exp


@router.post("/auth", response_model=SessionTokenResponse)
def exchange_session_token(
    request: SessionTokenRequest,
    db: Session = Depends(get_db),
) -> SessionTokenResponse:
    """Exchange a server API key for a short-lived JWT session token."""

    # --- 0. Ensure signing is configured --------------------------------
    if not WIDGET_TOKEN_SECRET:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Widget token signing not configured",
        )

    # --- 1. Validate the API key ----------------------------------------
    api_key_record = ApiKeyService.validate_api_key(db, request.api_key)
    if api_key_record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired API key",
        )

    refuse_module_key_on_widget_plane(api_key_record)  # PRD-288 D17: its token would outlive the switch

    # --- 2. Only server keys may exchange for session tokens -------------
    if api_key_record.key_type != "server":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only server-type API keys can exchange for session tokens",
        )

    # --- 3. Resolve effective permissions --------------------------------
    effective_permissions = _exchange_session_token_permissions(api_key_record, request)

    # --- 4. Build and sign the JWT --------------------------------------
    session_token, exp = _exchange_session_token_sign(api_key_record, request, effective_permissions)

    # --- 5. Resolve widget config for the browser ------------------------
    # PRD-008-A: read from the workspace's default Site; falls back to
    # workspace.settings during the migration transition window.
    widget_config = resolve_widget_config(db, api_key_record.workspace_id)

    # --- 6. Return response ---------------------------------------------
    return SessionTokenResponse(
        session_token=session_token,
        expires_at=exp.isoformat(),
        permissions=effective_permissions,
        workspace_id=str(api_key_record.workspace_id),
        widget_config=widget_config,
    )
