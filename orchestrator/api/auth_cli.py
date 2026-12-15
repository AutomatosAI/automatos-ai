"""PRD-309 Wave 4 (D9): Edition-aware Automatos-brokered PKCE human CLI auth routes.

* ``GET /api/v1/auth/cli/config`` — public edition discovery (Enterprise ``oidc_broker``,
  Local ``local_operator`` / ``local_paired``, SaaS ``unsupported_edition``).
* ``POST /api/v1/auth/cli/authorize`` — Enterprise browser confirmation endpoint
  (``NO_KEY`` + ``require_step_up`` + same-origin CSRF check on cookie requests) that mints
  a 120s single-use PKCE authorization code bound to ``http://127.0.0.1:<port>/callback``.
* ``POST /api/v1/auth/cli/exchange`` — public, IP-rate-limited PKCE ``S256`` exchange
  issuing a real ``ams_`` Enterprise session carrying fresh ``auth_time``.
* ``GET /api/v1/auth/cli/whoami`` — authenticated human identity summary (``NO_KEY``).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from api.auth_oidc import NO_STORE_HEADERS, _browser
from api.dashboards_common import NO_KEY
from api.mobile_devices import limit_sign_in_exchanges_per_ip
from config import config
from core import editions
from core.auth import session_cookie, sessions
from core.auth.cli_sign_in import (
    CLI_CODE_TTL_SECONDS,
    CliCodeStoreUnavailable,
    CliSignInError,
    PendingCliCode,
    cli_auth_config,
    consume_cli_code,
    issue_cli_code,
    parse_auth_time,
    validate_cli_redirect_uri,
    validate_code_challenge,
    validate_state,
    verify_pkce_s256,
)
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.session_lane import SESSION_AUTH_TYPE, session_auth_time
from core.auth.step_up import require_step_up
from core.database.database import get_db
from core.models.auth_sessions import AuthSession
from core.models.core import User

router = APIRouter(prefix="/api/v1/auth/cli", tags=["auth"])
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)


class CliAuthorizeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code_challenge: str
    code_challenge_method: str = "S256"
    redirect_uri: str
    state: str


class CliExchangeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    code_verifier: str
    redirect_uri: str


def _require_enterprise_sessions() -> None:
    if not editions.current().issues_sessions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Brokered CLI sign-in is only enabled on Enterprise OIDC installs.",
        )


def _no_store_json(content: Dict[str, Any], status_code: int = status.HTTP_200_OK) -> JSONResponse:
    return JSONResponse(content=content, status_code=status_code, headers=dict(NO_STORE_HEADERS))


@router.get("/config")
def get_cli_auth_config() -> Response:
    """Return edition-aware human CLI sign-in capabilities."""
    return _no_store_json(cli_auth_config())


@router.post(
    "/authorize",
    dependencies=[Depends(_require_enterprise_sessions), NO_KEY, Depends(STEP_UP)],
)
def authorize_cli_sign_in(
    body: CliAuthorizeBody,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    """Confirm a CLI PKCE login from a freshly stepped-up Enterprise browser session."""
    if session_cookie.cookie_token(request) and not request.headers.get("authorization"):
        session_cookie.assert_cookie_request_allowed(request)
    if ctx.auth_type != SESSION_AUTH_TYPE or ctx.user is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CLI authorization requires a signed-in Enterprise human session.",
        )
    try:
        clean_redirect = validate_cli_redirect_uri(body.redirect_uri)
        clean_challenge = validate_code_challenge(body.code_challenge, body.code_challenge_method)
        clean_state = validate_state(body.state)
    except CliSignInError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None

    auth_dt = session_auth_time(ctx) or datetime.now(timezone.utc)
    user_pk = _resolve_user_pk(db, ctx)
    if user_pk is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Could not resolve signed-in user.")
    sid = _lookup_session_sid(db, ctx)
    pending = PendingCliCode(
        user_id=user_pk,
        workspace_id=str(ctx.workspace_id) if ctx.workspace_id else None,
        code_challenge=clean_challenge,
        redirect_uri=clean_redirect,
        auth_time_iso=auth_dt.isoformat(),
        sid=sid,
    )
    try:
        code = issue_cli_code(pending)
    except CliCodeStoreUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None

    redirect_url = f"{clean_redirect}?{urlencode({'code': code, 'state': clean_state})}"
    return _no_store_json({"redirect_url": redirect_url, "expires_in": CLI_CODE_TTL_SECONDS})


def _resolve_user_pk(db: Session, ctx: RequestContext) -> Optional[int]:
    raw_id = getattr(ctx.user, "id", None) if ctx.user else None
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return raw_id
    if isinstance(raw_id, str) and raw_id.isdigit():
        return int(raw_id)
    email = getattr(ctx.user, "email", None) if ctx.user else None
    if email:
        row = db.query(User.id).filter(User.email == email).first()
        if row:
            return int(row[0])
    return None


def _lookup_session_sid(db: Session, ctx: RequestContext) -> Optional[str]:
    claims = getattr(ctx.user, "raw_claims", None) if ctx.user else None
    sess_id = claims.get("session_id") if isinstance(claims, dict) else None
    if not sess_id:
        return None
    row = db.query(AuthSession.idp_session_id).filter(AuthSession.id == sess_id).first()
    return str(row[0]) if row and row[0] else None


@router.post(
    "/exchange",
    dependencies=[Depends(_require_enterprise_sessions), Depends(limit_sign_in_exchanges_per_ip)],
)
def exchange_cli_code(
    body: CliExchangeBody,
    request: Request,
    db: Session = Depends(get_db),
) -> Response:
    """Exchange a single-use CLI authorization code + PKCE verifier for an ``ams_`` session."""
    try:
        clean_redirect = validate_cli_redirect_uri(body.redirect_uri)
    except CliSignInError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "invalid_grant"}) from None
    try:
        pending = consume_cli_code(body.code)
    except CliCodeStoreUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    if pending is None or pending.redirect_uri != clean_redirect:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "invalid_grant"})
    if not verify_pkce_s256(body.code_verifier, pending.code_challenge):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "invalid_grant"})

    browser = _browser(request)
    try:
        issued = sessions.issue_session(
            db,
            user_id=pending.user_id,
            auth_time=parse_auth_time(pending.auth_time_iso),
            sid=pending.sid,
            ip_address=browser.ip_address,
            user_agent="automatos-cli",
            workspace_id=pending.workspace_id,
        )
        db.commit()
    except sessions.SignInRefused:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail={"code": "sign_in_refused"}) from None
    except (sessions.SignInFailed, sessions.SessionsNotIssued):
        db.rollback()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={"code": "sign_in_failed"}) from None

    user_row = db.query(User.email).filter(User.id == pending.user_id).first()
    return _no_store_json(
        {
            "session_token": issued.token,
            "token_type": "Bearer",
            "session_id": str(issued.session_id),
            "user_id": pending.user_id,
            "email": str(user_row[0]) if user_row and user_row[0] else None,
            "workspace_id": pending.workspace_id,
            "idle_expires_at": issued.idle_expires_at.isoformat(),
            "absolute_expires_at": issued.absolute_expires_at.isoformat(),
        }
    )


@router.get("/whoami", dependencies=[NO_KEY])
def get_cli_whoami(
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Response:
    """Return the authenticated human caller's identity summary (zero secrets)."""
    user = ctx.user
    auth_dt = session_auth_time(ctx)
    return _no_store_json(
        {
            "user_id": getattr(user, "id", None) if user else None,
            "email": getattr(user, "email", None) if user else None,
            "workspace_id": str(ctx.workspace_id) if ctx.workspace_id else None,
            "role": getattr(ctx, "workspace_role", None) or getattr(user, "role", None),
            "edition": (getattr(config, "AUTH_EDITION", "") or "local").strip().lower(),
            "auth_type": ctx.auth_type,
            "auth_time": auth_dt.isoformat() if auth_dt else None,
        }
    )
