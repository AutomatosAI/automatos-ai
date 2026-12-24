"""Smart-HTTP Git Branch-Guard Proxy endpoints (PRD-296 Wave 1 · S1.1).

Mounted at ``/api/git-proxy``. Authenticated strictly by opaque short-lived ``gtok_*``
grants via HTTP Basic (``x-access-token:<gtok>``) or Bearer authorization — NOT hybrid
user auth (sandboxes never hold Clerk/OIDC user sessions or real GitHub credentials).
"""

from __future__ import annotations

import base64
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from config import config
from core.database.database import get_db
from services.git_proxy.grants import GitGrantAuthError, GitGrantError
from services.git_proxy.proxy import (
    GitProxyError,
    handle_info_refs,
    handle_receive_pack,
    stream_upload_pack,
)

router = APIRouter(prefix="/api/git-proxy", tags=["git-proxy"])

_AUTH_CHALLENGE = {"WWW-Authenticate": 'Basic realm="Automatos Git Proxy"'}


def _extract_grant_token(request: Request) -> str:
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if auth.lower().startswith("basic "):
        try:
            decoded = base64.b64decode(auth[6:].strip()).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return ""
        _, sep, password = decoded.partition(":")
        return password.strip() if sep else ""
    return ""


def _clean_repo_name(repo_git: str) -> str:
    name = (repo_git or "").strip()
    return name[:-4] if name.endswith(".git") else name


def _client_ip(request: Request) -> Optional[str]:
    return request.client.host if request.client else None


@router.get("/{grant_id}/{owner}/{repo_git}/info/refs")
async def git_info_refs(
    grant_id: str,
    owner: str,
    repo_git: str,
    request: Request,
    service: str = Query(..., description="git-upload-pack or git-receive-pack"),
    db: Session = Depends(get_db),
) -> Response:
    token = _extract_grant_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Git proxy grant token required.", headers=_AUTH_CHALLENGE)
    try:
        res = await handle_info_refs(
            db,
            grant_id=grant_id,
            raw_token=token,
            owner=owner,
            repo=_clean_repo_name(repo_git),
            service=service,
            git_protocol=request.headers.get("git-protocol"),
            source_ip=_client_ip(request),
        )
    except GitGrantAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc), headers=_AUTH_CHALLENGE) from exc
    except GitGrantError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GitProxyError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return Response(content=res.body, status_code=res.status_code, media_type=res.content_type)


@router.post("/{grant_id}/{owner}/{repo_git}/git-upload-pack")
async def git_upload_pack(
    grant_id: str,
    owner: str,
    repo_git: str,
    request: Request,
    db: Session = Depends(get_db),
) -> Response:
    token = _extract_grant_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Git proxy grant token required.", headers=_AUTH_CHALLENGE)
    raw_body = await request.body()
    try:
        res = await stream_upload_pack(
            db,
            grant_id=grant_id,
            raw_token=token,
            owner=owner,
            repo=_clean_repo_name(repo_git),
            raw_body=raw_body,
            content_type=request.headers.get("content-type", "application/x-git-upload-pack-request"),
            content_encoding=request.headers.get("content-encoding"),
            git_protocol=request.headers.get("git-protocol"),
            source_ip=_client_ip(request),
            max_body_bytes=int(getattr(config, "GIT_PROXY_MAX_BODY_BYTES", 50 * 1024 * 1024)),
        )
    except GitGrantAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc), headers=_AUTH_CHALLENGE) from exc
    except GitGrantError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GitProxyError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return StreamingResponse(res.chunks, status_code=res.status_code, media_type=res.content_type)


@router.post("/{grant_id}/{owner}/{repo_git}/git-receive-pack")
async def git_receive_pack(
    grant_id: str,
    owner: str,
    repo_git: str,
    request: Request,
    db: Session = Depends(get_db),
) -> Response:
    token = _extract_grant_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Git proxy grant token required.", headers=_AUTH_CHALLENGE)
    raw_body = await request.body()
    try:
        res = await handle_receive_pack(
            db,
            grant_id=grant_id,
            raw_token=token,
            owner=owner,
            repo=_clean_repo_name(repo_git),
            raw_body=raw_body,
            content_encoding=request.headers.get("content-encoding"),
            source_ip=_client_ip(request),
            max_body_bytes=int(getattr(config, "GIT_PROXY_MAX_BODY_BYTES", 50 * 1024 * 1024)),
        )
    except GitGrantAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc), headers=_AUTH_CHALLENGE) from exc
    except GitGrantError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GitProxyError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return Response(content=res.body, status_code=res.status_code, media_type=res.content_type)
