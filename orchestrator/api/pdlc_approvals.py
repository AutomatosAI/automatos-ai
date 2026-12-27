"""PDLC approval policy and GitHub account linking API routes (PRD-321 US-107)."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.pdlc.approvals import (
    ApprovalPolicyError,
    ApprovalPolicyLockedError,
    GithubLinkConflictError,
    delete_user_github_link,
    get_approval_policy,
    get_user_github_link,
    policy_rules,
    set_approval_policy,
    upsert_user_github_link,
)

router = APIRouter(prefix="/api/v1/pdlc", tags=["pdlc-approvals"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
ADMIN = Depends(require_workspace_permission("workspace:manage"))


class ApprovalPolicyUpdate(BaseModel):
    policy: Literal["separate", "separate_when_sensitive", "flexible"]


class GithubLinkUpdate(BaseModel):
    github_login: str = Field(..., min_length=1, max_length=100)
    github_user_id: Optional[int] = Field(default=None, ge=1)


@router.get("/approval-policy", dependencies=[VIEWER])
def read_approval_policy(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Read the workspace's effective PDLC approval policy (viewer+)."""
    info = get_approval_policy(db, ctx.workspace_id)
    return {**info, **policy_rules(info["policy"])}


@router.put("/approval-policy", dependencies=[ADMIN])
def update_approval_policy(
    body: ApprovalPolicyUpdate,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Update the workspace's PDLC approval policy (admin only, audited; does not alter open runs)."""
    try:
        updated = set_approval_policy(db, ctx.workspace_id, body.policy, person)
    except ApprovalPolicyError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    except ApprovalPolicyLockedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    db.commit()
    return {**updated, **policy_rules(updated["policy"])}


@router.get("/github-link", dependencies=[VIEWER])
def read_own_github_link(
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Read the authenticated member's own GitHub login link in this workspace."""
    link = get_user_github_link(db, ctx.workspace_id, person)
    return {"linked": link is not None, "link": link}


@router.put("/github-link", dependencies=[VIEWER])
def upsert_own_github_link(
    body: GithubLinkUpdate,
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Link or update the authenticated member's own GitHub login in this workspace (audited)."""
    try:
        link = upsert_user_github_link(
            db, ctx.workspace_id, person, body.github_login, github_user_id=body.github_user_id,
        )
    except ApprovalPolicyError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    except GithubLinkConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    db.commit()
    return {"linked": True, "link": link}


@router.delete("/github-link", dependencies=[VIEWER])
def delete_own_github_link(
    person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Unlink the authenticated member's own GitHub login in this workspace (audited)."""
    deleted = delete_user_github_link(db, ctx.workspace_id, person)
    db.commit()
    return {"deleted": deleted}
