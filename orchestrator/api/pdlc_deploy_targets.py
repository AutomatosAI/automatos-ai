"""PRD-327 Wave 1 (US-103): Unified PDLC Deploy Targets REST API.

Routes:
  - ``GET  /api/v1/pdlc/deploy-targets``                  (human + playbooks:read + is_pdlc_enabled)
  - ``POST /api/v1/pdlc/deploy-targets/{target_id}/probe`` (human + workspace:manage + is_pdlc_enabled)
"""
from __future__ import annotations

from typing import Any, Dict, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.deploy_targets.protocol import VALID_DEPLOY_TARGET_KINDS
from services.deploy_targets.registry import (
    list_provider_descriptors,
    list_workspace_deploy_targets,
    probe_workspace_deploy_target,
)
from services.pdlc.prove_pr import is_pdlc_enabled

router = APIRouter(prefix="/api/v1/pdlc/deploy-targets", tags=["pdlc-deploy-targets"])

HUMAN = Depends(require_a_person)
VIEWER = Depends(require_workspace_permission("playbooks:read"))
MANAGER = Depends(require_workspace_permission("workspace:manage"))


def _require_pdlc_enabled(db: Session, workspace_id: UUID) -> None:
    if not is_pdlc_enabled(db, workspace_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="PDLC is not enabled for this workspace. Enable the PDLC module or coding sandboxes first.",
        )


@router.get("", dependencies=[HUMAN, VIEWER])
def get_pdlc_deploy_targets(
    provider: Optional[str] = Query(default=None, max_length=64),
    kind: Optional[str] = Query(default=None, max_length=32),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List all connected workspace deploy targets (cloud hosting + cluster agents) and provider catalog."""
    _require_pdlc_enabled(db, ctx.workspace_id)
    clean_kind = str(kind or "").strip().lower() or None
    if clean_kind is not None and clean_kind not in VALID_DEPLOY_TARGET_KINDS:
        allowed = ", ".join(sorted(VALID_DEPLOY_TARGET_KINDS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid kind '{kind}'. Expected one of: {allowed}.",
        )
    targets = list_workspace_deploy_targets(
        db,
        ctx.workspace_id,
        provider=provider,
        kind=clean_kind,
    )
    providers = list_provider_descriptors()
    return {
        "targets": [t.to_dict() for t in targets],
        "providers": [p.to_dict() for p in providers],
    }


@router.post("/{target_id}/probe", dependencies=[HUMAN, MANAGER])
async def post_pdlc_deploy_target_probe(
    target_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Run a live connectivity probe for a cloud hosting target or return Cluster Agent heartbeat status."""
    enabled = await run_in_threadpool(is_pdlc_enabled, db, ctx.workspace_id)
    if not enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="PDLC is not enabled for this workspace. Enable the PDLC module or coding sandboxes first.",
        )
    result = await probe_workspace_deploy_target(db, ctx.workspace_id, target_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Deploy target not found in this workspace.",
        )
    return result.to_dict()
