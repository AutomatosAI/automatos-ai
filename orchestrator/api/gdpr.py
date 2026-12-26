"""PRD-181 S3/S4 — GDPR API: data export + erasure-with-cascade.

Tenant-scoped: every endpoint operates on the caller's own ``ctx.workspace_id``,
so a workspace admin can export or erase **their own** workspace's data (which is
how a GDPR subject request reaches a tenant). Whole-workspace erasure is
irreversible, so it requires an explicit confirmation echo of the workspace id.

The heavy lifting is in ``services.gdpr_service`` (the real cascade across SQL,
Qdrant field memory, and durable memory). Every action is audited there.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.step_up import require_step_up
from core.auth.workspace_admin import require_workspace_admin
from core.auth.workspace_eraser import require_workspace_eraser
from core.database.database import get_db
from services.gdpr_audit import REQUESTED_BY_PERSON

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/gdpr", tags=["gdpr"])
STEP_UP_ERASER = require_step_up(config.STEP_UP_MAX_AGE_MINUTES, context_dep=require_workspace_eraser)
STEP_UP_ADMIN = require_step_up(config.STEP_UP_MAX_AGE_MINUTES, context_dep=require_workspace_admin)


def _actor_ref(db: Session, ctx: RequestContext) -> str:
    """Who asked, as ``user:<users.id>``. Read before the erasure, which may remove their row."""
    from core.auth.principal import resolve_user_pk

    user_id = resolve_user_pk(db, ctx)
    return f"{REQUESTED_BY_PERSON}{user_id}" if user_id is not None else "user:unknown"


# PRD-196 S7: consolidated onto the canonical ``require_workspace_admin``
# (PRD-185 S12) — the hand-rolled ``_require_workspace_admin`` (a role-string
# check, different semantics from the membership-row check) is deleted so there
# is ONE admin semantic across the governance + GDPR surfaces.


EXPORT_FAILED = "The export could not be made just now. Please try again in a few minutes."


def export_answer(db: Session, workspace_id: Any, *, requested_by: str) -> JSONResponse:
    """What an export route answers: the bundle, which itself names any part that could not be read, or a
    503 in plain words when it could not be made at all."""
    from services.gdpr_service import export_workspace

    try:
        return JSONResponse(content=export_workspace(db, workspace_id, requested_by=requested_by))
    except Exception:
        logger.exception("[gdpr] export failed for ws=%s", workspace_id)
        raise HTTPException(status_code=503, detail=EXPORT_FAILED) from None


@router.get("/export")
def export_my_workspace(
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> JSONResponse:
    """Export this workspace's data (SQL + field memory + durable memory) as a JSON bundle."""
    return export_answer(db, ctx.workspace_id, requested_by=_actor_ref(db, ctx))


@router.post("/erase", dependencies=[Depends(STEP_UP_ERASER)])
def erase_my_workspace(
    body: Dict[str, Any] = Body(default_factory=dict),
    ctx: RequestContext = Depends(require_workspace_eraser),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Erase this whole workspace across every store (irreversible).

    Requires ``{"confirm_workspace_id": "<this workspace id>"}`` to guard against
    an accidental fire. An erasure that answered 503 left the workspace closed; its
    owner may call this again to finish it (``core/auth/workspace_eraser.py``).
    """
    confirm = str(body.get("confirm_workspace_id") or "")
    if confirm != str(ctx.workspace_id):
        raise HTTPException(
            status_code=422,
            detail="confirm_workspace_id must equal the current workspace id to erase",
        )
    from services.gdpr_service import erase_workspace

    try:
        result = erase_workspace(db, ctx.workspace_id, requested_by=_actor_ref(db, ctx))
    except Exception:
        # CodeQL py/stack-trace-exposure: the service's own exception text (a DB
        # error, a store's internals) must never reach this irreversible-erase
        # response; it is already logged with its trace.
        logger.exception("[gdpr] erase_workspace failed for ws=%s", ctx.workspace_id)
        raise HTTPException(status_code=500, detail="Workspace erasure failed") from None
    return erasure_answer([result])  # #1442: an incomplete erasure is a 503 the caller retries


_PUBLIC_SQL_COUNTS = (
    "workspace_row_deleted",
    "s3_objects_deleted",
    "s3_errors",
    "s3_vectors_deleted",
    "s3_vectors_errors",
    "local_files_deleted",
    "local_file_errors",
)


def public_erasure(result: Dict[str, Any]) -> Dict[str, Any]:
    """An erasure's result as a route answers it: the counts, what failed and whether it is
    complete; never an exception's text or an internal sign-in id."""
    # A purge's own reasons for stopping pass as they are; any other is "failed" to the caller,
    # the detail being in the server log (workspace_purge logs it).
    from services.legal_holds import UNDER_LEGAL_HOLD
    from services.products import OWNS_A_PRODUCT
    from services.workspace_purge import (
        MEMORY_ERASE_FAILED,
        NOT_SOFT_DELETED,
        S3_DELETE_FAILED,
        SQL_DELETE_FAILED,
        WORKSPACE_NOT_FOUND,
    )
    from services.workspace_purge_stores import (
        LOCAL_DELETE_FAILED,
        S3_VECTORS_DELETE_FAILED,
    )

    sql = result.get("sql") or {}
    reason = sql.get("skipped_reason")
    public_sql = {key: sql.get(key) for key in _PUBLIC_SQL_COUNTS}
    public_sql["rows_deleted"] = {str(t): int(n) for t, n in (sql.get("rows_deleted") or {}).items()}
    public_reasons = (
        WORKSPACE_NOT_FOUND,
        NOT_SOFT_DELETED,
        MEMORY_ERASE_FAILED,
        S3_DELETE_FAILED,
        S3_VECTORS_DELETE_FAILED,
        LOCAL_DELETE_FAILED,
        SQL_DELETE_FAILED,
        OWNS_A_PRODUCT,
        UNDER_LEGAL_HOLD,
    )
    public_sql["skipped_reason"] = None if reason is None else (reason if reason in public_reasons else "failed")
    return {
        "workspace_id": str(result.get("workspace_id")), "erased_at": result.get("erased_at"),
        "requested_by": result.get("requested_by"), "sql": public_sql,
        "derived": dict(result.get("derived") or {}), "failed": list(result.get("failed") or []),
        "complete": bool(result.get("complete")),
        "held": bool(result.get("held")), "reference": result.get("reference"),
    }


def erasure_answer(results: List[Dict[str, Any]]) -> Any:
    """What an erase route answers (#1442): one workspace's result as it is, several as
    ``{"complete", "workspaces"}``. An erasure that is not complete is a 503 carrying that
    answer, so the caller (Shopify's ``shop/redact`` retries) asks again; the workspace is
    already closed, and the retry finds it and finishes the job. One that waits for a legal hold is a 202:
    asking again would not help, and it is done once the hold is lifted (PRD-313 US-303)."""
    public = [public_erasure(r) for r in results]
    answer = public[0] if len(public) == 1 else {
        "complete": all(r["complete"] for r in public), "workspaces": public,
    }
    if any(not (r["complete"] or r["held"]) for r in public):
        raise HTTPException(status_code=503, detail=answer)
    if not answer["complete"]:
        return JSONResponse(status_code=202, content=answer)
    return answer


@router.post("/erase-subject", dependencies=[Depends(STEP_UP_ADMIN)])
def erase_subject(
    body: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Any:
    """Erase a single data subject's data within this workspace where a subject
    tag exists (PRD-196 S6 made field + durable real deletes). Stores lacking a
    subject tag (SQL) are reported in ``gaps``; pre-tag rows in ``untagged_history``.

    Body: ``{"subject_id": "<id>"}``. This is the platform entrypoint the Shopify
    ``customers/redact`` webhook calls (the Remix handler itself is out of scope
    for this repo — flagged for the Shopify pod).
    """
    subject_id = str(body.get("subject_id") or "").strip()
    if not subject_id:
        raise HTTPException(status_code=422, detail="subject_id is required")
    from services.gdpr_service import erase_data_subject

    try:
        result = erase_data_subject(
            db, workspace_id=ctx.workspace_id, subject_id=subject_id, requested_by=_actor_ref(db, ctx)
        )
    except Exception:
        # CodeQL py/stack-trace-exposure: see erase_my_workspace above.
        logger.exception("[gdpr] erase_data_subject failed for ws=%s", ctx.workspace_id)
        raise HTTPException(status_code=500, detail="Subject erasure failed") from None
    return JSONResponse(status_code=202, content=result) if result["held"] else result
