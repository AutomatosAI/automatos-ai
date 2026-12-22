"""PRD-196 (P2-15) — the governance operator surface router.

One router for the whole governance pillar's read/write surface — audit-log
view + on/off status (S3), policy posture + budget editors (S4) — all gated by
the canonical ``require_workspace_admin`` (PRD-185 S12), Gerard's locked read
posture (196 Q2): the whole Governance tab is workspace-admin-only.

Grants stay on ``api.approval_grants`` and GDPR on ``api.gdpr`` — this router is
the audit/status/policy/budget half. Every read is ``ctx.workspace_id``-scoped,
fail-closed: the workspace filter is applied from the request context, NEVER
from a caller-supplied parameter, so no params can surface another tenant's rows.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import get_db
from core.models.approval_grants import ApprovalGrant
from core.workspaces import audit_failures
from core.workspaces.audit import AuditLog
from modules.policy.budget import load_budget, set_budget
from modules.policy.flag import policy_plane_enabled
from modules.policy.policy_document import load_policy_document, set_policy_document
from services.audit_view import Filters, erased_beside, page, who

logger = logging.getLogger(__name__)

# The whole surface is workspace-admin-only (Gerard's 196 Q2 read posture).
router = APIRouter(
    prefix="/api/v1/governance",
    tags=["governance"],
    dependencies=[Depends(require_workspace_admin)],
)

MAX_INTEGER = 2**31 - 1  # what an id's column holds
# Text that a column can hold: PostgreSQL refuses a NUL.
_Words = Annotated[Optional[str], Query(max_length=255, pattern=r"^[^\x00]*$")]

# The policy-verdict look-back for the status tile's verdict counts.
_STATUS_WINDOW_DAYS = 30

# The only budget keys the editor accepts (governance-policy §B.1 / budget.py).
_BUDGET_KEYS = frozenset({"max_cost_usd", "max_total_tokens", "window"})


def _audit_governance(db: Session, ctx: RequestContext, action: str, details: Dict[str, Any]) -> None:
    """Record a governance config change so it shows up in the audit view."""
    try:
        from core.workspaces.audit import AuditService

        AuditService(db).log(
            workspace_id=str(ctx.workspace_id),
            user_id=None,  # the signed-in caller, filled in by the writer
            action=action,
            resource_type="workspace",
            resource_id=str(ctx.workspace_id),
            details=details,
        )
    except Exception:
        logger.warning("[governance] audit failed for %s", action, exc_info=True)


def _parse_dt(value: Optional[str], field: str) -> Optional[datetime]:
    """Parse an ISO-8601 datetime filter, surfacing a bad value as 422. The answer is in UTC and says no time zone, as
    the column does: the database would compare another in the time zone of its session."""
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return moment.astimezone(timezone.utc).replace(tzinfo=None) if moment.tzinfo else moment
    except (ValueError, AttributeError, TypeError, OverflowError):
        raise HTTPException(status_code=422, detail=f"invalid {field} datetime: {value!r}")


def _retention_status() -> Dict[str, Any]:
    """Report the effective audit-retention window through the canonical S5
    reader (floor-enforced). Resilient before S5 lands: reports ``configured``
    false rather than inventing a number."""
    try:
        from services.audit_retention import (
            AUDIT_RETENTION_FLOOR_DAYS,
            effective_retention_days,
        )

        return {
            "retention_days": effective_retention_days(),
            "floor_days": AUDIT_RETENTION_FLOOR_DAYS,
            "configured": True,
        }
    except Exception:
        return {"retention_days": None, "floor_days": None, "configured": False}


@router.get("/audit-log")
def get_audit_log(
    action_prefix: _Words = None,
    actor_type: _Words = None,
    person: Annotated[Optional[int], Query(ge=1, le=MAX_INTEGER)] = None,
    agent: Annotated[Optional[int], Query(ge=1, le=MAX_INTEGER)] = None,
    resource_type: _Words = None,
    resource_id: _Words = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0, le=MAX_INTEGER),
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Read this workspace's audit log, newest first, paginated + filterable.

    FAIL-CLOSED tenancy: the ``workspace_id`` filter comes from ``ctx``, never
    from a parameter — no combination of filters can return another workspace's
    rows. ``person`` and ``agent`` are who did it; ``resource_type`` and
    ``resource_id`` are what it was done to, so the two together are one thing's
    history. ``total`` stops counting at ``MAX_COUNTED`` + 1. ``erased_beside`` is
    how many rows about that kind of thing no longer say which one it was.
    """
    filters = Filters(
        action_prefix=action_prefix, actor_type=actor_type, person=person, agent=agent, resource_type=resource_type,
        resource_id=resource_id, since=_parse_dt(since, "since"), until=_parse_dt(until, "until"),
    )
    rows, total = page(db, ctx.workspace_id, filters, limit, offset)
    return {"rows": rows, "total": total, "limit": limit, "offset": offset,
            "erased_beside": erased_beside(db, ctx.workspace_id, filters)}


@router.get("/audit-log/who")
def get_audit_log_who(
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The people and agents of this workspace, to filter its audit log by."""
    return who(db, ctx.workspace_id)


def _rows_lost(db: Session, workspace_id: Any, since: datetime) -> int:
    """How many audit rows of the workspace could not be written since ``since`` (PRD-313 US-101): those
    its ``audit:write_failed`` rows count, and those this worker has not recorded yet."""
    rows = (
        db.query(AuditLog.details)
        .filter(
            AuditLog.workspace_id == workspace_id,
            AuditLog.action == audit_failures.WRITE_FAILED,
            AuditLog.created_at >= since,
        )
        .all()
    )
    recorded = sum(int((details or {}).get("rows_lost") or 0) for (details,) in rows)
    return recorded + audit_failures.held(str(workspace_id))


@router.get("/status")
def get_status(
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The honest governance status: is the policy plane enforcing, how many
    grants sit in each state, the recent policy-verdict counts, and the audit
    retention window. An OFF plane reports ``enforcing: false`` loudly — the
    operator is never falsely reassured (governance-policy §I.5)."""
    try:
        enforcing = bool(policy_plane_enabled())
    except Exception:
        enforcing = False

    grant_rows = (
        db.query(ApprovalGrant.status, func.count(ApprovalGrant.id))
        .filter(ApprovalGrant.workspace_id == ctx.workspace_id)
        .group_by(ApprovalGrant.status)
        .all()
    )
    by_status = {status: int(count) for status, count in grant_rows}

    since = datetime.now(timezone.utc) - timedelta(days=_STATUS_WINDOW_DAYS)
    verdict_rows = (
        db.query(AuditLog.action, func.count(AuditLog.id))
        .filter(
            AuditLog.workspace_id == ctx.workspace_id,
            AuditLog.action.like("policy:%"),
            AuditLog.created_at >= since,
        )
        .group_by(AuditLog.action)
        .all()
    )
    by_action = {action: int(count) for action, count in verdict_rows}

    return {
        "policy_plane": {"enforcing": enforcing},
        "grants": {"by_status": by_status, "total": sum(by_status.values())},
        "audit": {
            "policy_verdicts": {"total": sum(by_action.values()), "by_action": by_action},
            "window_days": _STATUS_WINDOW_DAYS,
            "rows_lost": _rows_lost(db, ctx.workspace_id, since),
        },
        "retention": _retention_status(),
    }


# ===========================================================================
# S4 — policy posture + budget editors (write the config the PRD-192 gate reads)
# ===========================================================================

@router.get("/policy")
def get_policy(
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """This workspace's policy posture (Balanced/Strict/Permissive), per-risk
    ``route_overrides``, and ``agents_inherit_admin``. Fail-safe to Balanced."""
    return load_policy_document(db, ctx.workspace_id).audit_snapshot()


@router.put("/policy")
def put_policy(
    body: Dict[str, Any] = Body(default_factory=dict),
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Set the policy posture / overrides / inherit-admin. Invalid posture or
    override map surfaces as 422 (from ``set_policy_document``'s own validation).
    The change only becomes user-visible when the plane is enforcing (S3 tile)."""
    inherit = body.get("agents_inherit_admin")
    if inherit is not None and not isinstance(inherit, bool):
        raise HTTPException(status_code=422, detail="agents_inherit_admin must be a boolean")
    overrides = body.get("route_overrides")
    if overrides is not None and not isinstance(overrides, dict):
        raise HTTPException(status_code=422, detail="route_overrides must be an object")
    try:
        doc = set_policy_document(
            db,
            ctx.workspace_id,
            posture=body.get("posture"),
            agents_inherit_admin=inherit,
            route_overrides=overrides,
        )
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc))
    db.commit()
    # ``governance:`` namespace (not ``policy:``) so a config change is NOT
    # counted as a policy verdict in /status, but is still auditable.
    _audit_governance(db, ctx, "governance:policy_updated", doc.audit_snapshot())
    return doc.audit_snapshot()


@router.get("/budget")
def get_budget(
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """This workspace's spend/token ceiling under ``plan_limits.budget`` (empty
    ⇒ no ceiling; the gate is inert)."""
    return load_budget(db, ctx.workspace_id)


@router.put("/budget")
def put_budget(
    body: Dict[str, Any] = Body(default_factory=dict),
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Set the budget ceiling. Only the documented keys are accepted
    (``max_cost_usd`` ≥ 0, ``max_total_tokens`` int ≥ 0, ``window`` ∈
    day|month|all); anything else is 422. Lands under ``plan_limits.budget`` —
    no new column."""
    unknown = set(body) - _BUDGET_KEYS
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown budget keys: {sorted(unknown)}")
    try:
        budget = set_budget(
            db,
            ctx.workspace_id,
            max_cost_usd=body.get("max_cost_usd"),
            max_total_tokens=body.get("max_total_tokens"),
            window=body.get("window"),
        )
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc))
    db.commit()
    _audit_governance(db, ctx, "governance:budget_updated", budget)
    return budget
