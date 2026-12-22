"""PRD-316 §5: one change's row, read and moved.

Every read goes through ``settle``. A change ends when its approval card is declined or taken back, or when time
runs out, and that can happen on any screen or channel: reading the card's row each time means none of them has to
know about changes. Nothing here commits; the caller's one commit writes the change and its audit row together.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.models.change_proposals import ChangeProposal
from core.services.approval_grants import expire_pending_grants, is_lapsed
from core.workspaces.audit import AuditService
from services.changes import states

NOT_FOUND, FORBIDDEN, CONFLICT, UNPROCESSABLE = 404, 403, 409, 422
NO_SUCH_CHANGE = "There is no such change in this workspace."
TAKEN_BACK = "The approval was declined or taken back before the change was applied."
NOT_IN_TIME = "Not applied in time. Nothing was changed; ask for the change again."
NOBODY_SIGNED = "Nobody signed this change in time. Ask for it again if it is still wanted."
AUDIT_RESOURCE = "change_proposal"
SYSTEM = "system"


class ChangeProblem(Exception):
    """A refusal with the status and the sentence a caller answers with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


def utc_now() -> datetime:
    """Now, with its timezone."""
    return datetime.now(timezone.utc)


def as_uuid(value: Any) -> Optional[UUID]:
    """``value`` as a UUID, or None."""
    try:
        return value if isinstance(value, UUID) else UUID(str(value))
    except ValueError:
        return None


def audit(db: Session, change: ChangeProposal, action: str, *, user_id: Optional[int] = None,
          actor_type: str = "user", **details: Any) -> None:
    """Add the change's audit row to the caller's transaction."""
    AuditService(db).add(
        str(change.workspace_id), user_id, f"change:{action}", actor_type=actor_type, resource_type=AUDIT_RESOURCE,
        resource_id=str(change.id), resource_name=change.asked.get("template"),
        details={"state": change.state, "ticket": change.asked.get("ticket"), "document_hash": change.document_hash,
                 "executor": change.executor_id, **details},
    )


def move(change: ChangeProposal, state: str, *, by: str, now: datetime, code: Optional[str] = None,
         detail: Optional[str] = None) -> None:
    """Put the change in ``state`` and add the step to its history."""
    step = {"state": state, "at": now.isoformat(), "by": by, "code": code, "detail": detail}
    change.state, change.outcome_code, change.outcome_detail = state, code, detail
    change.history = [*(change.history or []), step]


def grant_of(db: Session, change: ChangeProposal) -> Optional[ApprovalGrant]:
    """The change's approval card, in its own workspace."""
    if change.approval_grant_id is None:
        return None
    return (db.query(ApprovalGrant)
            .filter(ApprovalGrant.id == change.approval_grant_id, ApprovalGrant.workspace_id == change.workspace_id)
            .first())


def forget_signatures(change: ChangeProposal) -> None:
    """Drop a half-signed approval that ran out: the first person signs again."""
    change.payload, change.signatures, change.approval_ends_at = None, [], None


def settle(db: Session, change: ChangeProposal, now: datetime) -> ChangeProposal:
    """End the change if its card was declined or its time ran out. Otherwise it is left as it is."""
    if change.state not in (states.DRAFTED, states.SIGNED):
        return change
    grant = grant_of(db, change)
    if grant is None or grant.status in (GrantStatus.DENIED.value, GrantStatus.REVOKED.value):
        by = (grant.revoked_by if grant is not None else None) or SYSTEM
        move(change, states.DECLINED, by=by, now=now, detail=TAKEN_BACK)
        return change
    ran_out = change.approval_ends_at is not None and now.timestamp() >= change.approval_ends_at
    if change.state == states.SIGNED:
        if ran_out:
            move(change, states.EXPIRED, by=SYSTEM, now=now, detail=NOT_IN_TIME)
        return change
    if is_lapsed(grant, now=now) or grant.status == GrantStatus.EXPIRED.value:
        expire_pending_grants(db, change.workspace_id, [grant.id], revoked_by=SYSTEM, now=now)
        move(change, states.EXPIRED, by=SYSTEM, now=now, detail=NOBODY_SIGNED)
    elif ran_out:
        forget_signatures(change)
    return change


def change_in(db: Session, workspace_id: Any, change_id: Any, *, now: datetime, lock: bool = False) -> ChangeProposal:
    """The workspace's change ``change_id``, settled; ``lock`` holds its row until the caller commits."""
    key = as_uuid(change_id)
    query = db.query(ChangeProposal).filter(ChangeProposal.id == key, ChangeProposal.workspace_id == workspace_id)
    change = (query.with_for_update() if lock else query).first() if key is not None else None
    if change is None:
        raise ChangeProblem(NOT_FOUND, NO_SUCH_CHANGE)
    return settle(db, change, now)


def changes_on(db: Session, workspace_id: Any, task_id: int, *, now: datetime) -> List[ChangeProposal]:
    """A ticket's changes, newest first, each settled."""
    rows = (db.query(ChangeProposal)
            .filter(ChangeProposal.workspace_id == workspace_id, ChangeProposal.task_id == task_id)
            .order_by(ChangeProposal.created_at.desc()).all())
    return [settle(db, change, now) for change in rows]


def asked_part(change: ChangeProposal) -> Dict[str, Any]:
    """What was asked for, as the Executor reads it (§11.1)."""
    return {"change_id": str(change.id), **change.asked}
