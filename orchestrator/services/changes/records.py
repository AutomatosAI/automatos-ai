"""PRD-316 §5: one change's row, read and moved.

Every read goes through ``settle``. A change ends when its approval card is declined or taken back, or when time
runs out, and that can happen on any screen or channel: reading the card's row each time means none of them has to
know about changes. Nothing here commits; the caller's one commit writes the change and its audit row together.

A read takes no lock until it finds something to write. Then ``settle`` locks the row, reads it again and decides
again: the Executor's report, or a signature, may have been written in between, and must never be written over.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.approval_grants import SUBJECT_CHANGE_PROPOSAL, ApprovalGrant, GrantStatus
from core.models.change_proposals import ChangeProposal
from core.services.approval_grants import expire_pending_grants, is_lapsed
from core.workspaces.audit import AuditService
from services.changes import states

NOT_FOUND, FORBIDDEN, CONFLICT, UNPROCESSABLE = 404, 403, 409, 422
NO_SUCH_CHANGE = "There is no such change in this workspace."
DECLINED = "Declined. Nothing was applied."
TAKEN_BACK = "The approval was taken back. Nothing was applied."
TAKEN_BACK_LATE = ("The approval was taken back after the Executor had collected it, so the change may still be applied. "
                   "This change says so if it is.")
NOT_IN_TIME = "Not applied in time. Nothing was changed."
NOT_HEARD = ("The time ran out after the Executor had collected the approval, and it has not said what it did. Check the "
             "target before you ask again.")
NOBODY_SIGNED = "Nobody signed this change in time. Ask for it again if it is still wanted."
AUDIT_RESOURCE = "change_proposal"
SYSTEM = "system"
MAX_LISTED = 50  # the changes one ticket shows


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
    """Add the change's audit row to the caller's transaction. ``action`` is written out in full where it is given
    (PRD-313), so that a search for it finds its place."""
    AuditService(db).add(
        str(change.workspace_id), user_id, action, actor_type=actor_type, resource_type=AUDIT_RESOURCE,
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
    """The change's approval card as it is now, in its own workspace."""
    if change.approval_grant_id is None:
        return None
    return (db.query(ApprovalGrant).populate_existing()
            .filter(ApprovalGrant.id == change.approval_grant_id, ApprovalGrant.workspace_id == change.workspace_id,
                    ApprovalGrant.subject_type == SUBJECT_CHANGE_PROPOSAL)
            .first())


def forget_signatures(change: ChangeProposal) -> None:
    """Drop a half-signed approval that ran out: the first person signs again."""
    change.payload, change.signatures, change.approval_ends_at = None, [], None


def no_words(change: ChangeProposal) -> str:
    """What a change says of itself once a person said no. An approval taken back was only surely in time when the
    Executor had not collected it."""
    if change.state != states.SIGNED:
        return DECLINED
    return TAKEN_BACK if change.collected_at is None else TAKEN_BACK_LATE


def _ending(change: ChangeProposal, grant: Optional[ApprovalGrant], now: datetime) -> Optional[str]:
    """What has happened to a change that waits: its card was answered no (``DECLINED``), time ran out
    (``EXPIRED``), or a half-signed approval did (``DRAFTED``: it is signed again). None when it still waits."""
    if grant is None or grant.status in (GrantStatus.DENIED.value, GrantStatus.REVOKED.value):
        return states.DECLINED
    ran_out = change.approval_ends_at is not None and now.timestamp() >= change.approval_ends_at
    if change.state == states.SIGNED:
        return states.EXPIRED if ran_out else None
    if is_lapsed(grant, now=now) or grant.status == GrantStatus.EXPIRED.value:
        return states.EXPIRED
    return states.DRAFTED if ran_out else None


def state_now(db: Session, change: ChangeProposal, now: datetime) -> str:
    """The state ``settle`` would leave the change in, for a caller that may only read."""
    if change.state not in (states.DRAFTED, states.SIGNED):
        return change.state
    return _ending(change, grant_of(db, change), now) or change.state


def settle(db: Session, change: ChangeProposal, now: datetime, *, locked: bool = False) -> ChangeProposal:
    """End the change if its card was declined or its time ran out. Otherwise it is left as it is. ``locked`` says
    that the caller holds the row and has just read it."""
    if change.state not in (states.DRAFTED, states.SIGNED):
        return change
    grant = grant_of(db, change)
    ending = _ending(change, grant, now)
    if ending is None:
        return change
    if not locked:
        db.refresh(change, with_for_update=True)
        return settle(db, change, now, locked=True)
    if ending == states.DECLINED:
        by = (grant.revoked_by if grant is not None else None) or SYSTEM
        move(change, ending, by=by, now=now, detail=no_words(change))
    elif ending == states.DRAFTED:
        forget_signatures(change)
    elif change.state == states.SIGNED:
        move(change, ending, by=SYSTEM, now=now, detail=NOT_IN_TIME if change.collected_at is None else NOT_HEARD)
    else:
        expire_pending_grants(db, change.workspace_id, [grant.id], revoked_by=SYSTEM, now=now)
        move(change, ending, by=SYSTEM, now=now, detail=NOBODY_SIGNED)
    return change


def change_in(db: Session, workspace_id: Any, change_id: Any, *, now: datetime, lock: bool = False) -> ChangeProposal:
    """The workspace's change ``change_id``, settled; ``lock`` holds its row until the caller commits."""
    key = as_uuid(change_id)
    query = db.query(ChangeProposal).filter(ChangeProposal.id == key, ChangeProposal.workspace_id == workspace_id)
    query = query.populate_existing().with_for_update() if lock else query
    change = query.first() if key is not None else None
    if change is None:
        raise ChangeProblem(NOT_FOUND, NO_SUCH_CHANGE)
    return settle(db, change, now, locked=lock)


def changes_on(db: Session, workspace_id: Any, task_id: int, *, now: datetime) -> List[ChangeProposal]:
    """A ticket's newest changes, newest first, each settled. Oldest first is the order every caller locks in."""
    rows = (db.query(ChangeProposal)
            .filter(ChangeProposal.workspace_id == workspace_id, ChangeProposal.task_id == task_id)
            .order_by(ChangeProposal.created_at.desc()).limit(MAX_LISTED).all())
    return [settle(db, change, now) for change in reversed(rows)][::-1]


def open_changes(db: Session, workspace_id: Any, *, now: datetime, task_id: Optional[int] = None) -> List[ChangeProposal]:
    """The changes that still wait for something, oldest first: a ticket's, or the whole workspace's."""
    query = db.query(ChangeProposal).filter(ChangeProposal.workspace_id == workspace_id,
                                            ChangeProposal.state.in_(states.STILL_OPEN))
    query = query if task_id is None else query.filter(ChangeProposal.task_id == task_id)
    rows = query.order_by(ChangeProposal.created_at).all()
    return [change for change in rows if settle(db, change, now).state in states.STILL_OPEN]


def asked_part(change: ChangeProposal) -> Dict[str, Any]:
    """What was asked for, as the Executor reads it (§11.1)."""
    return {"change_id": str(change.id), **change.asked}
