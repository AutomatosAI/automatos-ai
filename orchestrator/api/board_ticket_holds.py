"""Approve on a ticket held for a person's approval gives that approval (18 Dec 2026).

A workspace policy such as "Ask before a Mission runs, or a ticket an agent or a key filed" parks a
ticket ``blocked`` with a pending approval grant whose subject is the ticket ("Awaiting human
approval (grant #N): …"). The board's Approve on that ticket answered 422 ("it is waiting for something before it can go on"), so
the owner approved the ticket and then had to grant the same hold again in Governance. A person's
Approve now gives the ticket's pending approval grants through the one path ``POST
/approval-grants/{id}/grant`` takes (``api.approval_grants.give_the_approval``), so the ticket runs.

- Only a person's request (``done_needs_an_artifact.a_persons_request``: a Clerk sign-in or a paired
  phone or browser). Auto, an agent, an in-process call and every key are refused and nothing is
  given: an agent never approves its own work through a ticket's Approve.
- Each grant is checked as ``/grant`` checks it (``require_grant_answerer``, then
  ``answered_by_its_asker``), every one before any is given.
- Only grants of kind ``approval`` whose subject is this ticket, pending, in the caller's workspace.
  A question held on the ticket is answered, never approved: a 422 that says to answer it.
- A ticket held by nothing pending keeps Approve's other answers (``board_card_moves``).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from core.models.approval_grants import KIND_QUESTION, SUBJECT_BOARD_TASK, ApprovalGrant, GrantStatus

ONLY_A_PERSON = ("{label} is waiting for a person's approval ({grants}). Only a person can give it, on the board, "
                 "in Governance or in Automatos Go. Nothing was approved.")
ANSWER_ITS_QUESTION = ("{label} is waiting on a question ({grants}): answer it in Questions. Approve does not "
                       "answer a question, so nothing was approved.")
APPROVED_AND_RUNS = "{label} is approved ({grants}) and runs now."
APPROVED_BUT_WAITS = ("{label} is approved ({grants}), but it did not start: it is {column}. "
                      "Run now starts it.")
APPROVED_NO_AGENT = "{label} is approved ({grants}), but no agent is on it: assign one and it runs."
# A ticket that is on its way once its hold is given (the dispatcher claims only an assigned agent's).
STARTED = ("assigned", "in_progress")


def pending_holds(db: Session, workspace_id: Any, task_id: int) -> List[ApprovalGrant]:
    """The pending grants whose subject is ticket ``task_id`` in ``workspace_id``, oldest first."""
    return (
        db.query(ApprovalGrant)
        .filter(ApprovalGrant.workspace_id == workspace_id,
                ApprovalGrant.subject_type == SUBJECT_BOARD_TASK,
                ApprovalGrant.subject_id == str(task_id),
                ApprovalGrant.status == GrantStatus.PENDING.value)
        .order_by(ApprovalGrant.id)
        .all()
    )


def _numbers(grants: List[ApprovalGrant]) -> str:
    return ", ".join(f"grant #{grant.id}" for grant in grants)


def _may_give(db: Session, ctx: Any, grants: List[ApprovalGrant]) -> None:
    """The ``/grant`` route's own checks, for every grant before any is given: 403 otherwise."""
    from core.auth.workspace_admin import require_grant_answerer
    from services.rooms.approvals import answered_by_its_asker

    for grant in grants:
        checked = require_grant_answerer(grant.id, ctx=ctx, db=db)
        answered_by_its_asker(grant.id, ctx=checked, db=db)


def _refusal(db: Session, ctx: Any, task: Any, holds: List[ApprovalGrant]) -> Optional[HTTPException]:
    """Why this caller's Approve gives nothing: not a person (403), or a question holds it (422)."""
    from api.board_card_moves import label_of
    from services.done_needs_an_artifact import a_persons_request

    label = label_of(db, task, capital=True)
    if not a_persons_request(ctx):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                             detail=ONLY_A_PERSON.format(label=label, grants=_numbers(holds)))
    questions = [grant for grant in holds if grant.kind == KIND_QUESTION]
    if questions:
        return HTTPException(status_code=422,
                             detail=ANSWER_ITS_QUESTION.format(label=label, grants=_numbers(questions)))
    return None


def _what_happened(db: Session, task: Any, holds: List[ApprovalGrant]) -> str:
    """The answer's words, as the ticket stands once its holds are given."""
    from api.board_card_moves import COLUMN_WORDS, label_of

    label, grants = label_of(db, task, capital=True), _numbers(holds)
    if task.status not in STARTED:
        return APPROVED_BUT_WAITS.format(label=label, grants=grants, column=COLUMN_WORDS.get(task.status, task.status))
    if task.status == "assigned" and not task.assigned_agent_id:
        return APPROVED_NO_AGENT.format(label=label, grants=grants)
    return APPROVED_AND_RUNS.format(label=label, grants=grants)


def _keep_the_note(db: Session, task: Any, note: str) -> None:
    """Approve's note, kept on the ticket as an Approve note (#0345's), committed."""
    from services.ticket_verdict import keep_approval_note

    keep_approval_note(db, task_id=task.id, workspace_id=task.workspace_id, note=note)
    db.commit()


async def approve_its_hold(db: Session, ctx: Any, task: Any, note: str = "") -> Optional[Dict[str, Any]]:
    """A person's Approve on ``task`` held by pending approval grants: each is given as ``/grant``
    gives it, Approve's ``note`` is kept on the ticket, and the answer says what happened. None when
    nothing pending holds the ticket."""
    from api.approval_grants import give_the_approval

    holds = pending_holds(db, ctx.workspace_id, task.id)
    if not holds:
        return None
    refused = _refusal(db, ctx, task, holds)
    if refused is not None:
        raise refused
    _may_give(db, ctx, holds)
    for grant in holds:
        await give_the_approval(db, ctx, grant)
    if note:
        _keep_the_note(db, task, note)
    db.refresh(task)
    return {"success": True, "task_id": task.id, "status": task.status, "applied": True,
            "granted": [grant.id for grant in holds], "message": _what_happened(db, task, holds)}


__all__ = ["approve_its_hold", "pending_holds"]
