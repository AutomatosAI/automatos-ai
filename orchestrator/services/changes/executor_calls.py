"""PRD-316 §11: what the Executor asks for, and what it sends back.

``work_for`` answers what to draft and what is signed. ``take_draft`` keeps the exact change it wrote and puts the
approval card up. ``take_report`` keeps what it says it did. Nothing here can approve anything, and an Executor
reaches only the changes that were asked of it.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.approval_grants import SUBJECT_CHANGE_PROPOSAL, GrantStatus
from core.models.change_proposals import ChangeProposal
from core.services.approval_grants import create_grant
from modules.policy.policy_document import RISK_EXTERNAL
from services.changes import states
from services.changes.approvals import approval_id, envelope_text
from services.changes.documents import Document, DocumentError, differs_from, read_document
from services.changes.executors import executor_named, seen
from services.changes.records import (
    CONFLICT, NOT_FOUND, NO_SUCH_CHANGE, UNPROCESSABLE, ChangeProblem, asked_part, audit, change_in, grant_of, move, settle,
)

MAX_REQUESTS = 10
MAX_APPROVED = 3
ROOM_FOR_DOCUMENTS = 1_500_000  # characters in one answer, so it stays well inside what the Executor will read
MODULE_ACTOR = "module"
UNUSABLE = "invalid_proposal"
CARD_REASON = "Change {resource} with the template {template}: {risk} risk. It needs your signature."
ALREADY_DRAFTED = "This change has already been drafted."
NOT_SIGNED = "This change has not been signed, so there is nothing to report on it."
WRONG_APPROVAL = "That is not this change's approval."
NOT_WHAT_WAS_ASKED = "The Executor drafted a different {field} from the one that was asked for."


@dataclass(frozen=True)
class Caller:
    """The Executor that calls: its workspace and its key, from the request, and the name it gives itself."""

    workspace_id: Any
    executor_id: str
    api_key_id: Any


@dataclass(frozen=True)
class Report:
    """One result from the Executor."""

    grant_id: str
    status: str
    code: Optional[str]
    detail: Optional[str]
    at: int


def _by(change: ChangeProposal) -> str:
    return f"executor:{change.executor_id}"


def _nothing(hello_wanted: bool) -> Dict[str, Any]:
    return {"hello_wanted": hello_wanted, "requests": [], "approved": []}


def work_for(db: Session, caller: Caller, digest: str, *, now: datetime) -> Dict[str, Any]:
    """What this Executor has to do. One that core does not know, or that has changed, is asked for its hello first."""
    executor = executor_named(db, caller.workspace_id, caller.executor_id)
    if executor is None:
        return _nothing(hello_wanted=True)
    seen(db, executor, caller.api_key_id, now)
    if executor.hello_digest != digest:
        return _nothing(hello_wanted=True)
    if executor.hello.get("paused"):
        return _nothing(hello_wanted=False)
    return {"hello_wanted": False,
            "requests": [asked_part(change) for change in _waiting(db, caller, states.REQUESTED).limit(MAX_REQUESTS)],
            "approved": _approved(db, caller, now)}


def _waiting(db: Session, caller: Caller, state: str) -> Any:
    return (db.query(ChangeProposal)
            .filter(ChangeProposal.workspace_id == caller.workspace_id, ChangeProposal.executor_id == caller.executor_id,
                    ChangeProposal.state == state)
            .order_by(ChangeProposal.created_at))


def _collect(db: Session, change: ChangeProposal, now: datetime) -> None:
    """The Executor is being given this approval. From here on, taking it back may be too late."""
    if change.collected_at is None:
        change.collected_at = now
        audit(db, change, "change:collected", actor_type=MODULE_ACTOR)


def _approved(db: Session, caller: Caller, now: datetime) -> List[Dict[str, Any]]:
    """The signed changes whose approval still stands, oldest first. Each is held while it is handed out, so an
    approval is either taken back before this or known to have been collected."""
    ready: List[Dict[str, Any]] = []
    room = ROOM_FOR_DOCUMENTS
    for change in _waiting(db, caller, states.SIGNED).limit(MAX_APPROVED).populate_existing().with_for_update():
        grant = grant_of(db, settle(db, change, now, locked=True))
        if change.state != states.SIGNED or grant.status != GrantStatus.GRANTED.value:
            continue
        room -= len(change.document)
        if ready and room < 0:
            break
        _collect(db, change, now)
        ready.append({"change_id": str(change.id), "grant_id": approval_id(change.id), "document": change.document,
                      "envelope": envelope_text(change.payload, [s["entry"] for s in change.signatures])})
    return ready


def _change_of(db: Session, caller: Caller, change_id: Any, now: datetime) -> ChangeProposal:
    """The change, held for writing, when it was asked of this Executor."""
    executor = executor_named(db, caller.workspace_id, caller.executor_id)
    if executor is None:
        raise ChangeProblem(NOT_FOUND, NO_SUCH_CHANGE)
    seen(db, executor, caller.api_key_id, now)
    change = change_in(db, caller.workspace_id, change_id, now=now, lock=True)
    if change.executor_id != caller.executor_id:
        raise ChangeProblem(NOT_FOUND, NO_SUCH_CHANGE)
    return change


def _sync_pdlc_releases(db: Session, change: ChangeProposal, now: datetime) -> None:
    from services.pdlc.release_state import try_sync_releases_for_proposal

    try_sync_releases_for_proposal(db, change.workspace_id, change.id, now=now)


def _refuse(db: Session, change: ChangeProposal, code: str, detail: str, now: datetime) -> ChangeProposal:
    move(change, states.REFUSED, by=_by(change), now=now, code=code, detail=detail)
    audit(db, change, "change:not_drafted", actor_type=MODULE_ACTOR, code=code, detail=detail)
    _sync_pdlc_releases(db, change, now)
    return change


def take_refusal(db: Session, caller: Caller, change_id: Any, refused: Mapping[str, str], *,
                 now: datetime) -> ChangeProposal:
    """The Executor would not draft it: the ticket says why, and nobody is asked to approve anything."""
    change = _change_of(db, caller, change_id, now)
    if change.state == states.REFUSED:
        return change
    if change.state != states.REQUESTED:
        raise ChangeProblem(CONFLICT, ALREADY_DRAFTED)
    return _refuse(db, change, refused["code"], refused["detail"], now)


def take_draft(db: Session, caller: Caller, change_id: Any, text: str, *, now: datetime) -> Tuple[ChangeProposal, bool]:
    """Keep the exact change and put its approval card up; and whether this call did, so people are told once. A
    document that can't be used ends the change here, so the Executor does not send it again in every pass."""
    change = _change_of(db, caller, change_id, now)
    try:
        document = read_document(text)
    except DocumentError as exc:
        document, problem = None, str(exc)
    else:
        field = differs_from(document, change.asked)
        problem = NOT_WHAT_WAS_ASKED.format(field=field) if field else None
    if change.state != states.REQUESTED:
        if document is not None and change.document_hash == document.hash:
            return change, False
        raise ChangeProblem(CONFLICT, ALREADY_DRAFTED)
    if problem is not None:
        return _refuse(db, change, UNUSABLE, problem, now), False
    _keep(db, change, document, now)
    return change, True


def _keep(db: Session, change: ChangeProposal, document: Document, now: datetime) -> None:
    change.document, change.document_hash, change.risk = document.text, document.hash, document.risk
    grant = create_grant(
        db, change.workspace_id, subject_type=SUBJECT_CHANGE_PROPOSAL, subject_id=str(change.id),
        risk_tier=RISK_EXTERNAL, agent_id=change.asked_by_agent, now=now,
        reason=CARD_REASON.format(resource=change.asked["resource"], template=change.asked["template"], risk=document.risk),
        details={"change_id": str(change.id), "board_task_id": change.task_id, "needs_signature": True,
                 "risk": document.risk},
    )
    change.approval_grant_id = grant.id
    move(change, states.DRAFTED, by=_by(change), now=now)
    audit(db, change, "change:drafted", actor_type=MODULE_ACTOR, risk=document.risk, approval=grant.id)
    _sync_pdlc_releases(db, change, now)


def take_report(db: Session, caller: Caller, change_id: Any, report: Report, *, now: datetime) -> ChangeProposal:
    """Keep what the Executor says it did. A report it has sent before, or an older one, changes nothing."""
    change = _change_of(db, caller, change_id, now)
    if report.grant_id != approval_id(change.id):
        raise ChangeProblem(CONFLICT, WRONG_APPROVAL)
    if not any(step["state"] == states.SIGNED for step in change.history):
        raise ChangeProblem(CONFLICT, NOT_SIGNED)
    if report.status not in states.REPORTED:
        raise ChangeProblem(UNPROCESSABLE, f"status must be one of {', '.join(states.REPORTED)}")
    if states.moves_on(change.state, report.status):
        move(change, report.status, by=_by(change), now=now, code=report.code, detail=report.detail)
        audit(db, change, states.REPORT_ROWS[report.status], actor_type=MODULE_ACTOR, code=report.code, detail=report.detail, at=report.at)
        _sync_pdlc_releases(db, change, now)
    return change
