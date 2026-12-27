"""PRD-320 US-104: a person answers a run's card. Every route that writes a yes or a no on one comes through here.

The run's row is locked first, so two answers are taken one after the other, and none can pass between the engine's last look
and a change it makes. The caller has checked that a person made the request (``a_persons_request``), and commits. Each answer
has its audit row in the same transaction."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.workflow_definitions import OPEN_STATES, WorkflowRun, WorkflowVersion
from core.services.approval_grants import approval_values, is_authorising
from core.workspaces.audit import AuditService
from services.pdlc.approvals import get_approval_policy
from services.workflow_engine import cards, journal, standing
from services.workflow_engine.format.errors import WrongType
from services.workflow_engine.format.kinds import fit
from services.workflow_engine.format.spec import ROLES
from services.workflow_engine.marks import resource
from services.workflow_engine.people import People, members_of, subject_of

YES, NO, DONE = "yes", "no", "done"
# What each sort of card takes.
TAKES = {cards.APPROVAL: (YES, NO), cards.WORK: (DONE, NO), cards.ASK: (cards.HAPPENED, cards.DID_NOT)}
MAX_REASON = 1000


class NotYours(PermissionError):
    """This person may not answer it. The message says who may."""


class CannotAnswer(ValueError):
    """The answer does not fit the card, or comes too late."""


class NoCard(LookupError):
    """This workspace has no such card."""


def answer(
    db: Session, workspace_id: UUID, card_id: int, person: int, said: str, *, run_id: Optional[UUID] = None,
    values: Optional[Mapping[str, Any]] = None, reason: Optional[str] = None, not_an_author: bool = False,
) -> ApprovalGrant:
    card, run, people = _open(db, workspace_id, card_id, run_id)
    sort = card.details["sort"]
    if said not in TAKES[sort]:
        raise CannotAnswer("This card asks for something else. Open the run to answer it.")
    snap = cards.policy_snapshot_for_run(db, run)
    sensitivity = cards.card_sensitivity(db, run, card) if sort == cards.APPROVAL else None
    if why := cards.refusal(
        people, card, person, said_yes(db, run, card), sensitivity=sensitivity, org_lock=snap["org_lock"],
    ):
        raise NotYours(why)
    if card.status != GrantStatus.PENDING.value or run.state not in OPEN_STATES:
        raise CannotAnswer("This was already answered, or the run no longer needs it.")
    extra_details, audit_extra = _approval_posture(
        db, run, card, person, said, not_an_author=not_an_author, sensitivity=sensitivity, org_lock=snap["org_lock"],
    )
    gave = _typed(card, values) if said in (DONE, cards.HAPPENED) else {}
    now = datetime.now(timezone.utc)
    if said == NO:
        card.status, card.revoked_at, card.revoked_by = GrantStatus.DENIED.value, now, subject_of(person)
    else:
        for name, value in approval_values(card, granted_by=subject_of(person), now=now, by_the_engine=True).items():
            setattr(card, name, value)
        if "valid_for" in card.details:
            card.expires_at = now + timedelta(seconds=card.details["valid_for"])
    card.details = {**card.details, "answer": said, "gave": gave, "reason": _short(reason), **extra_details}
    return _save(db, run, card, person, _AUDIT[said], **audit_extra)


def _approval_posture(
    db: Session,
    run: WorkflowRun,
    card: ApprovalGrant,
    person: int,
    said: str,
    *,
    not_an_author: bool,
    sensitivity: Optional[str] = None,
    org_lock: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Enforce unlinked-author confirmation under Separate and record unified approval audit metadata."""
    if card.details["sort"] != cards.APPROVAL or said != YES:
        return {}, {}
    extra: Dict[str, Any] = {}
    audit_extra: Dict[str, Any] = {}
    unlinked = card.details.get("unlinked_authors") or ()
    effective_asker_may = cards.effective_card_asker_may(card.details, sensitivity=sensitivity, org_lock=org_lock)
    if unlinked and not effective_asker_may:
        if not not_an_author:
            names = ", ".join(str(a) for a in unlinked)
            raise CannotAnswer(f"Confirm that you are not any of the unlinked authors ({names}) before approving.")
        extra["confirmed_not_author"] = True
        audit_extra["confirmed_not_author"] = True
    policy = card.details.get("policy_at_time") or get_approval_policy(db, run.workspace_id)["policy"]
    org_lock_enforced = cards.card_org_lock_enforced(card.details, sensitivity=sensitivity, org_lock=org_lock)
    approval_mode = "hitl" if effective_asker_may else "independent"
    self_approved = person in (card.details.get("askers") or ())
    extra["approval_mode"] = approval_mode
    extra["policy_at_time"] = policy
    extra["org_lock_enforced"] = org_lock_enforced
    if sensitivity:
        extra["step_sensitivity"] = sensitivity
        audit_extra["step_sensitivity"] = sensitivity
    if self_approved:
        extra["self_approved"] = True
    audit_extra["approval_mode"] = approval_mode
    audit_extra["policy_at_time"] = policy
    audit_extra["org_lock_enforced"] = org_lock_enforced
    audit_extra["self_approved"] = self_approved
    return extra, audit_extra


_AUDIT = {
    YES: "workflow_run:approved", NO: "workflow_run:refused", DONE: "workflow_run:step_done",
    cards.HAPPENED: "workflow_run:said_it_happened", cards.DID_NOT: "workflow_run:said_it_did_not",
}


def take_back(db: Session, workspace_id: UUID, card_id: int, person: int, *, run_id: Optional[UUID] = None) -> ApprovalGrant:
    """Withdraw a yes: one's own, or anyone's for an owner or admin. The run asks for it again. A change that was already
    made stays made."""
    card, run, people = _open(db, workspace_id, card_id, run_id)
    if cards.answered_by(card) != person and not _is_admin(people, person):
        raise NotYours("Only the person who said yes, or an owner or admin, can take it back.")
    if card.details["sort"] != cards.APPROVAL or card.status != GrantStatus.GRANTED.value or run.state not in OPEN_STATES:
        raise CannotAnswer("There is no yes here to take back.")
    card.status, card.revoked_at, card.revoked_by = GrantStatus.REVOKED.value, datetime.now(timezone.utc), subject_of(person)
    step_id = card.details["step"]
    still_to_come = [one for one in card.details["covers"] if journal.entry(run, one["step"]).get("state") not in journal.OVER]
    if journal.entry(run, step_id).get("state") == journal.DONE and still_to_come:
        journal.write(run, step_id, state=journal.WAITING, why="A yes was taken back", since=card.revoked_at.isoformat())
    return _save(db, run, card, person, "workflow_run:approval_taken_back")


def name_stand_in(
    db: Session, workspace_id: UUID, card_id: int, person: int, stand_in: int, reason: str, *, run_id: Optional[UUID] = None,
) -> ApprovalGrant:
    """An owner or admin lets someone else answer for a named person who is away."""
    card, run, people = _open(db, workspace_id, card_id, run_id)
    if not _is_admin(people, person):
        raise NotYours("Only an owner or admin can name a stand-in.")
    if stand_in == person:
        raise NotYours("You cannot name yourself.")
    snap = cards.policy_snapshot_for_run(db, run)
    sensitivity = cards.card_sensitivity(db, run, card) if card.details["sort"] == cards.APPROVAL else None
    effective_asker_may = cards.effective_card_asker_may(card.details, sensitivity=sensitivity, org_lock=snap["org_lock"])
    if person in card.details["askers"] and card.details["sort"] == cards.APPROVAL and not effective_asker_may:
        raise NotYours("You asked for this run, so someone else must name a stand-in for this approval.")
    if stand_in in card.details["askers"] and card.details["sort"] == cards.APPROVAL and not effective_asker_may:
        raise NotYours("This person started the run, and this approval does not take their yes.")
    if not card.details.get("people") or not cards.is_open(card) or run.state not in OPEN_STATES:
        raise CannotAnswer("Only an open card that is for a named person can have a stand-in.")
    if not people.roles.get(stand_in):
        raise CannotAnswer("This person is not in the workspace.")
    if not (reason or "").strip():
        raise CannotAnswer("Say why they stand in.")
    card.details = {**card.details, "stand_in": {"person": stand_in, "by": person, "reason": _short(reason)}}
    return _save(db, run, card, person, "workflow_run:stand_in_named", stand_in=stand_in)


def may_answer(db: Session, workspace_id: UUID, card: ApprovalGrant, person: int) -> bool:
    run = db.get(WorkflowRun, UUID(card.details["run"]))
    if run is None:
        return False
    people = cards.people_for(members_of(db, workspace_id, person), card)
    snap = cards.policy_snapshot_for_run(db, run)
    sensitivity = cards.card_sensitivity(db, run, card) if card.details["sort"] == cards.APPROVAL else None
    return cards.refusal(
        people, card, person, said_yes(db, run, card), sensitivity=sensitivity, org_lock=snap["org_lock"],
    ) is None


def said_yes(db: Session, run: WorkflowRun, card: ApprovalGrant) -> Set[int]:
    """Whose yes in the same step counts now. One that has run out can be given again by the same person."""
    if card.details["sort"] != cards.APPROVAL:
        return set()
    others = [one for one in cards.cards_of(db, run, [card.details["step"]]) if one.id != card.id]
    return standing.turned_on_by(db, run.workspace_id, card.details.get("rules") or ()) | {by for one in others if is_authorising(one) and (by := cards.answered_by(one)) is not None}


def _open(db: Session, workspace_id: UUID, card_id: int, run_id: Optional[UUID]) -> Tuple[ApprovalGrant, WorkflowRun, People]:
    """The card (of this run, when the caller names one), its run with the row locked, and the workspace's people as they are now."""
    query = db.query(ApprovalGrant).filter(ApprovalGrant.id == card_id, ApprovalGrant.workspace_id == workspace_id,
                                           ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP)
    card = query.first()
    if card is None or run_id is not None and card.details["run"] != str(run_id):
        raise NoCard("There is no such card here.")
    run = db.query(WorkflowRun).filter(WorkflowRun.id == UUID(card.details["run"]), WorkflowRun.workspace_id == workspace_id
                                       ).populate_existing().with_for_update().one()
    db.refresh(card)
    return card, run, cards.people_for(members_of(db, workspace_id), card)


def _is_admin(people: People, person: int) -> bool:
    return people.fits(person, f"role:{ROLES[1]}")


def _typed(card: ApprovalGrant, values: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    wanted, given = card.details.get("gives") or {}, values or {}
    if set(wanted) != set(given):
        needed: List[str] = [name for name in wanted if name not in given] or [name for name in given if name not in wanted]
        raise CannotAnswer(f"This step asks for exactly: {', '.join(wanted) or 'nothing'}. Look at {needed[0]}.")
    try:
        return {name: fit(given[name], kind, name) for name, kind in wanted.items()}
    except WrongType as problem:
        raise CannotAnswer(f"{problem}.") from problem


def _short(reason: Optional[str]) -> Optional[str]:
    return reason.strip()[:MAX_REASON] or None if reason else None


def _save(db: Session, run: WorkflowRun, card: ApprovalGrant, person: int, action: str, **details: Any) -> ApprovalGrant:
    run.look_again_at = None
    version = db.get(WorkflowVersion, (run.definition_id, run.version))
    AuditService(db).add(run.workspace_id, person, action, **resource(run), details={
        "step": card.details["step"], "card": card.id, "version": run.version, "digest": version.digest,
        "covers": card.details.get("covers"), "reason": card.details.get("reason"), **details})
    db.flush()
    return card
