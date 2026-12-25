"""What a run asks of people: a yes, a piece of work, or whether an outside change happened. One ``approval_grants`` row for
each person that is needed, so it is where people already answer things.

A card never lapses while its run waits. What it asks, of whom, and what it covers is written on it by code."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.workflow_definitions import WorkflowRun, WorkflowVersion
from core.services.approval_grants import create_grant
from services.workflow_engine import words
from services.workflow_engine.people import Members, People, addresses_in, find, person_in

APPROVAL, WORK, ASK = "approval", "work", "ask"
HAPPENED, DID_NOT = "happened", "did_not"
# The part of an approval that is there because nobody who said yes may make the change (rule 7).
PERMISSION = "permission"


ASKED = ("This approval does not take a yes from whoever asked for the run. You started it, or you turned on what starts it, or you saved the "
         "version that it runs, or it started with your ticket.")


def subject_id(run_id: UUID, step_id: str) -> str:
    return f"{run_id}:{step_id}"


def cards_of(db: Session, run: WorkflowRun, step_ids: Collection[str]) -> List[ApprovalGrant]:
    """Every card of these steps, oldest first."""
    if not step_ids:
        return []
    return db.query(ApprovalGrant).filter(
        ApprovalGrant.workspace_id == run.workspace_id, ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP,
        ApprovalGrant.subject_id.in_([subject_id(run.id, one) for one in step_ids])).order_by(ApprovalGrant.id).all()


def open_card(
    db: Session, run: WorkflowRun, step: Mapping[str, Any], sort: str, sources: Sequence[str], *, now: datetime, **details: Any,
) -> ApprovalGrant:
    """Ask. An address is turned into an account here, so that giving it to someone else later changes nothing."""
    grant = create_grant(
        db, run.workspace_id, subject_type=SUBJECT_WORKFLOW_STEP, subject_id=subject_id(run.id, step["id"]), now=now,
        reason=f"{run.title} is waiting for {words.some(sources)}.", question_md=f"{step['title']}: {run.about}",
        details={"run": str(run.id), "step": step["id"], "sort": sort, "from": list(sources), "askers": _askers(db, run),
                 "people": find(db, run.workspace_id, addresses_in(sources)), "opened": now.isoformat(), **details})
    grant.expires_at = None
    db.flush()
    return grant


def _askers(db: Session, run: WorkflowRun) -> List[int]:
    """Who asked for it: whoever started the run. When nobody did, whoever turned on what starts it, whoever saved the version, and
    whoever the ticket that started it is from."""
    if not run.because:
        return [run.started_by] if run.started_by is not None else []
    saved = db.get(WorkflowVersion, (run.definition_id, run.version))
    return sorted({one for one in (run.started_by, saved.saved_by, run.because.get("raised_by")) if one is not None})


def close(card: ApprovalGrant, why: str) -> None:
    """Nobody needs to answer it any more."""
    if card.status == GrantStatus.PENDING.value:
        card.status = GrantStatus.EXPIRED.value
        card.details = {**card.details, "closed": why}


def is_open(card: Optional[ApprovalGrant]) -> bool:
    return card is not None and card.status == GrantStatus.PENDING.value


def answered_by(card: ApprovalGrant) -> Optional[int]:
    return person_in(card.granted_by) if card.status == GrantStatus.GRANTED.value else None


def people_for(members: Members, card: ApprovalGrant) -> People:
    return People(members, card.details.get("people") or {})


def refusal(people: People, card: ApprovalGrant, person: int, said_yes: Collection[int]) -> Optional[str]:
    """Why ``person`` may not answer ``card``, or None when they may. ``said_yes``: who has already said yes in this step."""
    details: Dict[str, Any] = card.details
    stand_in = (details.get("stand_in") or {}).get("person")
    if not people.fits_any(person, details["from"]) and not (person == stand_in and people.roles.get(person)):
        return f"This is for {words.some(details['from'])}."
    if details["sort"] != APPROVAL:
        return None
    if person in details["askers"] and not details.get("asker_may"):
        return ASKED
    if person in said_yes:
        return "You have already said yes here, or turned on a standing rule that does. It needs another person."
    if details.get("needs") and not people.may(person, details["needs"]):
        return "This needs someone who may make the change themselves."
    return None


def who_may(people: People, card: ApprovalGrant, said_yes: Collection[int]) -> List[int]:
    """Everyone who can answer it today."""
    return sorted(person for person in people.roles if refusal(people, card, person, said_yes) is None)
