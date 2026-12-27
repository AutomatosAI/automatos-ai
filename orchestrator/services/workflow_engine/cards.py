"""What a run asks of people: a yes, a piece of work, or whether an outside change happened. One ``approval_grants`` row for
each person that is needed, so it is where people already answer things.

A card never lapses while its run waits. What it asks, of whom, and what it covers is written on it by code."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core import editions
from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.pdlc_approvals import PDLC_APPROVAL_POLICIES
from core.models.workflow_definitions import WorkflowRun, WorkflowVersion
from core.services.approval_grants import create_grant
from services.pdlc.approvals import get_approval_policy, resolve_github_authors
from services.workflow_engine import words
from services.workflow_engine.approval_independence import (
    SENSITIVITY_LEVELS,
    SENSITIVITY_STANDARD,
    classify_step_sensitivity,
    is_org_locked,
    pdlc_risk_sensitivity,
    stricter_org_lock,
    stricter_sensitivity,
)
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
    askers, unlinked_authors = _askers_and_unlinked(db, run)
    card_details: Dict[str, Any] = {
        "run": str(run.id), "step": step["id"], "sort": sort, "from": list(sources), "askers": askers,
        "people": find(db, run.workspace_id, addresses_in(sources)), "opened": now.isoformat(), **details,
    }
    if unlinked_authors:
        card_details["unlinked_authors"] = unlinked_authors
    if sort == APPROVAL:
        if "policy_at_time" not in card_details:
            card_details["policy_at_time"] = _policy_for_run(db, run)
        if "approval_mode" not in card_details:
            card_details["approval_mode"] = "hitl" if card_details.get("asker_may") else "independent"
        if "org_lock_enforced" not in card_details:
            card_details["org_lock_enforced"] = False
    grant = create_grant(
        db, run.workspace_id, subject_type=SUBJECT_WORKFLOW_STEP, subject_id=subject_id(run.id, step["id"]), now=now,
        reason=f"{run.title} is waiting for {words.some(sources)}.", question_md=f"{step['title']}: {run.about}",
        details=card_details)
    grant.expires_at = None
    db.flush()
    return grant


def policy_snapshot_for_run(db: Session, run: WorkflowRun) -> Dict[str, Any]:
    """Return the approval policy snapshot captured for ``run``, always clamping to live Layer 1 org lock."""
    live_lock = editions.current().independent_approval_lock
    record = run.record if isinstance(run.record, Mapping) else {}
    snap = record.get("approval_policy_snapshot")
    if isinstance(snap, Mapping) and snap.get("policy") in PDLC_APPROVAL_POLICIES:
        return {
            **dict(snap),
            "org_lock": stricter_org_lock(snap.get("org_lock"), live_lock),
        }
    policy = _policy_for_run(db, run)
    info = get_approval_policy(db, run.workspace_id)
    # For legacy runs lacking approval_policy_snapshot, fail closed when workspace policy drifted.
    is_default = bool(info.get("is_default")) if info.get("policy") == policy else True
    snapshot = {
        "policy": policy,
        "is_default": is_default,
        "org_lock": stricter_org_lock(info.get("org_lock"), live_lock),
    }
    latest_record = run.record if isinstance(run.record, Mapping) else {}
    run.record = {**latest_record, "approval_policy": policy, "approval_policy_snapshot": snapshot}
    return snapshot


def _policy_for_run(db: Session, run: WorkflowRun) -> str:
    """Resolve the approval policy snapshotted for ``run`` so mid-run workspace changes never drift it."""
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    for entry in steps.values():
        if not isinstance(entry, Mapping):
            continue
        ans = entry.get("answer")
        if isinstance(ans, Mapping) and ans.get("policy") in PDLC_APPROVAL_POLICIES and "sensitive_approvals_needed" in ans:
            return str(ans["policy"])
    snapshotted = record.get("approval_policy")
    if isinstance(snapshotted, str) and snapshotted in PDLC_APPROVAL_POLICIES:
        return snapshotted
    policy = get_approval_policy(db, run.workspace_id)["policy"]
    run.record = {**record, "approval_policy": policy}
    return policy


def _askers_and_unlinked(db: Session, run: WorkflowRun) -> Tuple[List[int], List[str]]:
    """Who asked for it: starter, trigger metadata (when auto-started), and linked PR/commit authors."""
    because = run.because if isinstance(run.because, Mapping) else {}
    askers = {run.started_by} if run.started_by is not None else set()
    is_manual_pdlc = run.start_id is None and because.get("source") in ("pdlc_prove_pr", "pdlc_ticket_to_merge")
    is_authors_only = run.start_id is None and set(because) <= {"authors"}
    if because and not (is_manual_pdlc or is_authors_only):
        saved = db.get(WorkflowVersion, (run.definition_id, run.version))
        for one in (saved.saved_by if saved is not None else None, because.get("raised_by")):
            if one is not None:
                askers.add(one)
    raw_authors = because.get("authors")
    unlinked: List[str] = []
    if isinstance(raw_authors, (list, tuple, set)) and raw_authors:
        linked_ids, unlinked = resolve_github_authors(db, run.workspace_id, raw_authors)
        askers.update(linked_ids)
    return sorted(askers), unlinked


def askers_of(db: Session, run: WorkflowRun) -> List[int]:
    """Who asked for it: whoever started the run, plus trigger authors and linked PR/commit authors."""
    return _askers_and_unlinked(db, run)[0]


def _askers(db: Session, run: WorkflowRun) -> List[int]:
    """Who asked for it: whoever started the run, plus linked PR/commit authors (PRD-321 US-107)."""
    return askers_of(db, run)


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


def card_sensitivity(db: Session, run: WorkflowRun, card: ApprovalGrant) -> str:
    """Resolve effective sensitivity for a card, falling back to the saved workflow for legacy cards + PDLC risk."""
    stored = card.details.get("step_sensitivity")
    if isinstance(stored, str) and stored in SENSITIVITY_LEVELS:
        base = stored
    else:
        base = SENSITIVITY_STANDARD
        saved = db.get(WorkflowVersion, (run.definition_id, run.version))
        if saved is not None:
            from services.workflow_engine import store
            from services.workflow_engine.checks import checks_to_read

            body = store.body_of(saved)
            step = next((s for s in body.get("steps", ()) if s.get("id") == card.details.get("step")), None)
            if step is not None:
                base = classify_step_sensitivity(body, step, checks_to_read(db, run.workspace_id))
    return stricter_sensitivity(base, pdlc_risk_sensitivity(run.record))


def effective_card_asker_may(
    details: Mapping[str, Any], *, sensitivity: Optional[str] = None, org_lock: Optional[str] = None,
) -> bool:
    """Whether the requester may answer this approval card, re-enforcing live Layer 1 org lock."""
    if not details.get("asker_may"):
        return False
    effective = sensitivity or str(details.get("step_sensitivity") or SENSITIVITY_STANDARD)
    return not is_org_locked(effective, org_lock)


def card_org_lock_enforced(
    details: Mapping[str, Any], *, sensitivity: Optional[str] = None, org_lock: Optional[str] = None,
) -> bool:
    """Whether Layer 1 org lock applies to this card, regardless of whether requester approval was already off."""
    effective = sensitivity or str(details.get("step_sensitivity") or SENSITIVITY_STANDARD)
    return bool(details.get("org_lock_enforced")) or is_org_locked(effective, org_lock)


def refusal(
    people: People,
    card: ApprovalGrant,
    person: int,
    said_yes: Collection[int],
    *,
    sensitivity: Optional[str] = None,
    org_lock: Optional[str] = None,
) -> Optional[str]:
    """Why ``person`` may not answer ``card``, or None when they may. ``said_yes``: who has already said yes in this step."""
    details: Dict[str, Any] = card.details
    stand_in = (details.get("stand_in") or {}).get("person")
    if not people.fits_any(person, details["from"]) and not (person == stand_in and people.roles.get(person)):
        return f"This is for {words.some(details['from'])}."
    if details["sort"] != APPROVAL:
        return None
    if person in details["askers"] and not effective_card_asker_may(details, sensitivity=sensitivity, org_lock=org_lock):
        return ASKED
    if person in said_yes:
        return "You have already said yes here, or turned on a standing rule that does. It needs another person."
    if details.get("needs") and not people.may(person, details["needs"]):
        return "This needs someone who may make the change themselves."
    return None


def who_may(people: People, card: ApprovalGrant, said_yes: Collection[int]) -> List[int]:
    """Everyone who can answer it today."""
    return sorted(person for person in people.roles if refusal(people, card, person, said_yes) is None)
