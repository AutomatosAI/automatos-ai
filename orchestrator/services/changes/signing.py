"""PRD-316 §4 step 4: a person signs a change.

The browser sends the approval's exact text and what the passkey made. Before anything is kept, this checks that the
approval is for this change, that the key is this person's, and that the signature is good. The Executor checks all
of it again against its own configuration: core's yes is not enough to change anything.

Two people sign a high-risk change (as many as the Executor asks for). The second signs the text the first signed,
so both approved the same thing.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy.orm import Session

from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.models.change_proposals import ApproverKey, ChangeExecutor, ChangeProposal
from core.services.approval_grants import approval_values
from services.changes import states
from services.changes.approvals import (
    Approval, ApprovalError, Expected, approval_id, challenge_of, lifetime_for, payload_problem, read_payload, subject_of,
)
from services.changes.documents import HIGH, LOW
from services.changes.executors import executor_named
from services.changes.hello import key_in, may_approve
from services.changes.passkeys import PasskeyError, read_signature, signature_problem
from services.changes.records import CONFLICT, FORBIDDEN, UNPROCESSABLE, ChangeProblem, audit, change_in, grant_of, move

NOT_WAITING = "This change is not waiting for a signature. It is {state}."
NOT_YOUR_KEY = "That approval key is not one of yours in this workspace."
ASKED_FOR_IT = "You asked for this change, and it is {risk} risk, so someone else has to approve it."
ALREADY_SIGNED = "You have already signed this change. It needs one more person."
NOT_THE_SAME = "Someone else has signed this change first. Open it again and sign what they signed."
NOT_REGISTERED = "The Executor does not know this key yet, so it would refuse your signature."
NOT_ALLOWED = "The Executor's configuration does not let this key approve this kind of change at {risk} risk."
JUST_DECIDED = "This change was decided a moment ago. Open it again."


@dataclass(frozen=True)
class Signer:
    """The person signing, and the site they are signing on."""

    user_pk: int
    name: Optional[str]
    site: str


def signers_needed(change: ChangeProposal, executor: Optional[ChangeExecutor]) -> int:
    """How many people must sign: as many as the Executor asks for at high risk, and one otherwise."""
    if change.risk != HIGH:
        return 1
    return int((executor.hello if executor is not None else {}).get("high_risk_approvers", 2))


def why_not(change: ChangeProposal, user_pk: Optional[int]) -> Optional[str]:
    """Why this person may not sign this change, whichever key they use; None when they may."""
    if change.state != states.DRAFTED:
        return NOT_WAITING.format(state=change.state.replace("_", " "))
    if change.risk != LOW and user_pk is not None and change.asked_by_user == user_pk:
        return ASKED_FOR_IT.format(risk=change.risk)
    if any(signature["user"] == user_pk for signature in change.signatures):
        return ALREADY_SIGNED
    return None


def key_problem(change: ChangeProposal, executor: Optional[ChangeExecutor], keyid: str) -> Optional[str]:
    """Why the Executor would refuse this key for this change, as far as core knows; None when it would not."""
    known = key_in(executor.hello if executor is not None else None, keyid)
    if known is None:
        return NOT_REGISTERED
    return None if may_approve(known, change.asked["template"], change.risk) else NOT_ALLOWED.format(risk=change.risk)


def _own_key(db: Session, change: ChangeProposal, user_pk: int, keyid: str) -> ApproverKey:
    key = (db.query(ApproverKey)
           .filter(ApproverKey.workspace_id == change.workspace_id, ApproverKey.user_id == user_pk,
                   ApproverKey.keyid == keyid, ApproverKey.removed_at.is_(None)).first())
    if key is None:
        raise ChangeProblem(FORBIDDEN, NOT_YOUR_KEY)
    return key


def _checked_payload(change: ChangeProposal, executor: ChangeExecutor, signer: Signer, text: str,
                     now: datetime) -> Approval:
    """The approval being signed: the first person's own, or exactly the text the first person signed."""
    if change.payload is not None:
        if text != change.payload:
            raise ChangeProblem(CONFLICT, NOT_THE_SAME)
        return read_payload(text)
    expected = Expected(grant_id=approval_id(change.id), proposal_hash=change.document_hash, audience=change.executor_id,
                        approver=subject_of(signer.user_pk),
                        max_lifetime=lifetime_for(executor.hello["max_grant_ttl_seconds"]))
    try:
        approval = read_payload(text)
    except ApprovalError as exc:
        raise ChangeProblem(UNPROCESSABLE, str(exc)) from exc
    problem = payload_problem(approval, expected, int(now.timestamp()))
    if problem is not None:
        raise ChangeProblem(UNPROCESSABLE, problem)
    return approval


def _checked_signature(key: ApproverKey, signer: Signer, payload: str, parts: Mapping[str, Any]) -> Dict[str, str]:
    """The signature as the envelope carries it, once it has been verified."""
    try:
        signature = read_signature(parts)
        problem = signature_problem(signature, public_key=key.public_key, challenge=challenge_of(payload), site=signer.site)
    except PasskeyError as exc:
        raise ChangeProblem(UNPROCESSABLE, str(exc)) from exc
    if problem is not None:
        raise ChangeProblem(UNPROCESSABLE, problem)
    return signature.entry(key.keyid)


def _approve_card(db: Session, change: ChangeProposal, by: str, now: datetime) -> None:
    """Turn the pending card into a yes. One declined a moment ago stays declined."""
    grant = grant_of(db, change)
    values = approval_values(grant, granted_by=by, now=now, signed=True) if grant is not None else {}
    won = grant is not None and (db.query(ApprovalGrant)
                                 .filter(ApprovalGrant.id == grant.id, ApprovalGrant.status == GrantStatus.PENDING.value)
                                 .update(values, synchronize_session="fetch"))
    if not won:
        raise ChangeProblem(CONFLICT, JUST_DECIDED)


def sign(db: Session, workspace_id: Any, change_id: Any, signer: Signer, *, keyid: str, payload: str,
         parts: Mapping[str, Any], now: datetime) -> ChangeProposal:
    """Keep this person's signature, and approve the change once enough people have signed. The caller commits."""
    change = change_in(db, workspace_id, change_id, now=now, lock=True)
    problem = why_not(change, signer.user_pk)
    if problem is not None:
        raise ChangeProblem(CONFLICT if change.state != states.DRAFTED else FORBIDDEN, problem)
    key = _own_key(db, change, signer.user_pk, keyid)
    executor = executor_named(db, workspace_id, change.executor_id)
    problem = key_problem(change, executor, keyid)
    if problem is not None:
        raise ChangeProblem(CONFLICT, problem)
    approval = _checked_payload(change, executor, signer, payload, now)
    entry = _checked_signature(key, signer, approval.text, parts)
    signed: List[Dict[str, Any]] = [*change.signatures, {"entry": entry, "keyid": keyid, "user": signer.user_pk,
                                                         "name": signer.name, "at": now.isoformat()}]
    change.payload, change.signatures, change.approval_ends_at = approval.text, signed, approval.expires_at
    key.last_used_at = now
    enough = len(signed) >= signers_needed(change, executor)
    if enough:
        _approve_card(db, change, subject_of(signer.user_pk), now)
        move(change, states.SIGNED, by=subject_of(signer.user_pk), now=now)
    audit(db, change, "signed", user_id=signer.user_pk, keyid=keyid, signature=len(signed), complete=enough)
    return change


def decline(db: Session, workspace_id: Any, change_id: Any, *, by: str, user_pk: Optional[int],
            now: datetime) -> ChangeProposal:
    """Say no to a change that has not been applied, or take back a yes the Executor has not collected."""
    change = change_in(db, workspace_id, change_id, now=now, lock=True)
    if change.state not in (states.REQUESTED, states.DRAFTED, states.SIGNED):
        raise ChangeProblem(CONFLICT, NOT_WAITING.format(state=change.state.replace("_", " ")))
    grant = grant_of(db, change)
    if grant is not None:
        pending = grant.status == GrantStatus.PENDING.value
        grant.status = GrantStatus.DENIED.value if pending else GrantStatus.REVOKED.value
        grant.revoked_at, grant.revoked_by = now, by
    move(change, states.DECLINED, by=by, now=now)
    audit(db, change, "declined", user_id=user_pk)
    return change
