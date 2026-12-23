"""PRD-313 US-303: which audit rows a legal hold keeps, and whether an erasure has to wait (§4.8).

A hold covers a workspace, or one person in it: the rows they made, and the rows that name them. Three things ask here
first, each in the transaction that deletes: retention, an erasure and a purge. ``no_new_holds`` makes a hold that is
being placed wait for them, so that no row goes after its hold was confirmed.
"""
from __future__ import annotations

import functools
import logging
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence

from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from core.workspaces.audit import AuditService
from core.workspaces.legal_holds import A_WORKSPACE, AN_ACCOUNT, AUDIT_ROWS, PERSON, WORKSPACE, LegalHold, WaitingErasure
from services.audit_names import Named
from services.audit_people import accounts_of, person, workspaces_of

logger = logging.getLogger(__name__)

UNDER_LEGAL_HOLD = "under_legal_hold"  # services/workspace_purge: PurgeResult.skipped_reason
HOLD_PLACED, HOLD_LIFTED = "audit:hold_placed", "audit:hold_lifted"
_LOCK_NAMESPACE = 313303
_WAIT_SECONDS, _LOCK_NOT_AVAILABLE = 5, "55P03"
_FORGET_THEM = text("""
    UPDATE legal_holds SET person = NULL, account_id = NULL, reason = '' WHERE lifted_at IS NOT NULL
      AND (CAST(:ws AS uuid) IS NULL OR workspace_id = CAST(:ws AS uuid))
      AND (account_id = :account OR lower(person) = ANY(CAST(:ids AS text[]))
           OR EXISTS (SELECT 1 FROM unnest(CAST(:words AS text[])) word WHERE strpos(lower(reason), word) > 0))
""")
_FORGET_WHO_DID = (
    text("UPDATE legal_holds SET placed_by = nullif(placed_by, :account), lifted_by = nullif(lifted_by, :account) "
         "WHERE :account IN (placed_by, lifted_by)"),
    text("UPDATE audit_windows SET set_by = NULL WHERE set_by = :account"),
)


class TryAgainLater(RuntimeError):
    """A deletion that is under way takes longer than a hold can wait for."""


class UnderLegalHold(RuntimeError):
    """What was asked for would delete rows that a legal hold keeps."""


@dataclass(frozen=True)
class InForce:
    """The holds of one workspace, or of all."""

    whole: FrozenSet[str] = frozenset()  # workspaces that are held as a whole
    people: Mapping[str, Sequence[Named]] = field(default_factory=dict)  # and those where only somebody is

    def __bool__(self) -> bool:
        return bool(self.whole or self.people)

    def any_in(self, workspace_id: Any) -> bool:
        return str(workspace_id) in self.whole or str(workspace_id) in self.people

    def covers(self, row: Mapping[str, Any]) -> bool:
        """Whether an audit row has to stay as it is."""
        workspace = str(row["workspace_id"])
        return workspace in self.whole or any(
            (who.account is not None and row["user_id"] == who.account) or who.is_in(row) for who in self.people.get(workspace, ()))


def no_new_holds(db: Session) -> None:
    """Until ``db``'s transaction ends. Asked before ``in_force``, by whatever deletes for what that answers."""
    db.execute(text("SELECT pg_advisory_xact_lock_shared(:space, 0)"), {"space": _LOCK_NAMESPACE})


def in_force(db: Session, workspace_id: Optional[Any] = None, known: Optional[Dict[Any, Named]] = None) -> InForce:
    """``known`` is for asking again and again: it keeps who each hold is about, which is slow to find in a long log."""
    known = known if known is not None else {}
    found = db.query(LegalHold).filter(LegalHold.lifted_at.is_(None))
    if workspace_id is not None:
        found = found.filter(LegalHold.workspace_id == workspace_id)
    whole, people = set(), {}
    for hold in found.all():
        if hold.covers == WORKSPACE:
            whole.add(str(hold.workspace_id))
        else:
            if hold.id not in known:
                known[hold.id] = _named(db, hold)
            people.setdefault(str(hold.workspace_id), []).append(known[hold.id])
    return InForce(frozenset(whole), people)


def _named(db: Session, hold: LegalHold) -> Named:
    """What they are called now, and what they were called when it was placed."""
    said = hold.person.strip()
    is_address = "@" in said
    account = hold.account_id or (accounts_of(db, {said.lower()}).get(said.lower()) if is_address else None)
    who = person(db, account) if account is not None else Named()
    return replace(who, words=who.words | ({said.lower()} if is_address else set()), as_written=who.as_written | {said},
                   subjects=who.subjects | (set() if is_address else {said}))


def keeps_workspace(db: Session, workspace_id: Any) -> bool:
    """Whether a hold keeps anything in the workspace, so that it cannot be purged."""
    no_new_holds(db)
    return in_force(db, workspace_id).any_in(workspace_id)


def keeps_subject(db: Session, workspace_id: Any, *subject_ids: str) -> bool:
    """Whether a hold is on the workspace, or on the somebody that these ids of its own, or their address, stand for."""
    no_new_holds(db)
    force = in_force(db, workspace_id)
    given = {subject_id.strip().lower() for subject_id in subject_ids}
    accounts = set(accounts_of(db, {each for each in given if "@" in each}).values())
    return str(workspace_id) in force.whole or any(
        who.account in accounts or given & {each.lower() for each in (*who.words, *who.subjects, *who.memberships)}
        for who in force.people.get(str(workspace_id), ()))


def keeps_account(db: Session, user_id: int) -> bool:
    """Whether a hold is on the person, or on the whole workspace, in one that they were part of. Another workspace's
    hold on them keeps its own rows, and has no say over their account."""
    no_new_holds(db)
    force = in_force(db)
    return bool(force) and any(
        workspace in force.whole or any(who.account == user_id for who in force.people.get(workspace, ()))
        for workspace in workspaces_of(db, user_id))


def place(db: Session, workspace_id: Any, *, reason: str, whom: Optional[str], placed_by: Optional[int],
          by_operator: bool = False) -> LegalHold:
    """Place it and commit. It waits for deletions that are under way, and not for long, because new ones wait behind it:
    then it raises ``TryAgainLater``. The audit row says neither who nor why: it would outlive the hold."""
    _wait_for_deletions(db)
    account = accounts_of(db, {whom.lower()}).get(whom.lower()) if whom and "@" in whom else None
    hold = LegalHold(workspace_id=workspace_id, covers=PERSON if whom else WORKSPACE, person=whom, account_id=account,
                     reason=reason, placed_by=placed_by, by_operator=by_operator)
    db.add(hold)
    db.flush()
    _record(db, HOLD_PLACED, hold)
    db.commit()
    return hold


def _wait_for_deletions(db: Session) -> None:
    db.execute(text(f"SET LOCAL lock_timeout = '{_WAIT_SECONDS}s'"))
    try:
        db.execute(text("SELECT pg_advisory_xact_lock(:space, 0)"), {"space": _LOCK_NAMESPACE})
    except OperationalError as error:
        db.rollback()
        if getattr(error.orig, "pgcode", None) != _LOCK_NOT_AVAILABLE:
            raise
        raise TryAgainLater("Data is being deleted right now, so the hold is not placed yet; try again in a minute") from error


def lift(db: Session, workspace_id: Any, hold_id: Any, *, lifted_by: Optional[int], by_operator: bool = False) -> Optional[LegalHold]:
    """Lift it and commit. None when the workspace has no such hold in force, or only the operator can lift it."""
    held = db.query(LegalHold).filter(LegalHold.id == hold_id, LegalHold.workspace_id == workspace_id,
                                      LegalHold.lifted_at.is_(None))
    hold = (held if by_operator else held.filter(LegalHold.by_operator.is_(False))).with_for_update().first()
    if hold is None:
        return None
    hold.lifted_at, hold.lifted_by = datetime.now(timezone.utc), lifted_by
    db.flush()
    _record(db, HOLD_LIFTED, hold)
    db.commit()
    return hold


def _record(db: Session, action: str, hold: LegalHold) -> None:
    """With the change, so that there is none without the other. No row can name a workspace that is
    gone: the server's log says it then, and the hold itself."""
    if db.execute(text("SELECT 1 FROM workspaces WHERE id = :ws"), {"ws": hold.workspace_id}).first() is None:
        logger.warning("%s: %s of workspace %s, which is gone", action, hold.id, hold.workspace_id)
        return
    AuditService(db).add(hold.workspace_id, None, action, resource_type="legal_hold",
                         resource_id=str(hold.id), details={"covers": hold.covers})


def forget(db: Session, who: Named, workspace_id: Optional[Any]) -> None:
    """An erasure of theirs: the holds on them that are over no longer say who, and none says that they placed it."""
    db.execute(_FORGET_THEM, {"ws": str(workspace_id) if workspace_id is not None else None,
                              "account": who.account, "words": list(who.words),
                              "ids": [each.lower() for each in (*who.words, *who.subjects)]})
    if who.account is not None and workspace_id is None:
        for statement in _FORGET_WHO_DID:
            db.execute(statement, {"account": who.account})


def ask_again_later(db: Session, kind: str, workspace_id: Optional[Any], subjects: Any, *, requested_by: str,
                    reference: Optional[str] = None) -> str:
    """Keep the request until the hold is lifted, in ``db``'s transaction. The reference of it: the first one's, when it
    was asked for before."""
    reference = reference or uuid.uuid4().hex
    db.execute(insert(WaitingErasure).values(
        kind=kind, workspace_id=workspace_id, subjects=subjects, reference=reference,
        requested_by=requested_by[:255]).on_conflict_do_nothing())
    if kind == AUDIT_ROWS:
        return reference
    waits = db.query(WaitingErasure.reference).filter_by(kind=kind, workspace_id=workspace_id)
    return waits.filter(WaitingErasure.subjects == subjects).scalar()


def still_keeps(db: Session, request: WaitingErasure) -> bool:
    if request.kind == A_WORKSPACE:
        return keeps_workspace(db, request.workspace_id)
    if request.kind == AN_ACCOUNT:
        return keeps_account(db, request.subjects[0])
    if request.kind == AUDIT_ROWS:
        return False  # each row is asked about when they are emptied
    return keeps_subject(db, request.workspace_id, *request.subjects)


def never_mind(db: Session, workspace_id: Any) -> None:
    """The workspace was opened again, so its purge no longer waits. In ``db``'s transaction."""
    db.query(WaitingErasure).filter_by(kind=A_WORKSPACE, workspace_id=workspace_id).delete(synchronize_session=False)


def waits_while_held(first_data_step: Callable[..., bool]) -> Callable[..., bool]:
    """Wraps the purge's first data step: a workspace under a hold is not purged, nothing of it is erased, and the
    purge waits for the hold to be lifted (``UNDER_LEGAL_HOLD``)."""

    @functools.wraps(first_data_step)
    def checked_then_step(workspace_id: Any, result: Any) -> bool:
        from core.database.database import SessionLocal

        with SessionLocal() as db:
            if purge_waits(db, workspace_id, result):
                return False
        return first_data_step(workspace_id, result)

    return checked_then_step


def purge_waits(db: Session, workspace_id: Any, result: Any) -> bool:
    """Whether the purge has to wait. Then it is kept for later, and committed."""
    if not keeps_workspace(db, workspace_id):
        return False
    ask_again_later(db, A_WORKSPACE, workspace_id, [], requested_by="purge")
    db.commit()
    logger.warning("Purge of workspace %s waits: it is under a legal hold", workspace_id)
    result.skipped_reason = UNDER_LEGAL_HOLD
    return True


def of_workspace(db: Session, workspace_id: Any) -> Dict[str, List[Any]]:
    """Every hold, newest first, and what waits."""
    holds = db.query(LegalHold).filter_by(workspace_id=workspace_id).order_by(LegalHold.placed_at.desc(), LegalHold.id)
    waiting = db.query(WaitingErasure).filter_by(workspace_id=workspace_id).order_by(WaitingErasure.asked_at)
    return {"holds": holds.all(), "waiting": waiting.all()}


__all__ = ["HOLD_LIFTED", "HOLD_PLACED", "UNDER_LEGAL_HOLD", "InForce", "TryAgainLater", "UnderLegalHold", "ask_again_later", "forget",
           "in_force", "keeps_account", "keeps_subject", "keeps_workspace", "lift", "never_mind", "no_new_holds", "of_workspace", "place",
           "purge_waits", "still_keeps", "waits_while_held"]
