"""PRD-313 US-201: the audit log and the right to erasure (§4.7).

* **A person** (``erase_person``): the rows they made lose who made them, and the rows that name them lose what
  they say. The rest of each row stays, with a mark that a part was erased. Their account number goes too,
  because one number across many rows still points to one person.
* **Somebody a workspace holds data about** (``erase_subject``), such as a shop's customer: the same, in that
  workspace.
* **A workspace** (``close_workspace``): its rows go, and a receipt stays.

Rows that a legal hold keeps stay as they are, and are emptied once it is lifted (``services.legal_holds``).

Each runs in the caller's transaction, with the deletion it belongs to. ``tidy`` is the daily check for a
workspace or an account that was deleted some other way: nothing in the database ties a row to either.
"""
from __future__ import annotations

import json
import logging
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.workspaces.audit import AuditService
from core.workspaces.audit_maintenance import ERASURE, maintenance
from core.workspaces.audit_receipts import PERSON_ERASED, WORKSPACE_CLOSED, give_receipt, refuse_unsigned
from core.workspaces.audit_signing import ACTOR_PART, CONTENT_PART, mark
from core.workspaces.legal_holds import AUDIT_ROWS, WaitingErasure
from services import legal_holds
from services.audit_names import Named
from services.audit_people import accounts_of, person, rows_made_by, rows_naming
from services.audit_retention import as_ranges
from services.audit_sealing import last_seal, lock_chain

logger = logging.getLogger(__name__)

# A workspace may have rows a moment before it is saved itself.
_SETTLED = timedelta(days=1)
STILL_A_MEMBER = "still_a_member"
ROWS_EMPTIED = "audit:person_erased"
_WORKSPACE_IS_HERE = text("SELECT 1 FROM workspaces WHERE id = CAST(CAST(:ws AS text) AS uuid)")
_COUNTS = ("rows_they_made", "rows_that_named_them", "rows_held")
_PEOPLE_A_DAY = 100  # each is one read of the whole log

# Each part goes with its salt, without which its digest points to nobody, and a signed mark says an erasure did it.
_FORGET_WHO = text("""
    UPDATE audit_logs a SET user_id = NULL, ip_address = NULL, user_agent = NULL, actor_salt = NULL, actor_erased = true,
        actor_mark = m.mark
    FROM unnest(CAST(:rows AS integer[]), CAST(:marks AS text[])) m(id, mark)
    WHERE a.id = m.id AND NOT a.actor_erased RETURNING a.workspace_id
""")
_FORGET_WHAT = text("""
    UPDATE audit_logs a SET resource_id = NULL, resource_name = NULL, details = '{}'::jsonb, content_salt = NULL,
        content_erased = true, content_mark = m.mark
    FROM unnest(CAST(:rows AS integer[]), CAST(:marks AS text[])) m(id, mark)
    WHERE a.id = m.id AND NOT a.content_erased RETURNING a.workspace_id
""")
_IN_RANGES = text("""
    SELECT a.* FROM jsonb_to_recordset(CAST(:ranges AS jsonb)) AS r(first integer, last integer)
    JOIN audit_logs a ON a.id BETWEEN r.first AND r.last WHERE a.workspace_id = CAST(:ws AS uuid)
""")
_Rows = Dict[int, Optional[str]]  # and the mark that says an erasure emptied it
_CLOSE = tuple(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:ws AS uuid)")  # noqa: S608 — the names are here
               for table in ("legal_holds", "waiting_erasures", "audit_windows"))


def new_reference() -> str:
    """What the answer to a request and its receipt share. It says nothing about the person."""
    return uuid.uuid4().hex


def erase_person(db: Session, user_id: int, *, workspace_id: Any = None, reference: Optional[str] = None) -> Dict[str, Any]:
    """Call it before the account is deleted: afterwards nothing says what they were called. Without
    ``workspace_id`` it is every workspace's log."""
    return _forget(db, person(db, user_id), workspace_id, reference or new_reference())


def erase_subject(db: Session, workspace_id: Any, *subject_ids: str, reference: str) -> Dict[str, Any]:
    """Somebody named by the workspace's own ids for them, or by their email address. When that is a person with
    an account here, the rows they made are theirs too, unless they are still a member: an admin could
    otherwise wipe a colleague's trail, or their own, while the work goes on. The answer says so."""
    given = {subject_id.strip() for subject_id in subject_ids if subject_id.strip()}
    accounts = accounts_of(db, {each.lower() for each in given if "@" in each})
    answer: Dict[str, Any] = dict.fromkeys(_COUNTS, 0)
    done = []
    for account in accounts.values():
        if _is_member(db, workspace_id, account):
            answer["kept"] = STILL_A_MEMBER
        else:
            done.append(erase_person(db, account, workspace_id=workspace_id, reference=reference))
    if others := {each for each in given if each.lower() not in accounts}:
        done.append(erase_ids(db, workspace_id, *others, reference=reference))
    for part in done:
        answer.update({count: answer[count] + part[count] for count in _COUNTS})
    return answer


def erase_ids(db: Session, workspace_id: Any, *given: str, reference: str) -> Dict[str, Any]:
    """The rows that name somebody by one of these ids of the workspace's own, who has no account here."""
    words = frozenset(each.lower() for each in given if "@" in each)
    return _forget(db, Named(words=words, subjects=frozenset(given)), workspace_id, reference)


def close_workspace(db: Session, workspace_id: Any) -> int:
    """Delete the workspace's rows, their seals and the receipts about them, and leave one receipt that says so. It
    holds the number and hash of the last seal, so that an anchor saved earlier can still be matched to it. The
    seals go also when every row had expired."""
    ws = {"ws": str(workspace_id)}
    if legal_holds.keeps_workspace(db, workspace_id):
        raise legal_holds.UnderLegalHold(f"workspace {workspace_id} is under a legal hold")
    refuse_unsigned(db, workspace_id)
    for statement in _CLOSE:
        db.execute(statement, ws)
    lock_chain(db, workspace_id)
    seal = last_seal(db, workspace_id)
    with maintenance(db, ERASURE):
        first, last, count = db.execute(text(
            "WITH gone AS (DELETE FROM audit_logs WHERE workspace_id = CAST(:ws AS uuid) RETURNING created_at) "
            "SELECT min(created_at), max(created_at), count(*) FROM gone"), ws).one()
        if not count and seal is None:
            return 0
        db.execute(text("DELETE FROM audit_seal_rows WHERE seal_id IN "
                        "(SELECT id FROM audit_seals WHERE workspace_id = CAST(:ws AS uuid))"), ws)
        db.execute(text("DELETE FROM audit_seals WHERE workspace_id = CAST(:ws AS uuid)"), ws)
        db.execute(text("DELETE FROM audit_receipts WHERE workspace_id = CAST(:ws AS uuid) AND kind <> :closed"),
                   {**ws, "closed": WORKSPACE_CLOSED})
    give_receipt(db, WORKSPACE_CLOSED, workspace_id, first_row_at=first.isoformat() if first else None,
                 last_row_at=last.isoformat() if last else None, rows=count,
                 last_seal={name: seal[name] for name in ("number", "hash")} if seal else None)
    return count


def tidy(db: Session, *, now: Optional[datetime] = None) -> Dict[str, int]:
    """The rows of a workspace that is gone, and who made a row when their account is gone. Commits each one.
    Of such an account only the number is left to look for: what it was called went with it. So whatever deletes
    a person calls ``erase_person`` first."""
    settled = {"before": (now or datetime.now(timezone.utc)) - _SETTLED}
    workspaces = db.execute(text(
        "SELECT workspace_id FROM (SELECT workspace_id, created_at FROM audit_logs "
        "UNION ALL SELECT workspace_id, created_at FROM audit_seals) a WHERE workspace_id IS NOT NULL "
        "AND created_at < :before AND NOT EXISTS (SELECT 1 FROM workspaces w WHERE w.id = a.workspace_id) "
        "GROUP BY workspace_id"), settled).scalars().all()
    force = legal_holds.in_force(db)
    workspaces = [workspace_id for workspace_id in workspaces if not force.any_in(workspace_id)]
    removed = 0
    for workspace_id in workspaces:
        try:
            removed += close_workspace(db, workspace_id)
        except legal_holds.UnderLegalHold:  # since a moment ago
            db.rollback()
        db.commit()
    people = db.execute(text(
        "SELECT DISTINCT user_id FROM audit_logs a WHERE user_id IS NOT NULL AND created_at < :before "
        "AND NOT EXISTS (SELECT 1 FROM users u WHERE u.id = a.user_id) AND NOT EXISTS "
        "(SELECT 1 FROM legal_holds h WHERE h.workspace_id = a.workspace_id AND h.lifted_at IS NULL) LIMIT :most"),
        {**settled, "most": _PEOPLE_A_DAY}).scalars().all()
    for user_id in people:
        erase_person(db, user_id)
        db.commit()
    if workspaces or people:
        logger.warning("[audit] tidied after %d workspace(s) and %d account(s) deleted some other way; rows by others "
                       "may still name those people",
                       len(workspaces), len(people))
    return {"workspaces": len(workspaces), "rows": removed, "people": len(people)}


def _forget(db: Session, who: Named, workspace_id: Any, reference: str) -> Dict[str, Any]:
    """Empty both parts of the rows that no hold keeps. The others wait, by their numbers: nothing keeps who they are
    about but the rows themselves."""
    legal_holds.no_new_holds(db)
    force = legal_holds.in_force(db, workspace_id)
    making: _Rows = {}
    naming: _Rows = {}
    held: Dict[Any, Dict[str, List[int]]] = {}
    for part, rows, free in ((ACTOR_PART, rows_made_by(db, who.account, workspace_id, whole=bool(force)), making),
                             (CONTENT_PART, rows_naming(db, who, workspace_id), naming)):
        for row in rows:
            if force.covers(row):
                held.setdefault(row["workspace_id"], {}).setdefault(part, []).append(row["id"])
            else:
                free[row["id"]] = mark(row, part)
    for workspace, parts in held.items():
        legal_holds.ask_again_later(db, AUDIT_ROWS, workspace, {part: as_ranges(ids) for part, ids in parts.items()},
                                    reference=reference, requested_by="erasure")
    legal_holds.forget(db, who, workspace_id)
    done = _empty_both(db, making, naming, reference)
    return {**done, "rows_held": len({row_id for parts in held.values() for ids in parts.values() for row_id in ids})}


def _empty_both(db: Session, making: _Rows, naming: _Rows, reference: str) -> Dict[str, int]:
    """With one receipt for each workspace that had such a row, and an entry in its log, so that whoever keeps a copy of
    the log (``services.audit_feed``) hears of it (GDPR Art. 19). Neither says who it was, or which rows."""
    with maintenance(db, ERASURE):
        made, named = _empty(db, _FORGET_WHO, making), _empty(db, _FORGET_WHAT, naming)
    for workspace in {*made, *named}:
        counts = {"rows_they_made": made[workspace], "rows_that_named_them": named[workspace]}
        give_receipt(db, PERSON_ERASED, workspace, reference=reference, **counts)
        if db.execute(_WORKSPACE_IS_HERE, {"ws": str(workspace) if workspace else None}).first() is not None:
            AuditService(db).add(workspace, None, ROWS_EMPTIED, actor_type="system", resource_type="audit_log",
                                 details={"reference": reference, **counts})
    return {"rows_they_made": made.total(), "rows_that_named_them": named.total()}


def empty_what_waited(db: Session, request: WaitingErasure) -> bool:
    """Empty the rows that an erasure had to leave, but for those that another hold keeps. Whether that was all."""
    legal_holds.no_new_holds(db)
    force = legal_holds.in_force(db, request.workspace_id)
    free: Dict[str, _Rows] = {ACTOR_PART: {}, CONTENT_PART: {}}
    held: Dict[str, List[int]] = {}
    for part, ranges in request.subjects.items():
        for row in db.execute(_IN_RANGES, {"ws": str(request.workspace_id), "ranges": json.dumps([{"first": first, "last": last} for first, last in ranges])}).mappings():
            if force.covers(row):
                held.setdefault(part, []).append(row["id"])
            else:
                free[part][row["id"]] = mark(row, part)
    _empty_both(db, free[ACTOR_PART], free[CONTENT_PART], request.reference)
    request.subjects = {part: as_ranges(ids) for part, ids in held.items()}
    return not held


def _empty(db: Session, statement: Any, marks: _Rows) -> Counter:
    """How many rows of each workspace it emptied."""
    if not marks:
        return Counter()
    return Counter(db.execute(statement, {"rows": list(marks), "marks": list(marks.values())}).scalars())


def _is_member(db: Session, workspace_id: Any, account: int) -> bool:
    return db.execute(text(
        "SELECT 1 FROM workspace_members WHERE workspace_id = CAST(:ws AS uuid) AND user_id = :id AND is_active "
        "UNION ALL SELECT 1 FROM workspaces WHERE id = CAST(:ws AS uuid) AND owner_id = :id LIMIT 1"),
        {"ws": str(workspace_id), "id": account}).scalar() is not None


__all__ = ["STILL_A_MEMBER", "close_workspace", "empty_what_waited", "erase_ids", "erase_person", "erase_subject", "new_reference", "tidy"]
