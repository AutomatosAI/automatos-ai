"""PRD-313 US-205: the job that seals new audit rows (§4.6).

It looks for rows with no seal, never for a range of row numbers: a slow transaction can save a lower number after
a higher one, and that row goes into the next seal. It looks at the rows since yesterday's seals, and once a day at
all of them. Each seal is made under a lock on its chain and committed by itself, so two workers cannot fork a chain
and a run that stops loses nothing. A chain that cannot be sealed is left for the next run, and the others go on;
the run then ends as failed.

A row from before rows had digests gets them here, once, just before its first seal. It is not signed, and
nothing is claimed about its life until then.

**When a key is first set**, each chain gets a signed seal at once, and its receipts and the marks of its erasures are
signed too (``_begin_signing``). From then on nothing unsigned is accepted in that chain: what was there before is
held by that seal. So once an install has a signed seal, no chain is sealed without a key.

That is done in the first day only. A chain with no signature that turns up later is not one from before: somebody
took its signatures away, or made it. Signing it would vouch for whatever it says. So it is left as it is, and the
check reports it.
"""
from __future__ import annotations

import logging
import secrets
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from itertools import groupby
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy import insert, text
from sqlalchemy.orm import Session

from core.workspaces.audit_canonical import part_digest, row_hash, rows_hash, seal_hash
from core.workspaces.audit_guard import DIGESTS
from core.workspaces.audit_maintenance import ERASURE, RETENTION, SEALING, maintenance
from core.workspaces.audit_receipts import ROWS_EXPIRED, SEALS_EXPIRED, give_receipt, no_more_unsigned, sign_receipts
from core.workspaces.audit_seals import NO_WORKSPACE, AuditSeal, AuditSealRow
from core.workspaces.audit_signing import PARTS, NoKey, known_keys, mark, signature, signing_key
from services.audit_vouching import Vouching, is_good
from services.legal_holds import in_force, no_new_holds

logger = logging.getLogger(__name__)

BATCH = 5000
_LOCK_NAMESPACE = 313205
# A row saved later than this after its number was given is found by the daily look at every row.
_LATE = timedelta(days=1)
# How long after an install's first signed seal a row without a signature may be from before signing.
SIGNING_IS_NEW = timedelta(days=1)

_UNSEALED = text("""
    SELECT a.id, a.workspace_id FROM audit_logs a
    WHERE a.id > :after AND NOT EXISTS (SELECT 1 FROM audit_seal_rows s WHERE s.row_id = a.id)
    ORDER BY a.id LIMIT :size
""")
_TO_SEAL = text("""
    SELECT a.* FROM audit_logs a
    WHERE a.id = ANY(CAST(:ids AS integer[])) AND a.event_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM audit_seal_rows s WHERE s.row_id = a.id)
    ORDER BY a.id
""")
_FROM_BEFORE = text("SELECT * FROM audit_logs WHERE id = ANY(CAST(:ids AS integer[])) AND event_id IS NULL "
                    "ORDER BY id FOR UPDATE SKIP LOCKED")
_GIVE_DIGESTS = text("""
    UPDATE audit_logs SET event_id = CAST(:event_id AS uuid), actor_salt = :actor_salt, actor_digest = :actor_digest,
        actor_mark = :actor_mark, content_salt = :content_salt, content_digest = :content_digest, content_mark = :content_mark
    WHERE id = :id
""")
# These say "in this chain" as the unique index does, so that it is used.
_LAST_SEAL = text("SELECT number, hash, last_row_id, signature IS NOT NULL AS signed FROM audit_seals WHERE coalesce(workspace_id, CAST(:none AS uuid)) = CAST(:ws AS uuid) "
                  "ORDER BY number DESC LIMIT 1")

# A seal is made after its rows. So a row that is gone from a seal inside the window did not
# expire, and that seal stays, for a check to say so.
_FIRST_TO_KEEP = text("""
    SELECT number FROM audit_seals s WHERE coalesce(workspace_id, CAST(:none AS uuid)) = CAST(:ws AS uuid)
      AND (created_at >= :cutoff OR EXISTS (
        SELECT 1 FROM audit_seal_rows r JOIN audit_logs a ON a.id = r.row_id WHERE r.seal_id = s.id))
    ORDER BY number LIMIT 1
""")
_THROUGH = text("""
    SELECT number, hash FROM audit_seals WHERE coalesce(workspace_id, CAST(:none AS uuid)) = CAST(:ws AS uuid) AND number < :before
    ORDER BY number DESC LIMIT 1
""")
_FIRST = text("SELECT min(number) FROM audit_seals WHERE coalesce(workspace_id, CAST(:none AS uuid)) = CAST(:ws AS uuid)")
_DROP_LISTS = text("""
    DELETE FROM audit_seal_rows WHERE seal_id IN (
        SELECT id FROM audit_seals WHERE coalesce(workspace_id, CAST(:none AS uuid)) = CAST(:ws AS uuid) AND number <= :through)
""")
_DROP_SEALS = text("""
    DELETE FROM audit_seals WHERE coalesce(workspace_id, CAST(:none AS uuid)) = CAST(:ws AS uuid) AND number <= :through
""")
# A receipt for expired rows is needed while a seal still lists one of them; of those for seals, only the newest is.
_DROP_RECEIPTS = text("""
    DELETE FROM audit_receipts c WHERE (workspace_id = CAST(:workspace AS uuid)
        OR (CAST(:workspace AS uuid) IS NULL AND workspace_id IS NULL))
      AND (kind = :seals OR (kind = :rows AND NOT EXISTS (
        SELECT 1 FROM jsonb_array_elements(c.body->'ids') i JOIN audit_seal_rows r
        ON r.row_id BETWEEN CAST(i->>0 AS integer) AND CAST(i->>1 AS integer))))
""")

_NEVER_SIGNED = text("""
    SELECT DISTINCT workspace_id FROM audit_seals s WHERE signature IS NULL AND NOT EXISTS (
        SELECT 1 FROM audit_seals t WHERE t.signature IS NOT NULL
        AND coalesce(t.workspace_id, CAST(:none AS uuid)) = coalesce(s.workspace_id, CAST(:none AS uuid)))
""")
# An erasure in a signed row always left a mark, so a signed row without one was emptied some other way.
_ERASED_WITHOUT_A_MARK = text("""
    SELECT * FROM audit_logs WHERE (workspace_id = CAST(:workspace AS uuid)
        OR (CAST(:workspace AS uuid) IS NULL AND workspace_id IS NULL)) AND event_id IS NOT NULL AND signature IS NULL
      AND ((actor_erased AND actor_mark IS NULL) OR (content_erased AND content_mark IS NULL))
      AND (CAST(:ids AS integer[]) IS NULL OR id = ANY(CAST(:ids AS integer[]))) FOR UPDATE NOWAIT
""")
_A_SIGNED_SEAL = text("SELECT 1 FROM audit_seals WHERE signature IS NOT NULL LIMIT 1")
_RECENT_SEALS = text("SELECT * FROM audit_seals WHERE created_at < :moment AND (:unsigned OR signature IS NOT NULL) "
                     "ORDER BY created_at DESC LIMIT 1000")
_GIVE_MARKS = text("UPDATE audit_logs SET actor_mark = :actor_mark, content_mark = :content_mark WHERE id = :id")


class NotFromBefore(RuntimeError):
    """A chain has no signature, and signing began long ago."""


class NotAllSealed(RuntimeError):
    """Some chain could not be sealed. The log says which, and why."""


def seal_new_rows(db: Session, *, every_row: bool = False, now: Optional[datetime] = None) -> Dict[str, int]:
    """Seal what has no seal yet, a batch at a time. ``every_row`` looks at the whole log."""
    now = now or datetime.now(timezone.utc)
    after, done = 0 if every_row else _sealed_by(db, now - _LATE), {"seals": 0, "rows": 0}
    failed = _begin_signing_everywhere(db, now)
    while found := db.execute(_UNSEALED, {"after": after, "size": BATCH}).all():
        db.rollback()  # each seal starts its own transaction, and sees what is saved by then
        after = found[-1].id
        by_chain = sorted(found, key=lambda row: str(row.workspace_id))
        for workspace_id, rows in groupby(by_chain, key=lambda row: row.workspace_id):
            if workspace_id in failed:
                continue
            with _alone(db, workspace_id, failed):
                sealed = _seal(db, workspace_id, [row.id for row in rows], now)
                db.commit()
                done["seals"] += 1 if sealed else 0
                done["rows"] += sealed
    db.rollback()
    if failed:
        raise NotAllSealed(f"{len(failed)} chain(s) could not be sealed; {done['rows']} row(s) of others were")
    return done


@contextmanager
def _alone(db: Session, workspace_id: Any, failed: Set[Any]) -> Iterator[None]:
    """What goes wrong with one chain is logged, and does not stop the others."""
    try:
        yield
    except Exception as error:
        db.rollback()
        logger.error("[audit] the chain of workspace %s could not be sealed: %s", workspace_id, error,
                     exc_info=not isinstance(error, (NoKey, NotFromBefore)))
        failed.add(workspace_id)


def _begin_signing_everywhere(db: Session, now: datetime) -> Set[Any]:
    """Begin to sign each chain that never was, when there is a key for the first time. The chains where that failed."""
    failed: Set[Any] = set()
    if signing_key() is None or not signing_is_new(db, now):
        return failed
    for workspace_id in db.execute(_NEVER_SIGNED, {"none": NO_WORKSPACE}).scalars().all():
        with _alone(db, workspace_id, failed):
            _begin_signing(db, workspace_id, now)
            db.commit()
    return failed


def _begin_signing(db: Session, workspace_id: Any, now: datetime) -> None:
    no_more_unsigned(db)
    lock_chain(db, workspace_id)
    before = last_seal(db, workspace_id)
    if before is None or before["signed"]:  # it went, or another worker did it
        return
    _mark_the_erased(db, workspace_id)
    sign_receipts(db, workspace_id)
    _add_seal(db, workspace_id, [], now)


def _mark_the_erased(db: Session, workspace_id: Any, ids: Optional[Sequence[int]] = None) -> None:
    """Rows that have no signature, and were erased by a worker that had no key to sign a mark with."""
    of = {"workspace": _said(workspace_id), "ids": list(ids) if ids is not None else None}
    if unmarked := db.execute(_ERASED_WITHOUT_A_MARK, of).mappings().all():
        with maintenance(db, ERASURE):
            db.execute(_GIVE_MARKS, [{"id": row["id"], **_marks(row)} for row in unmarked])


def _marks(row: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    return {f"{part}_mark": mark(row, part) if row[f"{part}_erased"] else None for part in PARTS}


def lock_chain(db: Session, workspace_id: Any) -> None:
    """Nobody else adds a seal to this chain, or deletes it, until ``db``'s transaction ends."""
    db.execute(text("SELECT pg_advisory_xact_lock(:space, hashtext(:chain))"),
               {"space": _LOCK_NAMESPACE, "chain": str(workspace_id or NO_WORKSPACE)})


def last_seal(db: Session, workspace_id: Any) -> Optional[Mapping[str, Any]]:
    return db.execute(_LAST_SEAL, _chain(workspace_id)).mappings().first()


def _chain(workspace_id: Any) -> Dict[str, str]:
    return {"ws": _said(workspace_id) or NO_WORKSPACE, "none": NO_WORKSPACE}


def _said(workspace_id: Any) -> Optional[str]:
    return str(workspace_id) if workspace_id is not None else None


def _sealed_by(db: Session, moment: datetime) -> int:
    """The highest row number in the last seals before ``moment``. Too low a number only means more to look at. One
    too high would hide new rows from the job, so only a seal with a good signature counts, where there is a key."""
    keys, has_key = known_keys(), signing_key() is not None
    seals = db.execute(_RECENT_SEALS, {"moment": moment, "unsigned": not has_key}).mappings()
    return max((seal["last_row_id"] for seal in seals if not has_key or is_good(seal, keys)), default=0)


def _seal(db: Session, workspace_id: Any, ids: Sequence[int], now: datetime) -> int:
    """One seal over those of ``ids`` that still have none. How many rows it has."""
    lock_chain(db, workspace_id)
    before, has_key = last_seal(db, workspace_id), signing_key() is not None
    if not has_key and db.execute(_A_SIGNED_SEAL).first() is not None:
        raise NoKey("this install signs its audit log, so to seal new rows AUDIT_SIGNING_KEY needs to be set")
    if has_key and before and not before["signed"]:
        raise NotFromBefore("its seals have no signature, and signing began long ago; check the audit log")
    _give_digests(db, ids)
    if has_key:
        _mark_the_erased(db, workspace_id, ids)
    rows = db.execute(_TO_SEAL, {"ids": list(ids)}).mappings().all()
    if rows:
        _add_seal(db, workspace_id, [(row["id"], row_hash(row), row["signature"] is not None) for row in rows], now)
    return len(rows)


def _add_seal(db: Session, workspace_id: Any, listed: Sequence[Tuple[int, str, bool]], now: datetime) -> None:
    """The next seal of a chain that is locked. ``listed`` is empty in the one that begins signing."""
    before, key = last_seal(db, workspace_id), signing_key()
    last_row = listed[-1][0] if listed else before["last_row_id"] if before else 0
    seal: Dict[str, Any] = {
        "workspace_id": workspace_id, "number": before["number"] + 1 if before else 1, "created_at": now,
        "rows": len(listed), "last_row_id": last_row, "before_signing": bool(key) and signing_is_new(db, now),
        "rows_hash": rows_hash(listed), "previous_hash": before["hash"] if before else None,
    }
    seal["hash"] = seal_hash(seal)
    if key:
        seal.update(key_id=key.name, signature=signature(key, seal["hash"]))
    seal_id = db.execute(insert(AuditSeal).values(**seal).returning(AuditSeal.id)).scalar_one()
    if listed:
        db.execute(insert(AuditSealRow), [{"seal_id": seal_id, "row_id": row_id, "row_hash": said, "signed": signed}
                                          for row_id, said, signed in listed])


def drop_expired_seals(db: Session, cutoff: datetime, of_workspace: Optional[Callable[[Any], datetime]] = None) -> int:
    """Delete the oldest seals of each chain once they are older than ``cutoff``, or than ``of_workspace`` says for it,
    and every row they list is gone, and leave a receipt that says after which seal the chain now starts. The newest
    seal always stays, for the next one to follow, and so does each one where a legal hold keeps a row. Commits each
    chain."""
    chains = db.execute(text("SELECT DISTINCT workspace_id FROM audit_seals WHERE created_at < :cutoff"),
                        {"cutoff": cutoff}).scalars().all()
    dropped = 0
    for workspace_id in chains:
        no_new_holds(db)
        if not in_force(db, workspace_id).any_in(workspace_id):
            dropped += _drop_from_chain(db, workspace_id, of_workspace(workspace_id) if of_workspace else cutoff)
        db.commit()
    return dropped


def _drop_from_chain(db: Session, workspace_id: Any, cutoff: datetime) -> int:
    lock_chain(db, workspace_id)
    last = last_seal(db, workspace_id)
    if last is None:
        return 0
    chain: Dict[str, Any] = _chain(workspace_id)
    first_kept = db.execute(_FIRST_TO_KEEP, {**chain, "cutoff": cutoff}).scalar() or last["number"]
    through = db.execute(_THROUGH, {**chain, "before": first_kept}).mappings().first()
    if through is None:
        return 0
    first = db.execute(_FIRST, chain).scalar_one()
    if not Vouching(db).seals(workspace_id, first, through["number"]):
        logger.error("[audit] the oldest seals of workspace %s are not what was made, so they stay; check the audit log",
                     workspace_id)
        return 0
    chain["through"] = through["number"]
    with maintenance(db, RETENTION):
        db.execute(_DROP_LISTS, chain)
        dropped = db.execute(_DROP_SEALS, chain).rowcount
        db.execute(_DROP_RECEIPTS, {"workspace": _said(workspace_id), "seals": SEALS_EXPIRED, "rows": ROWS_EXPIRED})
    give_receipt(db, SEALS_EXPIRED, workspace_id, through=through["number"], hash=through["hash"])
    return dropped


def signing_is_new(db: Session, now: datetime) -> bool:
    first = db.execute(text("SELECT min(created_at) FROM audit_seals WHERE signature IS NOT NULL")).scalar()
    return first is None or now - first < SIGNING_IS_NEW


def _give_digests(db: Session, ids: Sequence[int]) -> None:
    """The rows are locked first, so an erasure cannot empty one while it is read. One that an erasure holds now is
    left for the next run: waiting for it here, with the chain locked, could be waiting for each other."""
    old: List[Mapping[str, Any]] = list(db.execute(_FROM_BEFORE, {"ids": list(ids)}).mappings())
    if not old:
        return
    with maintenance(db, SEALING):
        db.execute(_GIVE_DIGESTS, [_digests(row) for row in old])


def _digests(row: Mapping[str, Any]) -> Dict[str, Any]:
    """An erased part gets a digest of nothing, whose salt is not kept, and the mark its erasure could not leave."""
    given: Dict[str, Any] = {**row, "event_id": str(uuid.uuid4())}
    for part, names in PARTS.items():
        salt = secrets.token_hex(32)
        given[f"{part}_digest"] = part_digest(row, names, salt)
        given[f"{part}_salt"] = None if row[f"{part}_erased"] else salt
        given[f"{part}_mark"] = mark(given, part) if row[f"{part}_erased"] else None
    return {name: given[name] for name in ("id", *DIGESTS)}


__all__ = ["BATCH", "NotAllSealed", "NotFromBefore", "drop_expired_seals", "last_seal", "lock_chain", "seal_new_rows", "signing_is_new"]
