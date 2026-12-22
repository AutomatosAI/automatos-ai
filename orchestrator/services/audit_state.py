"""PRD-313 US-305: how a workspace's audit log is doing, and who looked at it (§4.9).

``state`` is the line above the log in Governance. ``check`` is a check of the log that the log itself keeps, whoever
asked for it; each log is checked once a week when nobody asks. ``record_read`` keeps who read the log, and what they
looked for: a page more of the same within the hour is the same reading.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy import and_, cast, exists, func, or_, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session

from core.models.sdk_api_keys import SdkApiKey
from core.models.workspaces import Workspace
from core.workspaces import audit_failures
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_actor import acting
from core.workspaces.audit_feed_readers import AuditFeedReader
from core.workspaces.audit_seals import AuditSeal, AuditSealRow, in_chain
from core.workspaces.legal_holds import LegalHold, WaitingErasure
from services.audit_check import CheckRunning, chains, check_chain, snapshot
from services.audit_names import LOOKED_FOR
from services.audit_retention import Windows
from services.audit_view import Filters, in_utc

logger = logging.getLogger(__name__)

CHECKED, READ, EXPORTED = "audit:checked", "audit:read", "audit:exported"
AUDIT_LOG = "audit_log"  # these rows' kind of thing
LOST_WINDOW_DAYS = 30
CHECK_EVERY = timedelta(days=7)
ONE_READING = timedelta(hours=1)
_LATE = timedelta(days=1)  # a row saved later than this after its time is found by the daily look (audit_sealing)


def state(db: Session, workspace_id: Any) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    seal = db.query(AuditSeal).filter(in_chain(workspace_id)).order_by(AuditSeal.number.desc()).first()
    checked = _last(db, workspace_id, CHECKED)
    holds = db.query(LegalHold).filter(LegalHold.workspace_id == workspace_id, LegalHold.lifted_at.is_(None)).count()
    waiting = db.query(WaitingErasure.reference).filter(WaitingErasure.workspace_id == workspace_id).distinct().count()
    return {
        "last_seal": seal and {"number": seal.number, "sealed_at": _iso(seal.created_at), "signed": seal.signature is not None},
        "not_sealed_since": _iso(_oldest_unsealed(db, workspace_id, seal)),
        "last_check": checked and {"checked_at": _iso(checked.created_at), "intact": bool((checked.details or {}).get("intact")),
                                   "signing": bool((checked.details or {}).get("signing")),
                                   "problems": (checked.details or {}).get("problems") or {}},
        "rows_lost": rows_lost(db, workspace_id, in_utc(now - timedelta(days=LOST_WINDOW_DAYS))),
        "rows_lost_days": LOST_WINDOW_DAYS,
        "holds": holds,
        "waiting": waiting,
        "retention_days": Windows(db, now).of(workspace_id),
        "feeds": _feeds(db, workspace_id, now),
    }


def _feeds(db: Session, workspace_id: Any, now: datetime) -> List[Dict[str, Any]]:
    """Each key that reads the feed, unless it was revoked: when it last did, and since when there is more for it."""
    readers = (db.query(AuditFeedReader, SdkApiKey.name).join(SdkApiKey, SdkApiKey.id == AuditFeedReader.api_key_id)
               .filter(AuditFeedReader.workspace_id == workspace_id, SdkApiKey.is_active.is_(True),
                       or_(SdkApiKey.expires_at.is_(None), SdkApiKey.expires_at > now)).order_by(SdkApiKey.name))
    return [{"name": name, "read_at": _iso(reader.read_at), "more_since": _iso(_first_unread(db, workspace_id, reader))}
            for reader, name in readers]


def _first_unread(db: Session, workspace_id: Any, reader: AuditFeedReader) -> Optional[datetime]:
    after = AuditSeal.number > reader.seal
    if reader.row_id is not None:  # it stopped inside this one
        after = or_(after, AuditSeal.number == reader.seal)
    return (db.query(AuditSeal.created_at).filter(and_(in_chain(workspace_id), AuditSeal.rows > 0, after))
            .order_by(AuditSeal.number).limit(1).scalar())


def _iso(moment: Optional[datetime]) -> Optional[str]:
    """In UTC, and it says so."""
    return in_utc(moment).replace(tzinfo=timezone.utc).isoformat() if moment else None


def _last(db: Session, workspace_id: Any, action: str) -> Optional[AuditLog]:
    return (db.query(AuditLog).filter(AuditLog.workspace_id == workspace_id, AuditLog.action == action)
            .order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).first())


def _oldest_unsealed(db: Session, workspace_id: Any, seal: Optional[AuditSeal]) -> Optional[datetime]:
    """When the oldest row that has no seal yet was written. Beside a row of the last minute there is none, unless the
    job that seals them has stopped."""
    rows = db.query(func.min(AuditLog.created_at)).filter(
        AuditLog.workspace_id == workspace_id, ~exists().where(AuditSealRow.row_id == AuditLog.id))
    return (rows.filter(AuditLog.created_at >= in_utc(seal.created_at) - _LATE) if seal else rows).scalar()


def rows_lost(db: Session, workspace_id: Any, since: datetime) -> int:
    """How many audit rows of the workspace could not be written since ``since`` (PRD-313 US-101): those
    its ``audit:write_failed`` rows count, and those this worker has not recorded yet."""
    rows = db.query(AuditLog.details).filter(AuditLog.workspace_id == workspace_id, AuditLog.created_at >= since,
                                             AuditLog.action == audit_failures.WRITE_FAILED).all()
    recorded = sum(int((details or {}).get("rows_lost") or 0) for (details,) in rows)
    return recorded + audit_failures.held(str(workspace_id))


def check(db: Session, workspace_id: Optional[Any], anchor: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Check the log and record in it that this was done, and what it found. Raises as ``check_chain`` does."""
    with snapshot() as log:
        report = check_chain(log, workspace_id, anchor).as_dict()
        is_here = log.query(exists().where(Workspace.id == workspace_id)).scalar()
    if not report["intact"]:
        logger.error("[audit] the audit log of workspace %s is not what was written: %s", workspace_id, report["problem_counts"])
    if is_here:  # there is no row for the install's own log, nor for a workspace that is gone: the server's log says it
        AuditService(db).log(
            workspace_id, None, CHECKED, resource_type=AUDIT_LOG,
            details={"intact": report["intact"], "problems": report["problem_counts"], "rows": report["rows"]["checked"],
                     "last_seal": (report["last_seal"] or {}).get("number"), "with_anchor": anchor is not None, "signing": report["signing"]})
    return report


def check_those_due(db: Session) -> Dict[str, int]:
    """Check each log that nobody checked for a week, and each day the few that can have no row that says so. One that cannot be checked is tried again the next day, and does
    not keep the others from it; the run then ends as failed."""
    due_before, done, failed = in_utc(datetime.now(timezone.utc) - CHECK_EVERY), {"checked": 0, "not_intact": 0}, None
    for workspace_id in chains(db):
        last = _last(db, workspace_id, CHECKED) if workspace_id else None
        db.rollback()  # a long check must not hold this connection in a transaction
        if last is not None and last.created_at > due_before:
            continue
        try:
            intact = check(db, workspace_id)["intact"]
        except CheckRunning:
            continue
        except Exception as exc:
            logger.exception("[audit] the audit log of workspace %s could not be checked", workspace_id)
            failed = exc
            continue
        done["checked"] += 1
        done["not_intact"] += not intact
    if failed is not None:
        raise failed
    return done


def record_read(db: Session, workspace_id: Any, filters: Filters) -> None:
    """Keep that the caller read the log, and what they looked for."""
    _record(db, workspace_id, {"filters": _asked(filters)})


def record_feed_read(db: Session, workspace_id: Any) -> None:
    """Keep that the caller read the feed, which gives every row. One that asks each minute leaves a row an hour."""
    _record(db, workspace_id, {"feed": True})


def _record(db: Session, workspace_id: Any, what: Dict[str, Any]) -> None:
    actor = acting(db)
    since = in_utc(datetime.now(timezone.utc) - ONE_READING)
    same = select(AuditLog.id).where(
        AuditLog.workspace_id == workspace_id, AuditLog.created_at >= since, AuditLog.action == READ,
        AuditLog.user_id.is_not_distinct_from(actor.user_id), AuditLog.actor_type == actor.actor_type,
        AuditLog.details.contains(dict(actor.details)), *(AuditLog.details[name] == cast(value, JSONB) for name, value in what.items()))
    if db.execute(same.limit(1)).first() is None:
        AuditService(db).log(workspace_id, None, READ, resource_type=AUDIT_LOG, details=what)


def _asked(filters: Filters) -> Dict[str, Any]:
    """What they looked for. ``person`` and ``thing`` name somebody the way an erasure finds them (``audit_names``)."""
    thing = {"type": filters.resource_type, "id": filters.resource_id}
    asked = {
        "action": filters.action_prefix, "actor_type": filters.actor_type, "person": filters.person, "agent": filters.agent,
        LOOKED_FOR: {name: value for name, value in thing.items() if value},
        "since": _iso(filters.since), "until": _iso(filters.until),
    }
    return {name: value for name, value in asked.items() if value}


__all__ = ["CHECKED", "EXPORTED", "READ", "check", "check_those_due", "record_feed_read", "record_read", "rows_lost", "state"]
