"""PRD-313 US-303: does the erasures and purges that waited for a legal hold (§4.8).

It runs when a hold is lifted, and each day for what could not be done then. Each request is asked about again first:
another hold may keep the same. One that fails stays for the next run, and the others go on.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict
from uuid import UUID

from sqlalchemy import or_

from core.workspaces.legal_holds import A_SUBJECT, A_WORKSPACE, AN_ACCOUNT, AN_END_USER, AUDIT_ROWS, WaitingErasure
from services.legal_holds import still_keeps

logger = logging.getLogger(__name__)

# Two runs do not take the same one, and one that was cut short is taken again after this.
_AGAIN_AFTER = timedelta(hours=1)


def run_waiting() -> Dict[str, int]:
    """Does each one that no hold keeps any more. How many were done, still wait, and failed."""
    from core.database.database import SessionLocal

    counts = {"done": 0, "waiting": 0, "failed": 0}
    with SessionLocal() as db:
        ids = [each for (each,) in db.query(WaitingErasure.id).order_by(WaitingErasure.asked_at)]
    for request_id in ids:
        try:
            counts[_run_one(request_id)] += 1
        except Exception:
            logger.exception("[legal_holds] a waiting erasure failed; it is tried again tomorrow")
            counts["failed"] += 1
    return counts


def _run_one(request_id: Any) -> str:
    from core.database.database import SessionLocal

    with SessionLocal() as db:
        request = db.get(WaitingErasure, request_id)
        if request is None:
            return "done"
        if still_keeps(db, request) or not _claim(db, request_id):
            return "waiting"
        db.refresh(request)
        db.expunge(request)
    done = _DO[request.kind](request)
    with SessionLocal() as db:
        if not done:  # for whoever lifts the hold that is still there
            db.query(WaitingErasure).filter_by(id=request_id).update({"tried_at": None})
            db.commit()
            return "waiting"
        db.query(WaitingErasure).filter_by(id=request_id).delete()
        db.commit()
    logger.warning("[legal_holds] did an erasure that had waited for a legal hold: %s, %s", request.kind, request.reference)
    return "done"


def _claim(db: Any, request_id: Any) -> bool:
    now = datetime.now(timezone.utc)
    free = or_(WaitingErasure.tried_at.is_(None), WaitingErasure.tried_at < now - _AGAIN_AFTER)
    taken = db.query(WaitingErasure).filter(WaitingErasure.id == request_id, free).update(
        {"tried_at": now}, synchronize_session=False)
    db.commit()
    return bool(taken)


def _workspace(request: WaitingErasure) -> bool:
    from services.workspace_purge import NOT_SOFT_DELETED, WORKSPACE_NOT_FOUND, purge_workspace_sync

    result = purge_workspace_sync(UUID(str(request.workspace_id)))
    return result.workspace_row_deleted or result.skipped_reason in (NOT_SOFT_DELETED, WORKSPACE_NOT_FOUND)


def _account(request: WaitingErasure) -> bool:
    from services.workspace_purge import delete_account_with_nothing_left

    return delete_account_with_nothing_left(request.subjects[0])


def _subject(request: WaitingErasure) -> bool:
    from core.database.database import SessionLocal
    from services.gdpr_service import erase_data_subject

    with SessionLocal() as db:
        result = erase_data_subject(db, workspace_id=request.workspace_id, subject_id=request.subjects[0],
                                    requested_by=request.requested_by, reference=request.reference)
    return not result["held"] and not result["failed"]


def _end_user(request: WaitingErasure) -> bool:
    from core.database.database import SessionLocal
    from services.end_user_memory import NOT_FOUND, EndUserRefused, erase

    with SessionLocal() as db:
        try:
            return asyncio.run(erase(db, request.workspace_id, request.subjects[0], reference=request.reference))["erased"]
        except EndUserRefused as refused:
            if refused.kind == NOT_FOUND:
                return True
            raise


def _audit_rows(request: WaitingErasure) -> bool:
    from core.database.database import SessionLocal
    from services.audit_erasure import empty_what_waited

    with SessionLocal() as db:
        here = db.get(WaitingErasure, request.id)
        done = here is None or empty_what_waited(db, here)
        db.commit()
    return done


_DO: Dict[str, Callable[[WaitingErasure], bool]] = {
    A_WORKSPACE: _workspace, AN_ACCOUNT: _account, A_SUBJECT: _subject, AN_END_USER: _end_user, AUDIT_ROWS: _audit_rows,
}

__all__ = ["run_waiting"]
