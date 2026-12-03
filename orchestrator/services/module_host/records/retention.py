"""PRD-288 §11.3 (D37) — records older than their type's ``remove_after_days``, removed by a daily job.

``remove_expired_records`` reads every stored package's declarations (``declared.declared_for``: a package whose
files are not all stored, or that declares no records, removes nothing) and, for each type with
``remove_after_days``, removes across the install every record of that module and type made longer ago than
that, in batches (``REMOVE_BATCH``, each its own transaction, so a large backlog never holds a long lock). It
leaves one audit row for each workspace, module and type saying how many went (actor ``system``), in the same
transaction as that group's last batch, so a crash never leaves the last removals without their row.

Each module and type is removed on its own: one that fails is logged and rolled back, the job goes on to the
next, and raises at the end (``RetentionFailed``) when any failed.

``remove_after_days`` is never less than ``keep_days`` (``declared.py`` refuses a type that says otherwise), so
the job never removes a record its type still keeps. Records of a removed package's module are left as they are:
nothing declares their rules any more, and the workspace's manager can export and delete them.

The job is ``module_records.retention`` in ``services/memory_jobs.py``, which registers and schedules the daily
platform jobs (``audit.retention_sweep`` among them), every ``MODULE_RECORD_RETENTION_INTERVAL_SECONDS``.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage, ModuleRecord
from services.module_host.records import clock
from services.module_host.records.audit import DONE_REMOVED_BY_AGE, summary_row
from services.module_host.records.declared import RecordType, declared_for

logger = logging.getLogger(__name__)

REMOVE_BATCH = 1000


class RetentionFailed(RuntimeError):
    """The removal failed for one or more (module, type); every other one was removed."""


def remove_expired_records(db: Session, *, now: Optional[datetime] = None,
                           batch_size: int = REMOVE_BATCH) -> Dict[str, Any]:
    """Remove every record older than its type's ``remove_after_days`` across the install (module docstring), each
    batch committed. ``{"removed": n, "groups": n}``: the records removed, and the (workspace, module, type)
    groups that lost any, each with its audit row. ``RetentionFailed`` at the end when any (module, type) failed."""
    moment = now or clock.now()
    removed = groups = 0
    failed = []
    for module_id, record_type in _expiring(db):
        try:
            counts = _remove_type(db, module_id, record_type, moment, batch_size)
        except Exception:
            logger.exception("[module-host] removing %s records of %s past remove_after_days failed",
                             record_type.name, module_id)
            db.rollback()
            failed.append(f"{module_id}/{record_type.name}")
            continue
        removed += sum(counts.values())
        groups += len(counts)
    logger.info("[module-host] removed %d record(s) past their type's remove_after_days, in %d group(s)",
                removed, groups)
    if failed:
        raise RetentionFailed(f"Removing expired module records failed for: {', '.join(failed)}")
    return {"removed": removed, "groups": groups}


def _expiring(db: Session) -> List[Tuple[str, RecordType]]:
    """Every (module id, type) with ``remove_after_days``, from the stored packages, read before anything is
    removed (a rollback later expires the packages)."""
    packages = db.query(ModulePackage).filter(ModulePackage.all_files_stored.is_(True)).all()
    return [(package.module_id, record_type) for package in packages for record_type in declared_for(package).types
            if record_type.remove_after_days is not None]


def _remove_type(db: Session, module_id: str, record_type: RecordType, now: datetime,
                 batch_size: int) -> Dict[Any, int]:
    """Remove the type's records made before its cutoff, workspace by workspace: how many in each. Each group's
    audit row commits with its last batch."""
    cutoff = now - timedelta(days=record_type.remove_after_days)
    scope = (ModuleRecord.module_id == module_id, ModuleRecord.type == record_type.name,
             ModuleRecord.created_at < cutoff)
    workspaces = [workspace_id for (workspace_id,) in
                  db.query(ModuleRecord.workspace_id).filter(*scope).distinct().all()]
    counts = {}
    for workspace_id in workspaces:
        count = _remove_in_batches(db, (*scope, ModuleRecord.workspace_id == workspace_id), batch_size)
        if count:
            details = {"type": record_type.name, "removed": count, "remove_after_days": record_type.remove_after_days}
            db.add(summary_row(workspace_id, DONE_REMOVED_BY_AGE, module_id, details))
            counts[workspace_id] = count
        db.commit()
    return counts


def _remove_in_batches(db: Session, scope: tuple, batch_size: int) -> int:
    """Delete the records ``scope`` selects, ``batch_size`` at a time. How many. Every batch but the last is
    committed; the last is left in the open transaction, for the caller's audit row to commit with it (one id more
    than a batch is read, to know whether another batch follows)."""
    total = 0
    while True:
        ids = [record_id for (record_id,) in db.query(ModuleRecord.id).filter(*scope).limit(batch_size + 1).all()]
        batch = ids[:batch_size]
        if batch:
            deleted = db.query(ModuleRecord).filter(ModuleRecord.id.in_(batch)).delete(synchronize_session=False)
            total += int(deleted or 0)
        if len(ids) <= batch_size:
            return total
        db.commit()


__all__ = ["REMOVE_BATCH", "RetentionFailed", "remove_expired_records"]
