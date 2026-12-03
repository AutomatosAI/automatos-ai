"""PRD-288 §11.3 (D37) — records older than their type's ``remove_after_days``, removed by a daily job.

``remove_expired_records`` reads every stored package's declarations (``declared.declared_for``: a package whose
files are not all stored, or that declares no records, removes nothing) and, for each type with
``remove_after_days``, removes across the install every record of that module and type made longer ago than
that, in batches (``REMOVE_BATCH``, each its own transaction, so a large backlog never holds a long lock). Then
it leaves one audit row for each workspace, module and type saying how many went (actor ``system``).

``remove_after_days`` is never less than ``keep_days`` (``declared.py`` refuses a type that says otherwise), so
the job never removes a record its type still keeps. Records of a removed package's module are left as they are:
nothing declares their rules any more, and the workspace's manager can export and delete them.

The job is ``module_records.retention`` in ``services/memory_jobs.py``, which registers and schedules the daily
platform jobs (``audit.retention_sweep`` among them), every ``MODULE_RECORD_RETENTION_INTERVAL_SECONDS``.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage, ModuleRecord
from services.module_host.records import clock
from services.module_host.records.audit import DONE_REMOVED_BY_AGE, summary_row
from services.module_host.records.declared import RecordType, declared_for

logger = logging.getLogger(__name__)

REMOVE_BATCH = 1000


def remove_expired_records(db: Session, *, now: Optional[datetime] = None,
                           batch_size: int = REMOVE_BATCH) -> Dict[str, Any]:
    """Remove every record older than its type's ``remove_after_days`` across the install (module docstring), each
    batch committed. ``{"removed": n, "groups": n}``: the records removed, and the (workspace, module, type)
    groups that lost any, each with its audit row."""
    moment = now or clock.now()
    packages = db.query(ModulePackage).filter(ModulePackage.all_files_stored.is_(True)).all()
    removed = groups = 0
    for package in packages:
        for record_type in declared_for(package).types:
            if record_type.remove_after_days is None:
                continue
            counts = _remove_type(db, package.module_id, record_type, moment, batch_size)
            removed += sum(counts.values())
            groups += len(counts)
    logger.info("[module-host] removed %d record(s) past their type's remove_after_days, in %d group(s)",
                removed, groups)
    return {"removed": removed, "groups": groups}


def _remove_type(db: Session, module_id: str, record_type: RecordType, now: datetime,
                 batch_size: int) -> Dict[Any, int]:
    """Remove the type's records made before its cutoff, workspace by workspace: how many in each."""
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
            db.commit()
            counts[workspace_id] = count
    return counts


def _remove_in_batches(db: Session, scope: tuple, batch_size: int) -> int:
    """Delete the records ``scope`` selects, ``batch_size`` at a time, each batch committed. How many."""
    total = 0
    while True:
        ids = [record_id for (record_id,) in db.query(ModuleRecord.id).filter(*scope).limit(batch_size).all()]
        if not ids:
            return total
        deleted = db.query(ModuleRecord).filter(ModuleRecord.id.in_(ids)).delete(synchronize_session=False)
        db.commit()
        total += int(deleted or 0)
        if len(ids) < batch_size:
            return total


__all__ = ["REMOVE_BATCH", "remove_expired_records"]
