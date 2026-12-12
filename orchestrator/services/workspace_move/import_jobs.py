"""PRD-273 Wave 2 — background import job lifecycle (``workspace_move_jobs`` with ``kind='import'``).

* ``start_import`` records a ``queued`` import job; the table's partial unique index
  (``uq_workspace_move_jobs_active``) enforces one active import per workspace at a time
  (``ImportBusy`` -> 409). Stale jobs past ``WORKSPACE_IMPORT_JOB_TIMEOUT_MINUTES`` are failed first.
* ``run_import`` claims the job, runs ``import_workspace_file`` with live summary updates per
  category and per re-indexed document, marks the job ``ready`` (completed) or ``failed``
  (with a safe message), and ALWAYS deletes the staged temporary file in ``finally``.
* Every import is audited (``workspace_move:import``) like exports and GDPR operations.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from uuid import UUID, uuid4

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import config
from core.models.workspace_move import ACTIVE_STATUSES, FAILED, IMPORT, QUEUED, READY, RUNNING, WorkspaceMoveJob
from services.workspace_move.crypto import WrongPassphrase
from services.workspace_move.importer import import_workspace_file
from services.workspace_move.reader import ImportValidationError
from services.workspace_move.rules import resolve_categories

logger = logging.getLogger(__name__)

SessionFactory = Callable[[], Session]
AUDIT_IMPORT = "workspace_move:import"
ACTIVE_INDEX = "uq_workspace_move_jobs_active"
FAILED_GENERIC = "The import failed. The server log has the details."
FAILED_STALE = "The import stopped before it finished (the server restarted). Start it again."
_NO_SYNC = {"synchronize_session": False}


class ImportBusy(RuntimeError):
    """The workspace already has an import queued or running."""


class ImportNotFound(LookupError):
    """No import of this workspace has that id."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _open_session() -> Session:
    from core.database.database import SessionLocal

    return SessionLocal()


def _add_audit(db: Session, workspace_id: UUID | str, user_id: Optional[int], **details: Any) -> None:
    """Attach an audit entry to ``db``'s active transaction (fail-closed on commit)."""
    from core.workspaces.audit import AuditService

    AuditService(db).add(
        workspace_id=str(workspace_id),
        user_id=user_id,
        actor_type="user" if user_id is not None else "system",
        action=AUDIT_IMPORT,
        resource_type="workspace",
        resource_id=str(workspace_id),
        details=details,
    )


def fail_stale_imports(db: Session, now: datetime, workspace_id: Optional[UUID | str] = None) -> int:
    """Fail queued and running imports older than the configured timeout."""
    cutoff = now - timedelta(minutes=int(config.WORKSPACE_IMPORT_JOB_TIMEOUT_MINUTES))
    stmt = update(WorkspaceMoveJob).where(
        WorkspaceMoveJob.kind == IMPORT,
        WorkspaceMoveJob.status.in_(ACTIVE_STATUSES),
        WorkspaceMoveJob.created_at < cutoff,
    )
    if workspace_id is not None:
        stmt = stmt.where(WorkspaceMoveJob.workspace_id == workspace_id)
    count = db.execute(
        stmt.values(status=FAILED, error=FAILED_STALE, finished_at=now),
        execution_options=_NO_SYNC,
    ).rowcount
    db.commit()
    return int(count or 0)


def start_import(
    db: Session,
    workspace_id: UUID | str,
    *,
    categories: Optional[Tuple[str, ...]],
    encrypted: bool,
    file_name: Optional[str],
    size_bytes: Optional[int],
    requested_by: Optional[int],
    now: Optional[datetime] = None,
) -> WorkspaceMoveJob:
    """Record a queued import job. Raises ValueError on unknown category and ImportBusy on conflict."""
    chosen = resolve_categories(categories)
    fail_stale_imports(db, now or _now(), workspace_id)
    job = WorkspaceMoveJob(
        id=uuid4(),
        workspace_id=workspace_id,
        kind=IMPORT,
        status=QUEUED,
        categories=list(chosen),
        encrypted=encrypted,
        requested_by=requested_by,
        file_name=(file_name or "workspace.automatos-workspace")[:255],
        size_bytes=size_bytes,
        summary={"categories": {}, "reindex": {"total": 0, "completed": 0, "failed": 0, "status": "queued"}},
    )
    db.add(job)
    _add_audit(db, workspace_id, requested_by, event="started", job_id=str(job.id),
               categories=list(chosen), encrypted=encrypted)
    try:
        db.commit()
    except IntegrityError as conflict:
        db.rollback()
        if getattr(getattr(conflict.orig, "diag", None), "constraint_name", None) != ACTIVE_INDEX:
            raise
        raise ImportBusy("This workspace already has an import in progress.") from conflict
    return job


def _claim_run(db: Session, job_id: UUID) -> Optional[WorkspaceMoveJob]:
    claimed = db.execute(
        update(WorkspaceMoveJob)
        .where(WorkspaceMoveJob.id == job_id, WorkspaceMoveJob.status == QUEUED)
        .values(status=RUNNING, started_at=_now()),
        execution_options=_NO_SYNC,
    ).rowcount
    db.commit()
    return db.get(WorkspaceMoveJob, job_id) if claimed else None


def _update_summary(job_id: UUID, patch: Dict[str, Any]) -> None:
    """Persist intermediate category / re-indexing progress on a dedicated session."""
    db = _open_session()
    try:
        job = db.get(WorkspaceMoveJob, job_id)
        if job is None or job.status != RUNNING:
            return
        merged = dict(job.summary or {})
        merged.update(patch)
        db.execute(
            update(WorkspaceMoveJob)
            .where(WorkspaceMoveJob.id == job_id, WorkspaceMoveJob.status == RUNNING)
            .values(summary=merged),
            execution_options=_NO_SYNC,
        )
        db.commit()
    except Exception:  # noqa: BLE001 — best-effort progress persistence must not abort import
        db.rollback()
        logger.debug("[workspace-move] could not persist progress for import %s", job_id, exc_info=True)
    finally:
        db.close()


def _finish(
    db: Session, job_id: UUID, workspace_id: UUID | str, requested_by: Optional[int], **values: Any,
) -> bool:
    done = db.execute(
        update(WorkspaceMoveJob)
        .where(WorkspaceMoveJob.id == job_id, WorkspaceMoveJob.status == RUNNING)
        .values(finished_at=_now(), **values),
        execution_options=_NO_SYNC,
    ).rowcount
    if done:
        summary = values.get("summary") if isinstance(values.get("summary"), dict) else {}
        cat_status = {k: v.get("status") for k, v in (summary.get("categories") or {}).items() if isinstance(v, dict)}
        _add_audit(
            db, workspace_id, requested_by, event="finished", job_id=str(job_id),
            status=values.get("status"), categories=cat_status, has_error=bool(values.get("error")),
        )
    db.commit()
    return bool(done)


def _is_job_still_running(job_id: UUID) -> bool:
    chk = _open_session()
    try:
        row = chk.get(WorkspaceMoveJob, job_id, populate_existing=True)
        return row is not None and row.status == RUNNING
    finally:
        chk.close()


def _failure_message(exc: BaseException) -> str:
    if isinstance(exc, (ImportValidationError, WrongPassphrase)):
        return str(exc)
    return FAILED_GENERIC


def run_import(job_id: UUID, staged_path: Path | str, passphrase: Optional[str] = None) -> None:
    """Background task: import the staged archive, update live progress, and remove the staged file."""
    path = Path(staged_path)
    db = _open_session()
    try:
        job = _claim_run(db, job_id)
        if job is None:
            return
        cat_progress: Dict[str, Any] = {}

        def _on_category(cat: str, info: Dict[str, Any]) -> None:
            cat_progress[cat] = info
            _update_summary(job_id, {"categories": dict(cat_progress)})

        def _on_reindex(progress: Dict[str, Any]) -> None:
            _update_summary(job_id, {"reindex": dict(progress)})

        def _before_category(_cat: str) -> None:
            if not _is_job_still_running(job_id):
                raise RuntimeError("Import job is no longer running.")

        work_db = _open_session()
        try:
            outcome = import_workspace_file(
                work_db,
                job.workspace_id,
                path,
                importer_user_id=job.requested_by,
                categories=tuple(job.categories or ()) or None,
                passphrase=passphrase,
                on_category=_on_category,
                on_reindex_progress=_on_reindex,
                before_category=_before_category,
            )
        finally:
            work_db.close()

        summary = outcome.to_summary()
        error = None if outcome.all_succeeded else "One or more categories failed; see summary for details."
        _finish(db, job_id, job.workspace_id, job.requested_by, status=READY, summary=summary, error=error)
    except Exception as failure:  # noqa: BLE001 — background task top-level boundary; never raises
        logger.exception("[workspace-move] import %s failed", job_id)
        db.rollback()
        failed_job = db.get(WorkspaceMoveJob, job_id)
        if failed_job is not None:
            _finish(db, job_id, failed_job.workspace_id, failed_job.requested_by,
                    status=FAILED, error=_failure_message(failure))
    finally:
        db.close()
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("[workspace-move] could not delete staged import file %s", path)


def get_import_job(db: Session, workspace_id: UUID | str, job_id: UUID) -> WorkspaceMoveJob:
    """Fetch an import job owned by ``workspace_id``; expire stale runs first."""
    fail_stale_imports(db, _now(), workspace_id)
    job = db.get(WorkspaceMoveJob, job_id, populate_existing=True)
    if job is None or str(job.workspace_id) != str(workspace_id) or job.kind != IMPORT:
        raise ImportNotFound("No such import.")
    return job


__all__ = ["ImportBusy", "ImportNotFound", "fail_stale_imports", "get_import_job", "run_import", "start_import"]
