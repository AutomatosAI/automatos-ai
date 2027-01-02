"""PRD-328 Wave 2: Postgres `trajectories` CRUD, ref-counted blob cleanup, retention & GDPR erasure."""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from core.jobs.registry import CATCH_UP_LATEST, job_handler
from core.models.trajectories import TrajectoryRecord
from services.trajectories.storage import (
    INLINE_FALLBACK_MAX_BYTES,
    blob_object_key,
    delete_object_if_exists,
    get_trajectory_jsonl,
    put_trajectory_jsonl,
    storage_configured,
    validate_sha256_urn,
)

logger = logging.getLogger(__name__)

PRUNE_JOB_KIND = "trajectories.prune_expired"
DEFAULT_RETENTION_DAYS = 90


class TrajectoryTooLargeWithoutStorageError(ValueError):
    """Raised when inline fallback exceeds 256 KiB and S3/MinIO storage is unconfigured."""


def _retention_days() -> int:
    try:
        from config import config

        return max(1, int(getattr(config, "TRAJECTORY_RETENTION_DAYS", DEFAULT_RETENTION_DAYS)))
    except (ImportError, TypeError, ValueError):
        return DEFAULT_RETENTION_DAYS


def _safe_blob_digests(digests: Sequence[str]) -> List[str]:
    out: List[str] = []
    for raw in digests:
        valid = validate_sha256_urn(raw)
        if valid not in out:
            out.append(valid)
    return out


def _prepare_storage_payload(workspace_id: UUID, record_id: UUID, jsonl_text: str) -> tuple[str, Optional[str], Optional[str]]:
    encoded_bytes = jsonl_text.encode("utf-8")
    sha256 = hashlib.sha256(encoded_bytes).hexdigest()
    storage_key = put_trajectory_jsonl(workspace_id, record_id, jsonl_text) if storage_configured() else None
    if storage_key is not None:
        return sha256, storage_key, None
    if len(encoded_bytes) > INLINE_FALLBACK_MAX_BYTES:
        raise TrajectoryTooLargeWithoutStorageError(
            f"Trajectory exceeds {INLINE_FALLBACK_MAX_BYTES} byte inline limit while object storage is unconfigured."
        )
    return sha256, None, jsonl_text


def create_trajectory_record(
    db: Session,
    *,
    workspace_id: UUID,
    jsonl_text: str,
    source_kind: str,
    source_runtime: str,
    status: str,
    title: str,
    source_id: Optional[str] = None,
    otel_trace_id: Optional[str] = None,
    blob_digests: Sequence[str] = (),
    step_count: int = 0,
    action_count: int = 0,
    failed_action_count: int = 0,
    canonical_action_count: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
    interrupted_actions: Sequence[Dict[str, str]] = (),
    created_by: Optional[str] = None,
) -> TrajectoryRecord:
    """Persist a redacted ATIF v2.0 trajectory (always ``pii_redacted=True`` per D2/D3)."""
    record_id = uuid4()
    sha256, storage_key, inline_jsonl = _prepare_storage_payload(workspace_id, record_id, jsonl_text)

    now = datetime.now(timezone.utc)
    row = TrajectoryRecord(
        id=record_id,
        workspace_id=workspace_id,
        source_kind=source_kind[:32], source_id=source_id[:128] if source_id else None,
        source_runtime=source_runtime[:64], status=status[:32], title=(title or "")[:255],
        otel_trace_id=otel_trace_id[:64] if otel_trace_id else None,
        trajectory_sha256=sha256, storage_key=storage_key, inline_jsonl=inline_jsonl,
        blob_digests=_safe_blob_digests(blob_digests),
        step_count=step_count, action_count=action_count, failed_action_count=failed_action_count,
        canonical_action_count=canonical_action_count, input_tokens=input_tokens, output_tokens=output_tokens,
        estimated_cost_usd=round(float(estimated_cost_usd), 6), interrupted_actions=list(interrupted_actions),
        pii_redacted=True, created_by=str(created_by)[:128] if created_by else None,
        created_at=now, expires_at=now + timedelta(days=_retention_days()),
    )
    db.add(row)
    try:
        db.commit()
    except Exception:  # noqa: BLE001 — rollback DB and delete orphaned S3 object before re-raising
        db.rollback()
        if storage_key:
            delete_object_if_exists(storage_key)
        raise
    db.refresh(row)
    return row


def list_trajectories(
    db: Session,
    workspace_id: UUID,
    *,
    source_kind: Optional[str] = None,
    source_runtime: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[TrajectoryRecord]:
    query = db.query(TrajectoryRecord).filter(TrajectoryRecord.workspace_id == workspace_id)
    if source_kind:
        query = query.filter(TrajectoryRecord.source_kind == source_kind)
    if source_runtime:
        query = query.filter(TrajectoryRecord.source_runtime == source_runtime)
    if status:
        query = query.filter(TrajectoryRecord.status == status)
    return (
        query.order_by(TrajectoryRecord.created_at.desc())
        .offset(max(0, offset))
        .limit(min(max(1, limit), 200))
        .all()
    )


def get_trajectory_record(db: Session, workspace_id: UUID, record_id: UUID) -> Optional[TrajectoryRecord]:
    return (
        db.query(TrajectoryRecord)
        .filter(TrajectoryRecord.id == record_id, TrajectoryRecord.workspace_id == workspace_id)
        .first()
    )


def read_trajectory_jsonl(record: TrajectoryRecord) -> Optional[str]:
    if record.storage_key:
        fetched = get_trajectory_jsonl(record.storage_key)
        if fetched is not None:
            return fetched
    return record.inline_jsonl


def _referenced_blob_digests_in_workspace(db: Session, workspace_id: UUID) -> set[str]:
    rows = db.query(TrajectoryRecord.blob_digests).filter(TrajectoryRecord.workspace_id == workspace_id).all()
    referenced: set[str] = set()
    for (digests,) in rows:
        if isinstance(digests, list):
            referenced.update(str(d) for d in digests)
    return referenced


def _cleanup_s3_after_db_commit(db: Session, removed: Sequence[tuple[UUID, Optional[str], List[str]]]) -> int:
    """Delete S3 trajectory files and unreferenced workspace blobs AFTER DB rows are committed deleted."""
    by_ws: Dict[UUID, set[str]] = {}
    for ws_id, storage_key, digests in removed:
        if storage_key:
            delete_object_if_exists(storage_key)
        if digests:
            by_ws.setdefault(ws_id, set()).update(digests)

    deleted_blobs = 0
    for ws_id, candidate_digests in by_ws.items():
        still_used = _referenced_blob_digests_in_workspace(db, ws_id)
        for digest in candidate_digests - still_used:
            try:
                if delete_object_if_exists(blob_object_key(ws_id, digest)):
                    deleted_blobs += 1
            except ValueError:
                continue
    return deleted_blobs


def delete_trajectory_record(db: Session, workspace_id: UUID, record_id: UUID) -> bool:
    """Commit DB row deletion first, then clean up trajectory object and unreferenced blobs."""
    row = get_trajectory_record(db, workspace_id, record_id)
    if row is None:
        return False
    removed = [(row.workspace_id, row.storage_key, list(row.blob_digests or []))]
    db.delete(row)
    db.commit()
    _cleanup_s3_after_db_commit(db, removed)
    return True


def prune_expired_trajectories(db: Session, *, now: Optional[datetime] = None) -> Dict[str, int]:
    """Delete trajectories past ``expires_at`` with commit-first ref-counted workspace blob cleanup."""
    cutoff = now or datetime.now(timezone.utc)
    expired = (
        db.query(TrajectoryRecord)
        .filter(TrajectoryRecord.expires_at.isnot(None), TrajectoryRecord.expires_at <= cutoff)
        .limit(500)
        .all()
    )
    if not expired:
        return {"deleted_trajectories": 0, "deleted_blobs": 0}
    removed = [(r.workspace_id, r.storage_key, list(r.blob_digests or [])) for r in expired]
    for row in expired:
        db.delete(row)
    db.commit()
    deleted_blobs = _cleanup_s3_after_db_commit(db, removed)
    return {"deleted_trajectories": len(removed), "deleted_blobs": deleted_blobs}


def erase_user_trajectories(db: Session, *, workspace_id: UUID, subject_id: str) -> Dict[str, int]:
    """GDPR Art. 17 subject erasure: delete trajectory rows & unreferenced blobs created by ``subject_id``."""
    clean_subject = str(subject_id or "").strip()
    if not clean_subject:
        return {"deleted_trajectories": 0, "deleted_blobs": 0}
    rows = (
        db.query(TrajectoryRecord)
        .filter(TrajectoryRecord.workspace_id == workspace_id, TrajectoryRecord.created_by == clean_subject)
        .all()
    )
    if not rows:
        return {"deleted_trajectories": 0, "deleted_blobs": 0}
    removed = [(r.workspace_id, r.storage_key, list(r.blob_digests or [])) for r in rows]
    for row in rows:
        db.delete(row)
    db.commit()
    deleted_blobs = _cleanup_s3_after_db_commit(db, removed)
    return {"deleted_trajectories": len(removed), "deleted_blobs": deleted_blobs}


def serialize_trajectory_summary(row: TrajectoryRecord) -> Dict[str, Any]:
    return {
        "id": str(row.id),
        "workspace_id": str(row.workspace_id),
        "source_kind": row.source_kind,
        "source_id": row.source_id,
        "source_runtime": row.source_runtime,
        "status": row.status,
        "title": row.title,
        "otel_trace_id": row.otel_trace_id,
        "trajectory_sha256": row.trajectory_sha256,
        "step_count": row.step_count,
        "action_count": row.action_count,
        "failed_action_count": row.failed_action_count,
        "canonical_action_count": row.canonical_action_count,
        "input_tokens": row.input_tokens,
        "output_tokens": row.output_tokens,
        "estimated_cost_usd": row.estimated_cost_usd,
        "interrupted_actions": list(row.interrupted_actions or []),
        "pii_redacted": bool(row.pii_redacted),
        "created_by": row.created_by,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "expires_at": row.expires_at.isoformat() if row.expires_at else None,
    }


@job_handler(PRUNE_JOB_KIND, concurrency=1, catch_up=CATCH_UP_LATEST)
async def handle_prune_expired_trajectories_job(_job: Any) -> Dict[str, int]:
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return prune_expired_trajectories(db)
    finally:
        db.close()
