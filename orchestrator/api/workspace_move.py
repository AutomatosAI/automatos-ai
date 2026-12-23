"""PRD-273 US-273-03 — Move a workspace: export it to one file.

* ``POST /api/workspace-move/export`` starts an export of the caller's workspace (the chosen
  categories, an optional passphrase) as a background job: 202 with the job, 409 while
  another export of the workspace is queued or running, 503 when this install has no object
  storage to hold the file.
* ``GET /api/workspace-move/export/{job_id}`` is the job's status, counts and file name.
* ``GET /api/workspace-move/export/{job_id}/file`` downloads the file, once: the first call
  streams it and deletes it afterwards; any later call, or one after the link expired
  (``WORKSPACE_EXPORT_LINK_TTL_HOURS``), is 410.

Owners and admins of the workspace only (``require_workspace_admin``), on both editions; every
export and download is audited (``services/workspace_move/jobs.py``). The file holds personal
data: memories, chats, documents. Plain ``def`` routes over the synchronous session, as AGENTS.md
asks; the download streams from object storage in chunks off the event loop.
"""
from __future__ import annotations

import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.principal import resolve_user_pk
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import get_db
from core.models.workspace_move import READY, WorkspaceMoveJob
from services.workspace_move import import_jobs, jobs, storage
from services.workspace_move.crypto import WrongPassphrase
from services.workspace_move.preview import preview_workspace_file
from services.workspace_move.reader import ImportValidationError, open_zip, validate_archive
from services.workspace_move.rules import CATEGORIES

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/workspace-move", tags=["workspace-move"])

MIN_PASSPHRASE_LENGTH = 12
MAX_PASSPHRASE_LENGTH = 1024
FILE_MEDIA_TYPE = "application/zip"
EXPIRED = "expired"
NO_STORAGE = "This install has no object storage to hold the export file."
BUSY = "This workspace already has an export in progress."
NOT_FOUND = "No such export."
GONE = "This download link has been used or has expired. Start a new export."
UNREADABLE = "The export file could not be read just now. Try the download again."
PERSONAL_DATA = "The file holds personal data: memories, chats and documents. Keep it safe."
IMPORT_DISABLED = "Workspace import is available on self-hosted installs only in this version."
IMPORT_BUSY = "This workspace already has an import in progress."
IMPORT_NOT_FOUND = "No such import."
UPLOAD_CHUNK_BYTES = 256 * 1024
MEGABYTE = 1024 * 1024


class ExportRequest(BaseModel):
    """What to export: §5.2's categories (the defaults when absent; Auto always) and an
    optional passphrase that seals every part but the manifest (§8-Q5)."""

    model_config = ConfigDict(extra="forbid")

    categories: Optional[List[str]] = Field(default=None, max_length=len(CATEGORIES))
    passphrase: Optional[str] = Field(default=None, min_length=MIN_PASSPHRASE_LENGTH, max_length=MAX_PASSPHRASE_LENGTH)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _view(job: WorkspaceMoveJob, now: datetime) -> Dict[str, Any]:
    """The job as the page shows it; a ready job past its link's expiry reads as expired."""
    expired = job.status == READY and job.expires_at is not None and job.expires_at <= now
    return {
        "id": str(job.id),
        "status": EXPIRED if expired else job.status,
        "categories": list(job.categories or []),
        "encrypted": bool(job.encrypted),
        "file_name": job.file_name,
        "size_bytes": job.size_bytes,
        "summary": dict(job.summary or {}),
        "error": job.error,
        "created_at": _iso(job.created_at),
        "started_at": _iso(job.started_at),
        "finished_at": _iso(job.finished_at),
        "expires_at": _iso(job.expires_at),
        "downloaded_at": _iso(job.downloaded_at),
        "notice": PERSONAL_DATA,
    }


@router.post("/export", status_code=status.HTTP_202_ACCEPTED)
def start_export(
    body: ExportRequest,
    background: BackgroundTasks,
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Start exporting this workspace to one file; poll the job, then download it once."""
    if not storage.configured():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=NO_STORAGE)
    categories = tuple(body.categories) if body.categories is not None else None
    try:
        job = jobs.start_export(
            db, ctx.workspace_id, categories=categories, encrypted=bool(body.passphrase),
            requested_by=resolve_user_pk(db, ctx),
        )
    except ValueError as unknown:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(unknown)) from unknown
    except jobs.ExportBusy as busy:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=BUSY) from busy
    view = _view(job, datetime.now(timezone.utc))
    background.add_task(jobs.run_export, job.id, body.passphrase)
    return view


@router.get("/export/{job_id}")
def export_status(
    job_id: UUID,
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The export's status, its counts and its file's name and size."""
    try:
        job = jobs.get_job(db, ctx.workspace_id, job_id)
    except jobs.ExportNotFound as missing:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND) from missing
    return _view(job, datetime.now(timezone.utc))


@router.get("/export/{job_id}/file")
def download_export(
    job_id: UUID,
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """The export file, once. It is deleted after it has been sent; a second call is 410."""
    try:
        key, name, size = jobs.claim_download(db, ctx.workspace_id, job_id, user_id=resolve_user_pk(db, ctx))
    except jobs.ExportNotFound as missing:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND) from missing
    except jobs.ExportGone as gone:
        raise HTTPException(status_code=status.HTTP_410_GONE, detail=GONE) from gone
    try:
        body = storage.open_body(key)
    except (BotoCoreError, ClientError) as unreadable:
        logger.exception("[workspace-move] the file of export %s could not be read", job_id)
        jobs.release_download(db, ctx.workspace_id, job_id)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=UNREADABLE) from unreadable
    headers = {"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"}
    if size is not None:
        headers["Content-Length"] = str(size)
    return StreamingResponse(
        storage.chunks(body), media_type=FILE_MEDIA_TYPE, headers=headers,
        background=BackgroundTask(jobs.discard_file, job_id),
    )


def _require_import_enabled() -> None:
    if not editions.current().workspace_import:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=IMPORT_DISABLED)


def _spool_upload(upload: UploadFile) -> tuple[Path, int]:
    """Stream an uploaded ``.automatos-workspace`` file to disk, enforcing ``WORKSPACE_IMPORT_MAX_UPLOAD_MB``."""
    max_mb = int(config.WORKSPACE_IMPORT_MAX_UPLOAD_MB)
    max_bytes = max_mb * MEGABYTE
    tmp_dir = config.WORKSPACE_EXPORT_TEMP_DIR or None
    fd, raw_path = tempfile.mkstemp(suffix=".automatos-workspace", dir=tmp_dir)
    path = Path(raw_path)
    size = 0
    try:
        with open(fd, "wb") as out:
            while True:
                chunk = upload.file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds the browser upload limit ({max_mb} MB). Use the server CLI command instead.",
                    )
                out.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path, size


def _parse_categories_form(raw: Optional[str]) -> Optional[tuple[str, ...]]:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as bad:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="categories must be a JSON array.") from bad
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="categories must be a list of strings.")
    return tuple(parsed)


def _import_view(job: WorkspaceMoveJob) -> Dict[str, Any]:
    return {
        "id": str(job.id),
        "kind": job.kind,
        "status": job.status,
        "categories": list(job.categories or []),
        "encrypted": bool(job.encrypted),
        "file_name": job.file_name,
        "size_bytes": job.size_bytes,
        "summary": dict(job.summary or {}),
        "error": job.error,
        "created_at": _iso(job.created_at),
        "started_at": _iso(job.started_at),
        "finished_at": _iso(job.finished_at),
    }


@router.get("/capabilities")
def move_capabilities(
    ctx: RequestContext = Depends(require_workspace_admin),
) -> Dict[str, Any]:
    """What workspace-move capabilities this install exposes to workspace owners/admins."""
    return {
        "export_enabled": True,
        "import_enabled": bool(editions.current().workspace_import),
        "storage_configured": storage.configured(),
        "max_upload_mb": int(config.WORKSPACE_IMPORT_MAX_UPLOAD_MB),
        "edition": editions.current_name(),
    }


@router.post("/import/preview")
def preview_import(
    file: UploadFile = File(...),
    passphrase: Optional[str] = Form(default=None, max_length=MAX_PASSPHRASE_LENGTH),
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Validate and preview a ``.automatos-workspace`` file without writing anything."""
    _require_import_enabled()
    staged, _size = _spool_upload(file)
    try:
        result = preview_workspace_file(db, staged, passphrase=passphrase or None)
        return result.to_dict()
    except WrongPassphrase as wrong:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "wrong_passphrase", "message": str(wrong)},
        ) from wrong
    except ImportValidationError as invalid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": invalid.code, "message": invalid.message},
        ) from invalid
    finally:
        staged.unlink(missing_ok=True)


def _preflight_and_queue_import(
    db: Session, ctx: RequestContext, staged: Path, *,
    file_name: Optional[str], size: int, chosen: Optional[tuple[str, ...]], passphrase: Optional[str],
) -> WorkspaceMoveJob:
    """Run fast archive pre-flight and create the queued import job, raising HTTP errors on failure."""
    try:
        with open_zip(staged) as zf:
            validated = validate_archive(
                zf, db, passphrase=passphrase, require_passphrase=True, verify_parts=False,
            )
        return import_jobs.start_import(
            db, ctx.workspace_id,
            categories=chosen if chosen is not None else validated.categories,
            encrypted=validated.encrypted, file_name=file_name, size_bytes=size,
            requested_by=resolve_user_pk(db, ctx),
        )
    except WrongPassphrase as wrong:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "wrong_passphrase", "message": str(wrong)},
        ) from wrong
    except ImportValidationError as invalid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": invalid.code, "message": invalid.message},
        ) from invalid
    except ValueError as unknown:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(unknown)) from unknown
    except import_jobs.ImportBusy as busy:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=IMPORT_BUSY) from busy


@router.post("/import", status_code=status.HTTP_202_ACCEPTED)
def start_import(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    categories: Optional[str] = Form(default=None, max_length=256),
    passphrase: Optional[str] = Form(default=None, max_length=MAX_PASSPHRASE_LENGTH),
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Validate a workspace file and start importing it in the background (local/self-hosted only)."""
    _require_import_enabled()
    chosen = _parse_categories_form(categories)
    staged, size = _spool_upload(file)
    try:
        job = _preflight_and_queue_import(
            db, ctx, staged, file_name=file.filename, size=size,
            chosen=chosen, passphrase=passphrase or None,
        )
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    view = _import_view(job)
    background.add_task(import_jobs.run_import, job.id, staged, passphrase or None)
    return view


@router.get("/import/{job_id}")
def import_status(
    job_id: UUID,
    ctx: RequestContext = Depends(require_workspace_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return an import job's status, category outcomes, Reconnect list, and re-indexing progress."""
    _require_import_enabled()
    try:
        job = import_jobs.get_import_job(db, ctx.workspace_id, job_id)
    except import_jobs.ImportNotFound as missing:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=IMPORT_NOT_FOUND) from missing
    return _import_view(job)
