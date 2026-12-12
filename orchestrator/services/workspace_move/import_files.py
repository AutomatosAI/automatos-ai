"""PRD-273 US-273-07 (§5.4 step 8) — restore document and Deliverable files from ``files/<sha256>``
and queue restored documents for RAG re-indexing with live progress reporting.

Files stream directly from the archive to disk via ``shutil.copyfile`` / ``storage.upload``
(never calling ``read_bytes()`` into RAM). Temp files are cleaned up on every error path.
"""
from __future__ import annotations

import asyncio
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from services.workspace_move import storage
from services.workspace_move.crypto import FileKey
from services.workspace_move.files import FILES_PREFIX, GENERATED, GENERATED_PREFIX, STORED
from services.workspace_move.reader import MEGABYTE, iter_entry_chunks

logger = logging.getLogger(__name__)

_SAFE_NAME = re.compile(r"[^a-zA-Z0-9._-]+")
ProgressCallback = Callable[[Dict[str, Any]], None]


@dataclass(frozen=True)
class RestoredDocument:
    """One restored document ready to be re-indexed on the target's vector store."""

    document_id: int
    filename: str
    file_type: str
    local_path: Optional[Path]
    s3_key: Optional[str]
    owns_local_path: bool = True


def _safe_filename(name: Optional[str], fallback: str) -> str:
    base = Path(str(name or "").replace("\x00", "")).name
    cleaned = _SAFE_NAME.sub("_", base).strip("._")
    return cleaned[:180] if cleaned else fallback


def _safe_suffix(name: Optional[str]) -> str:
    safe = _safe_filename(name, "")
    suffix = Path(safe).suffix[:16]
    return suffix if suffix and "/" not in suffix and "\\" not in suffix else ""


def _spool_archive_file(zf: Any, entry_name: str, key: Optional[FileKey], suffix: str) -> Path:
    """Stream one ``files/<sha256>`` entry to a temporary file on disk and return its path."""
    max_bytes = int(config.WORKSPACE_IMPORT_MAX_PART_MB) * MEGABYTE
    tmp_dir = config.WORKSPACE_EXPORT_TEMP_DIR or None
    fd, raw_path = tempfile.mkstemp(suffix=suffix, dir=tmp_dir)
    path = Path(raw_path)
    try:
        with open(fd, "wb") as out:
            for chunk in iter_entry_chunks(zf, entry_name, key, max_bytes=max_bytes):
                out.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def cleanup_restored_docs(docs: Iterable[RestoredDocument]) -> None:
    """Unlink any remaining owned temp files for ``docs``."""
    for doc in docs:
        if doc.owns_local_path and doc.local_path is not None:
            doc.local_path.unlink(missing_ok=True)


def _restore_document_file(
    db: Session, workspace_id: UUID, doc_id: int, filename: str, temp_path: Path,
) -> RestoredDocument:
    """Upload a restored document file to target storage (when configured) and update its DB row.

    Always unlinks ``temp_path`` immediately so temp disk usage stays O(1) across large archives.
    """
    safe = _safe_filename(filename, f"document_{doc_id}")
    s3_key: Optional[str] = None
    final_local: Optional[Path] = None
    try:
        if storage.configured():
            from modules.documents.thumbnails.store import documents_bucket

            bucket = documents_bucket()
            s3_key = f"workspaces/{workspace_id}/documents/{doc_id}_{safe}"
            with open(temp_path, "rb") as fh:
                storage.upload(fh, s3_key)
            new_file_path = f"s3://{bucket}/{s3_key}"
        else:
            from api import documents as doc_api

            doc_api.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            final_local = doc_api.UPLOAD_DIR / f"import_{workspace_id}_{doc_id}_{safe}"
            shutil.copyfile(temp_path, final_local)
            new_file_path = str(final_local)
    finally:
        temp_path.unlink(missing_ok=True)

    row = db.execute(
        text("UPDATE documents SET file_path = :fp, status = 'pending', chunk_count = 0 "
             "WHERE id = :id AND workspace_id = :ws RETURNING file_type, COALESCE(original_filename, filename)"),
        {"fp": new_file_path, "id": doc_id, "ws": str(workspace_id)},
    ).first()
    file_type = str(row[0] or "text") if row else "text"
    resolved_name = str(row[1] or safe) if row else safe
    return RestoredDocument(
        document_id=doc_id, filename=resolved_name, file_type=file_type,
        local_path=final_local, s3_key=s3_key, owns_local_path=False,
    )


def _restore_deliverable_file(
    db: Session, workspace_id: UUID, deliv_id: str, filename: str, temp_path: Path,
) -> bool:
    """Restore a Deliverable's bytes into generated storage or target S3 prefix."""
    row = db.execute(
        text("SELECT storage_type FROM deliverables WHERE id::text = :id AND workspace_id = :ws"),
        {"id": str(deliv_id), "ws": str(workspace_id)},
    ).first()
    if row is None:
        return False
    storage_type = str(row[0] or GENERATED)
    safe = _safe_filename(filename, f"deliverable_{deliv_id}")
    if storage_type == GENERATED:
        from modules.documents.thumbnails.store import generated_dir, generated_s3_key

        unique_name = f"{str(deliv_id)[:8]}_{safe}"
        dest_dir = generated_dir(str(workspace_id))
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(temp_path, dest_dir / unique_name)
        if storage.configured():
            with open(temp_path, "rb") as fh:
                storage.upload(fh, generated_s3_key(str(workspace_id), unique_name))
        new_path, new_storage_type = f"{GENERATED_PREFIX}{unique_name}", GENERATED
    elif storage.configured():
        from modules.documents.thumbnails.store import documents_bucket

        key = f"workspaces/{workspace_id}/deliverables/{deliv_id}_{safe}"
        with open(temp_path, "rb") as fh:
            storage.upload(fh, key)
        new_path, new_storage_type = f"s3://{documents_bucket()}/{key}", STORED
    else:
        return False

    db.execute(
        text("UPDATE deliverables SET file_path = :fp, storage_type = :st "
             "WHERE id::text = :id AND workspace_id = :ws"),
        {"fp": new_path, "st": new_storage_type, "id": str(deliv_id), "ws": str(workspace_id)},
    )
    return True


def _restore_one_entry(
    db: Session, zf: Any, key: Optional[FileKey], entry: Mapping[str, Any],
    *, names_in_zip: set[str], seen_targets: set[tuple[str, str]],
    target_workspace_id: UUID, id_maps: Mapping[str, Mapping[str, str]],
) -> tuple[Optional[RestoredDocument], str]:
    tbl, old_id, sha, name = entry.get("table"), entry.get("id"), entry.get("sha256"), entry.get("name")
    if not (isinstance(tbl, str) and old_id is not None and isinstance(sha, str)):
        return None, "skipped"
    zip_entry = f"{FILES_PREFIX}{sha}"
    mapped_id = id_maps.get(tbl, {}).get(str(old_id))
    if zip_entry not in names_in_zip or mapped_id is None:
        return None, "skipped"
    target_key = (tbl, str(mapped_id))
    if target_key in seen_targets:
        return None, "skipped"
    seen_targets.add(target_key)

    temp_path = _spool_archive_file(zf, zip_entry, key, suffix=_safe_suffix(name))
    try:
        if tbl == "documents":
            return _restore_document_file(db, target_workspace_id, int(mapped_id), str(name or ""), temp_path), "documents"
        if tbl == "deliverables":
            ok = _restore_deliverable_file(db, target_workspace_id, str(mapped_id), str(name or ""), temp_path)
            temp_path.unlink(missing_ok=True)
            return None, ("deliverables" if ok else "skipped")
        temp_path.unlink(missing_ok=True)
        return None, "skipped"
    except (BotoCoreError, ClientError, OSError, ValueError):
        temp_path.unlink(missing_ok=True)
        logger.warning("[workspace-move] failed restoring file for %s:%s", tbl, mapped_id, exc_info=True)
        return None, "skipped"


def restore_files(
    db: Session,
    zf: Any,
    key: Optional[FileKey],
    index_rows: Iterable[Mapping[str, Any]],
    *,
    target_workspace_id: UUID,
    id_maps: Mapping[str, Mapping[str, str]],
) -> tuple[List[RestoredDocument], Dict[str, int]]:
    """Restore every file listed in ``files/index.jsonl`` whose parent row was imported."""
    restored_docs: List[RestoredDocument] = []
    counts = {"documents": 0, "deliverables": 0, "skipped": 0}
    names_in_zip = set(zf.namelist())
    seen_targets: set[tuple[str, str]] = set()
    try:
        for entry in index_rows:
            doc, bucket = _restore_one_entry(
                db, zf, key, entry, names_in_zip=names_in_zip, seen_targets=seen_targets,
                target_workspace_id=target_workspace_id, id_maps=id_maps,
            )
            counts[bucket] += 1
            if doc is not None:
                restored_docs.append(doc)
    except BaseException:
        cleanup_restored_docs(restored_docs)
        raise
    return restored_docs, counts


def _spool_s3_object(s3_key: str, suffix: str) -> Path:
    tmp_dir = config.WORKSPACE_EXPORT_TEMP_DIR or None
    fd, raw_path = tempfile.mkstemp(suffix=suffix, dir=tmp_dir)
    path = Path(raw_path)
    try:
        body = storage.open_body(s3_key)
        with open(fd, "wb") as out:
            for chunk in storage.chunks(body):
                out.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _run_async(coro: Any) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(coro)
    finally:
        loop.close()


def ingest_restored_document(workspace_id: UUID, doc: RestoredDocument) -> bool:
    """Ingest one restored document into the target's vector store via ``DocumentManager``."""
    from api import documents as doc_api

    temp_download: Optional[Path] = None
    ingest_path = doc.local_path
    if (ingest_path is None or not ingest_path.is_file()) and doc.s3_key:
        temp_download = _spool_s3_object(doc.s3_key, suffix=_safe_suffix(doc.filename))
        ingest_path = temp_download
    if ingest_path is None or not ingest_path.is_file():
        return False
    try:
        manager = doc_api.get_document_manager(str(workspace_id))
        doc_type = doc_api.processing_type(doc.file_type)
        _run_async(manager._process_document(
            doc.document_id, str(ingest_path), doc_type, s3_key=doc.s3_key, filename=doc.filename,
        ))
        return True
    finally:
        if temp_download is not None:
            temp_download.unlink(missing_ok=True)


def reindex_documents(
    workspace_id: UUID,
    docs: List[RestoredDocument],
    *,
    on_progress: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Re-index restored documents sequentially while reporting live progress counts."""
    total = len(docs)
    progress: Dict[str, Any] = {
        "total": total, "completed": 0, "failed": 0,
        "status": "done" if total == 0 else "running",
    }
    if on_progress is not None:
        on_progress(dict(progress))
    for doc in docs:
        try:
            ok = ingest_restored_document(workspace_id, doc)
            progress["completed" if ok else "failed"] += 1
        except Exception:  # noqa: BLE001 — per-document isolation so one bad PDF never stops the rest
            logger.warning("[workspace-move] re-indexing document %s failed", doc.document_id, exc_info=True)
            progress["failed"] += 1
        finally:
            if doc.owns_local_path and doc.local_path is not None:
                doc.local_path.unlink(missing_ok=True)
        if on_progress is not None:
            on_progress(dict(progress))
    progress["status"] = "done"
    if on_progress is not None:
        on_progress(dict(progress))
    return progress


__all__ = [
    "RestoredDocument", "cleanup_restored_docs", "ingest_restored_document",
    "reindex_documents", "restore_files",
]
