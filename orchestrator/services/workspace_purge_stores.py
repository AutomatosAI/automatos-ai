"""Non-SQL store cleanup helpers for ``services.workspace_purge``.

Kept in a sibling module so ``workspace_purge.py`` stays focused on SQL row
erasure and lifecycle orchestration while every external store (multi-bucket S3,
S3 Vectors, local workspace/staging files, and Redis/Graph caches) has small,
independently testable cleanup helpers.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Callable, List
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config

logger = logging.getLogger(__name__)

S3_VECTORS_DELETE_FAILED = "s3_vectors_delete_failed"
LOCAL_DELETE_FAILED = "local_delete_failed"

_MISSING_BUCKET_CODES = frozenset({"NoSuchBucket", "404", "NotFound"})


def purge_s3_prefix(
    client, bucket: str, prefix: str, *, allow_missing_bucket: bool = False,
) -> tuple[int, int]:
    """Delete all objects under ``s3://bucket/prefix``. Returns ``(deleted, errors)``."""
    deleted = 0
    errors = 0
    paginator = client.get_paginator("list_objects_v2")
    try:
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
            if not keys:
                continue
            resp = client.delete_objects(Bucket=bucket, Delete={"Objects": keys, "Quiet": True})
            page_errors = resp.get("Errors", [])
            deleted += len(keys) - len(page_errors)
            errors += len(page_errors)
            for err in page_errors:
                logger.error(
                    "S3 delete error for %s: code=%s message=%s",
                    err.get("Key"), err.get("Code"), err.get("Message"),
                )
    except ClientError as exc:
        code = (exc.response or {}).get("Error", {}).get("Code", "")
        if allow_missing_bucket and code in _MISSING_BUCKET_CODES:
            logger.info("Optional S3 bucket %s missing; skipping prefix=%s", bucket, prefix)
            return deleted, errors
        logger.exception("S3 purge failed for bucket=%s prefix=%s: %s", bucket, prefix, exc)
        errors += 1
    except BotoCoreError as exc:
        logger.exception("S3 purge failed for bucket=%s prefix=%s: %s", bucket, prefix, exc)
        errors += 1
    return deleted, errors


_DEFAULT_RECIPE_LOG_BUCKET = "automatos-ai"
_DEFAULT_MARKETPLACE_BUCKET = "automatos-marketplace"


def _include_secondary_bucket(bucket: str, default_bucket: str, env_name: str, docs_bucket: str) -> bool:
    """Include optional secondary buckets on default SaaS/local installs, shared buckets, or explicit overrides."""
    if not bucket:
        return False
    return (
        bucket == docs_bucket
        or docs_bucket == _DEFAULT_RECIPE_LOG_BUCKET
        or bucket != default_bucket
        or config.env_is_set(env_name)
    )


def s3_purge_targets(workspace_id: UUID) -> list[tuple[str, str, bool]]:
    """Deduplicated ``(bucket, prefix, allow_missing_bucket)`` S3 targets for a workspace."""
    docs_bucket = (getattr(config, "S3_DOCUMENTS_BUCKET", None) or _DEFAULT_RECIPE_LOG_BUCKET).strip()
    recipe_bucket = (getattr(config, "RECIPE_LOG_S3_BUCKET", None) or "").strip()
    public_media_bucket = (getattr(config, "SOCIALS_PUBLIC_MEDIA_BUCKET", None) or "").strip()
    marketplace_bucket = (getattr(config, "MARKETPLACE_S3_BUCKET", None) or "").strip()

    raw: list[tuple[str, str, bool]] = []
    if docs_bucket:
        raw.append((docs_bucket, f"workspaces/{workspace_id}/", False))
        raw.append((docs_bucket, f"generated-images/{workspace_id}/", False))
        raw.append((docs_bucket, f"social-media/{workspace_id}/", False))
    if _include_secondary_bucket(recipe_bucket, _DEFAULT_RECIPE_LOG_BUCKET, "RECIPE_LOG_S3_BUCKET", docs_bucket):
        allow_missing = recipe_bucket != docs_bucket
        raw.append((recipe_bucket, f"workspaces/{workspace_id}/", allow_missing))
        raw.append((recipe_bucket, f"manifests/{workspace_id}/", allow_missing))
    if public_media_bucket:
        raw.append((public_media_bucket, f"brand-references/{workspace_id}/", True))
        raw.append((public_media_bucket, f"social-media/{workspace_id}/", True))
    if _include_secondary_bucket(marketplace_bucket, _DEFAULT_MARKETPLACE_BUCKET, "MARKETPLACE_S3_BUCKET", docs_bucket):
        raw.append((marketplace_bucket, f"themes/_workspace/{workspace_id}/", True))

    seen: set[tuple[str, str]] = set()
    targets: list[tuple[str, str, bool]] = []
    for bucket, prefix, allow_missing in raw:
        key = (bucket, prefix)
        if key not in seen:
            seen.add(key)
            targets.append((bucket, prefix, allow_missing))
    return targets


def purge_workspace_s3(
    workspace_id: UUID,
    result: Any,
    *,
    client_factory: Callable[[], Any],
) -> None:
    """Delete all workspace S3 prefixes across configured buckets, counting into ``result``."""
    s3 = client_factory()
    targets = s3_purge_targets(workspace_id)
    if not (s3 and targets):
        logger.info("S3 purge skipped — no AWS creds or bucket configured")
        return
    total_deleted = 0
    total_errors = 0
    for bucket, prefix, allow_missing in targets:
        deleted, errors = purge_s3_prefix(s3, bucket, prefix, allow_missing_bucket=allow_missing)
        total_deleted += deleted
        total_errors += errors
        logger.info(
            "S3 purge for ws=%s: deleted=%d errors=%d (s3://%s/%s)",
            workspace_id, deleted, errors, bucket, prefix,
        )
    result.s3_objects_deleted = total_deleted
    result.s3_errors = total_errors


def _existing_public_tables(db: Session, names: tuple[str, ...]) -> set[str]:
    rows = db.execute(
        text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' "
            "AND table_name = ANY(:names)"
        ),
        {"names": list(names)},
    ).fetchall()
    return {str(r[0]) for r in rows}


def workspace_vector_file_ids(db: Session, workspace_id: UUID) -> list[str]:
    """Collect ``documents.id`` values whose chunks live in S3 Vectors.

    ``modules/rag/ingestion/manager.py`` keys every S3 Vectors chunk by
    ``documents.id``; querying ``documents`` alone avoids any risk of matching
    provider-scoped ``cloud_documents.external_file_id`` values against another
    tenant's numeric ``documents.id`` on a shared vector bucket.
    """
    ws = str(workspace_id)
    present = _existing_public_tables(db, ("documents",))
    if "documents" not in present:
        return []
    rows = db.execute(
        text("SELECT id::text FROM documents WHERE workspace_id::text = :wid"),
        {"wid": ws},
    ).fetchall()
    return sorted({str(row[0]) for row in rows if row[0]})


def _table_has_column(db: Session, table: str, column: str) -> bool:
    row = db.execute(
        text(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = :tbl AND column_name = :col LIMIT 1"
        ),
        {"tbl": table, "col": column},
    ).fetchone()
    return row is not None


def workspace_vector_chunk_keys(db: Session, workspace_id: UUID) -> tuple[list[str], set[str]]:
    """Collect exact S3 Vectors chunk keys from ``document_chunks`` (incl. legacy NULL-workspace rows)."""
    ws = str(workspace_id)
    present = _existing_public_tables(db, ("document_chunks", "documents"))
    if "document_chunks" not in present:
        return [], set()
    has_dc_ws = _table_has_column(db, "document_chunks", "workspace_id")
    if "documents" in present and has_dc_ws:
        sql = (
            "SELECT dc.document_id::text, dc.chunk_index FROM document_chunks dc "
            "LEFT JOIN documents d ON d.id = dc.document_id "
            "WHERE (dc.workspace_id::text = :wid OR d.workspace_id::text = :wid) "
            "AND dc.document_id IS NOT NULL AND dc.chunk_index IS NOT NULL"
        )
    elif "documents" in present:
        sql = (
            "SELECT dc.document_id::text, dc.chunk_index FROM document_chunks dc "
            "INNER JOIN documents d ON d.id = dc.document_id "
            "WHERE d.workspace_id::text = :wid AND dc.chunk_index IS NOT NULL"
        )
    elif has_dc_ws:
        sql = (
            "SELECT document_id::text, chunk_index FROM document_chunks "
            "WHERE workspace_id::text = :wid AND document_id IS NOT NULL AND chunk_index IS NOT NULL"
        )
    else:
        return [], set()
    rows = db.execute(text(sql), {"wid": ws}).fetchall()
    keys: list[str] = []
    covered_docs: set[str] = set()
    for doc_id, chunk_idx in rows:
        doc_str = str(doc_id)
        covered_docs.add(doc_str)
        keys.append(f"doc_{doc_str}_chunk_{chunk_idx}")
    return sorted(set(keys)), covered_docs


def erase_workspace_s3_vectors(db: Session, workspace_id: UUID, result: Any) -> bool:
    """Erase S3 Vectors chunks for all workspace documents when S3 Vectors is enabled."""
    s3v_enabled = bool(getattr(config, "S3_VECTORS_ENABLED", False))
    s3v_bucket = (getattr(config, "S3_VECTORS_BUCKET", None) or "").strip()
    if not (s3v_enabled and s3v_bucket):
        return True
    try:
        chunk_keys, covered_docs = workspace_vector_chunk_keys(db, workspace_id)
        file_ids = workspace_vector_file_ids(db, workspace_id)
        if hasattr(db, "rollback"):
            db.rollback()  # release read transaction before slow AWS S3 Vectors calls
        uncovered_ids = [fid for fid in file_ids if fid not in covered_docs]
        if not chunk_keys and not uncovered_ids:
            return True
        from modules.search.vector_store.backends.s3_vectors_backend import S3VectorsBackend

        backend = S3VectorsBackend(workspace_id=str(workspace_id))
        deleted = 0
        errors = 0
        if chunk_keys:
            d1, e1 = backend.delete_keys(chunk_keys)
            deleted += d1
            errors += e1
        if uncovered_ids:
            d2, e2 = backend.delete_workspace_files(uncovered_ids)
            deleted += d2
            errors += e2
        result.s3_vectors_deleted = deleted
        result.s3_vectors_errors = errors
    except Exception:  # noqa: BLE001 — hold purge on vector erase or DB lookup failure
        logger.exception("S3 Vectors purge raised for workspace %s", workspace_id)
        result.s3_vectors_errors += 1
    if result.s3_vectors_errors:
        result.skipped_reason = S3_VECTORS_DELETE_FAILED
        logger.error("Purge of %s held: %d S3 Vectors delete error(s)", workspace_id, result.s3_vectors_errors)
        return False
    return True


def _purge_upload_staging(workspace_id: UUID) -> tuple[int, int]:
    """Delete staged workspace-import files matching ``import_<ws>_*`` in ``DOCUMENT_UPLOAD_DIR``."""
    upload_dir = getattr(config, "DOCUMENT_UPLOAD_DIR", None)
    if not upload_dir:
        return 0, 0
    base = Path(str(upload_dir)).resolve()
    if not base.is_dir():
        return 0, 0
    deleted = 0
    errors = 0
    prefix = f"import_{workspace_id}_"
    for candidate in base.glob(f"{prefix}*"):
        try:
            if candidate.is_symlink():
                if candidate.parent == base:
                    candidate.unlink(missing_ok=True)
                    deleted += 1
                continue
            resolved = candidate.resolve()
            if resolved.parent == base and resolved.is_file():
                resolved.unlink(missing_ok=True)
                deleted += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.exception("Failed to remove staged upload %s for ws=%s", candidate, workspace_id)
            errors += 1
    return deleted, errors


def _workspace_document_file_paths(db: Session | None, workspace_id: UUID) -> list[str]:
    """Collect uploaded/versioned local file paths recorded on ``documents`` for ``workspace_id``."""
    if db is None or "documents" not in _existing_public_tables(db, ("documents",)):
        return []
    rows = db.execute(
        text("SELECT file_path, doc_metadata FROM documents WHERE workspace_id::text = :wid"),
        {"wid": str(workspace_id)},
    ).fetchall()
    paths: list[str] = []
    for file_path, meta in rows:
        if isinstance(file_path, str) and file_path.strip():
            paths.append(file_path.strip())
        if isinstance(meta, dict):
            for ver in meta.get("versions") or []:
                if isinstance(ver, dict) and isinstance(ver.get("file_path"), str) and ver["file_path"].strip():
                    paths.append(ver["file_path"].strip())
    return list(dict.fromkeys(paths))


def _shared_upload_filenames(db: Session | None, workspace_id: UUID, filenames: list[str]) -> set[str]:
    """Return any canonical upload filenames also referenced by another workspace's ``documents`` row."""
    if db is None or not filenames:
        return set()
    rows = db.execute(
        text(
            "SELECT n FROM unnest(CAST(:names AS text[])) AS n "
            "WHERE EXISTS ("
            "  SELECT 1 FROM documents d "
            "  WHERE d.workspace_id IS DISTINCT FROM CAST(:wid AS uuid) "
            "    AND ("
            "      strpos(COALESCE(d.file_path, ''), n) > 0 "
            "      OR strpos(COALESCE(CAST(d.doc_metadata AS TEXT), ''), n) > 0"
            "    )"
            ")"
        ),
        {"wid": str(workspace_id), "names": filenames},
    ).fetchall()
    return {str(r[0]) for r in rows if r and r[0]}


def _collect_confined_upload_targets(
    raw_paths: list[str], upload_root: Path, own_import_prefix: str,
) -> list[tuple[Path, str]]:
    """Filter raw document paths to existing files/symlinks directly inside ``upload_root``."""
    targets: list[tuple[Path, str]] = []
    seen: set[Path] = set()
    for raw_path in raw_paths:
        candidate = Path(raw_path)
        if candidate.is_symlink():
            if candidate.parent.resolve() != upload_root:
                continue
            target_path = candidate
        else:
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved.parent != upload_root or not resolved.is_file():
                continue
            target_path = resolved
        name = target_path.name
        if name.startswith("import_") and not name.startswith(own_import_prefix):
            continue
        if target_path not in seen:
            seen.add(target_path)
            targets.append((target_path, name))
    return targets


def _purge_document_uploaded_files(db: Session | None, workspace_id: UUID) -> tuple[int, int]:
    """Delete ``documents.file_path`` and versioned uploads strictly inside ``DOCUMENT_UPLOAD_DIR``."""
    raw_upload_dir = getattr(config, "DOCUMENT_UPLOAD_DIR", None)
    if not (raw_upload_dir and str(raw_upload_dir).strip()):
        return 0, 0
    upload_root = Path(str(raw_upload_dir)).resolve()
    raw_paths = _workspace_document_file_paths(db, workspace_id)
    targets = _collect_confined_upload_targets(raw_paths, upload_root, f"import_{workspace_id}_")
    if not targets:
        if db is not None and hasattr(db, "rollback"):
            db.rollback()
        return 0, 0
    shared = _shared_upload_filenames(db, workspace_id, sorted({name for _, name in targets}))
    if db is not None and hasattr(db, "rollback"):
        db.rollback()  # release read transaction before filesystem I/O
    deleted = 0
    errors = 0
    for target_path, name in targets:
        if name in shared:
            logger.warning("Skipping upload purge for shared filename %s on ws=%s", name, workspace_id)
            continue
        try:
            target_path.unlink(missing_ok=True)
            deleted += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.exception("Failed to remove uploaded document %s for ws=%s", target_path, workspace_id)
            errors += 1
    return deleted, errors


def purge_workspace_local_files(workspace_id: UUID, result: Any, *, db: Session | None = None) -> bool:
    """Delete local workspace files under ``DOCUMENT_STORAGE_DIR/<workspace_id>``, uploads, and staging."""
    workspace_id = UUID(str(workspace_id))
    raw_root = getattr(config, "DOCUMENT_STORAGE_DIR", None) or ""
    if str(raw_root).strip():
        root = Path(str(raw_root)).resolve()
        raw_target = root / str(workspace_id)
        if raw_target.is_symlink():
            try:
                raw_target.unlink(missing_ok=True)
                result.local_files_deleted += 1
            except OSError:
                logger.exception("Local storage symlink purge failed for ws=%s", workspace_id)
                result.local_file_errors += 1
                result.skipped_reason = LOCAL_DELETE_FAILED
                return False
        elif raw_target.exists():
            resolved = raw_target.resolve()
            if resolved != raw_target or resolved.parent != root:
                logger.error("Refusing to purge local path outside storage root for ws=%s", workspace_id)
                result.local_file_errors += 1
                result.skipped_reason = LOCAL_DELETE_FAILED
                return False
            try:
                file_count = sum(1 for p in raw_target.rglob("*") if p.is_file() or p.is_symlink())
                shutil.rmtree(raw_target)
                result.local_files_deleted += file_count
                logger.info("Local storage purge for ws=%s: deleted %d file(s)", workspace_id, file_count)
            except FileNotFoundError:
                pass
            except OSError:
                logger.exception("Local storage purge failed for ws=%s", workspace_id)
                result.local_file_errors += 1
                result.skipped_reason = LOCAL_DELETE_FAILED
                return False

    doc_deleted, doc_errors = _purge_document_uploaded_files(db, workspace_id)
    staged_deleted, staged_errors = _purge_upload_staging(workspace_id)
    result.local_files_deleted += doc_deleted + staged_deleted
    result.local_file_errors += doc_errors + staged_errors
    if result.local_file_errors:
        result.skipped_reason = LOCAL_DELETE_FAILED
        return False
    return True


def invalidate_workspace_caches(workspace_id: UUID, result: Any) -> None:
    """Best-effort post-commit eviction of Redis workspace caches and in-memory graph cache.

    Logged and counted on ``result.cache_errors``, never failing an already-committed
    workspace erasure (which would otherwise trap callers in an unrecoverable 503 loop).
    """
    ws = str(workspace_id)
    try:
        from core.cache.service import get_cache_service

        result.cache_keys_deleted = get_cache_service().clear_workspace(ws, raise_on_error=True)
    except Exception:  # noqa: BLE001 — post-commit best-effort cache cleanup
        logger.warning("Redis cache invalidation failed for workspace %s", ws, exc_info=True)
        result.cache_errors += 1
    try:
        from modules.knowledge.graph_service import get_graph_service

        get_graph_service().invalidate_cache(ws)
    except ImportError:
        logger.debug("Knowledge graph module unavailable during cache eviction for ws=%s", ws)
    except Exception:  # noqa: BLE001 — post-commit best-effort cache cleanup
        logger.warning("Knowledge graph cache invalidation failed for workspace %s", ws, exc_info=True)
        result.cache_errors += 1


__all__: List[str] = [
    "LOCAL_DELETE_FAILED",
    "S3_VECTORS_DELETE_FAILED",
    "erase_workspace_s3_vectors",
    "invalidate_workspace_caches",
    "purge_s3_prefix",
    "purge_workspace_local_files",
    "purge_workspace_s3",
    "s3_purge_targets",
    "workspace_vector_file_ids",
]
