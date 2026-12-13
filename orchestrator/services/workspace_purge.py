"""
Workspace Hard-Delete (Purge) Service
=====================================

Triggered from the admin "Delete" action on /admin/workspaces.

Sequence:
1. Validate the workspace row is soft-deleted (`deleted_at IS NOT NULL`).
2. Wipe all S3 objects under `s3://{S3_DOCUMENTS_BUCKET}/workspaces/{id}/`.
3. Delete the owning Clerk user (workspaces are per-user; Automatos is the only
   Clerk org and is never touched here).
4. DELETE every row referencing `workspace_id` (explicit list — covers both
   CASCADE and non-CASCADE foreign keys + orphan tables that store workspace_id
   without a FK constraint).
5. DELETE the workspace row itself.

Designed to run from FastAPI `BackgroundTasks` for admin-triggered, low-volume
deletion. Safe to retry: idempotent at every step (404/empty results = ok).
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import config
from core import editions
from core.auth.clerk import get_clerk_auth
from core.auth.clerk_person import clerk_id_row
from core.database.database import SessionLocal
from core.storage import get_s3_client, is_storage_configured
from core.jobs.erasure import jobs_stop_first
from services.products import refused_while_it_owns_a_product

logger = logging.getLogger(__name__)


# Tables ignored even if they have a `workspace_id` column. Reserved for
# audit / billing tables that should outlive a workspace deletion.
#
# Currently empty — every other workspace-scoped table is purged. Add a
# table name here only if you have a concrete reason (e.g. retain audit
# logs for compliance after the workspace is gone).
_PURGE_SKIP_TABLES: frozenset[str] = frozenset()


def _discover_scoped_tables(db: Session, *, skip: frozenset[str] = frozenset()) -> list[str]:
    """Return every base table (not view) in `public` with a `workspace_id` column.

    Self-maintaining: when a new workspace-scoped table is added to a
    migration, it is purged automatically without code changes here.

    ``skip`` is an EXTRA per-call exclusion (unioned with the module-level
    ``_PURGE_SKIP_TABLES``): the PRD-222 onboarding-reset path passes the
    identity/access/credential survivor tables here so a dev reset spares them
    while still deriving the list dynamically (never a hand-maintained copy).
    """
    rows = db.execute(text(
        """
        SELECT c.table_name
          FROM information_schema.columns c
          JOIN information_schema.tables  t
            ON t.table_name   = c.table_name
           AND t.table_schema = c.table_schema
         WHERE c.column_name  = 'workspace_id'
           AND c.table_schema = 'public'
           AND t.table_type   = 'BASE TABLE'
         ORDER BY c.table_name
        """
    )).fetchall()
    return [r[0] for r in rows if r[0] not in _PURGE_SKIP_TABLES and r[0] not in skip]


@dataclass
class PurgeResult:
    workspace_id: str
    s3_objects_deleted: int = 0
    s3_errors: int = 0
    clerk_user_deleted: bool = False
    clerk_user_id: Optional[str] = None
    rows_deleted: Dict[str, int] = field(default_factory=dict)
    failed_tables: List[str] = field(default_factory=list)
    workspace_row_deleted: bool = False
    skipped_reason: Optional[str] = None
    durable_memory_deleted: int = 0
    field_memory_deleted: int = 0
    memory_erase_errors: int = 0
    s3_vectors_deleted: int = 0
    s3_vectors_errors: int = 0
    local_files_deleted: int = 0
    local_file_errors: int = 0
    cache_keys_deleted: int = 0
    cache_errors: int = 0

    def to_dict(self) -> dict:
        return {
            "workspace_id": self.workspace_id,
            "s3_objects_deleted": self.s3_objects_deleted,
            "s3_errors": self.s3_errors,
            "s3_vectors_deleted": self.s3_vectors_deleted,
            "s3_vectors_errors": self.s3_vectors_errors,
            "local_files_deleted": self.local_files_deleted,
            "local_file_errors": self.local_file_errors,
            "cache_keys_deleted": self.cache_keys_deleted,
            "cache_errors": self.cache_errors,
            "durable_memory_deleted": self.durable_memory_deleted,
            "field_memory_deleted": self.field_memory_deleted,
            "memory_erase_errors": self.memory_erase_errors,
            "clerk_user_deleted": self.clerk_user_deleted,
            "clerk_user_id": self.clerk_user_id,
            "rows_deleted": self.rows_deleted,
            "failed_tables": self.failed_tables,
            "workspace_row_deleted": self.workspace_row_deleted,
            "skipped_reason": self.skipped_reason,
        }


def _build_s3_client():
    """Return the platform S3 client, or None when object storage is unconfigured.

    The client comes from core.storage (PRD-233 S4) — one construction path for
    every site. An unconfigured store is a clean skip here, never an error: the
    DB purge must proceed regardless.
    """
    if not is_storage_configured():
        return None
    return get_s3_client()


def _purge_s3_prefix(
    client, bucket: str, prefix: str, *, allow_missing_bucket: bool = False,
) -> tuple[int, int]:
    """Delete all objects under prefix. Returns (deleted_count, error_count)."""
    deleted = 0
    errors = 0
    paginator = client.get_paginator("list_objects_v2")
    try:
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
            if not keys:
                continue
            # delete_objects supports up to 1000 keys per call; paginator
            # delivers ≤1000 by default so a single call per page is safe.
            resp = client.delete_objects(Bucket=bucket, Delete={"Objects": keys, "Quiet": True})
            deleted += len(keys) - len(resp.get("Errors", []))
            errors += len(resp.get("Errors", []))
            for err in resp.get("Errors", []):
                logger.error(
                    "S3 delete error for %s: code=%s message=%s",
                    err.get("Key"), err.get("Code"), err.get("Message"),
                )
    except ClientError as exc:
        code = (exc.response or {}).get("Error", {}).get("Code", "")
        if allow_missing_bucket and code in ("NoSuchBucket", "404"):
            logger.info("Optional S3 bucket %s does not exist; skipping prefix=%s", bucket, prefix)
            return deleted, errors
        logger.exception("S3 purge failed for bucket=%s prefix=%s: %s", bucket, prefix, exc)
        errors += 1
    except BotoCoreError as exc:
        logger.exception("S3 purge failed for bucket=%s prefix=%s: %s", bucket, prefix, exc)
        errors += 1
    return deleted, errors


def _s3_purge_targets(workspace_id: UUID) -> list[tuple[str, str, bool]]:
    """Deduplicated ``(bucket, prefix, allow_missing_bucket)`` targets for a workspace."""
    docs_bucket = (getattr(config, "S3_DOCUMENTS_BUCKET", None) or "automatos-ai").strip()
    recipe_bucket = (getattr(config, "RECIPE_LOG_S3_BUCKET", None) or "").strip()
    public_media_bucket = (getattr(config, "SOCIALS_PUBLIC_MEDIA_BUCKET", None) or "").strip()

    raw: list[tuple[str, str, bool]] = []
    if docs_bucket:
        raw.append((docs_bucket, f"workspaces/{workspace_id}/", False))
        raw.append((docs_bucket, f"generated-images/{workspace_id}/", False))
    if recipe_bucket:
        raw.append((recipe_bucket, f"workspaces/{workspace_id}/", recipe_bucket != docs_bucket))
    if public_media_bucket:
        raw.append((public_media_bucket, f"brand-references/{workspace_id}/", True))

    seen: set[tuple[str, str]] = set()
    targets: list[tuple[str, str, bool]] = []
    for bucket, prefix, allow_missing in raw:
        key = (bucket, prefix)
        if key not in seen:
            seen.add(key)
            targets.append((bucket, prefix, allow_missing))
    return targets


def _purge_workspace_s3(workspace_id: UUID, result: "PurgeResult") -> None:
    """Delete all workspace S3 prefixes across configured buckets, counting into ``result``."""
    s3 = _build_s3_client()
    targets = _s3_purge_targets(workspace_id)
    if not (s3 and targets):
        logger.info("S3 purge skipped — no AWS creds or bucket configured")
        return
    total_deleted = 0
    total_errors = 0
    for bucket, prefix, allow_missing in targets:
        deleted, errors = _purge_s3_prefix(s3, bucket, prefix, allow_missing_bucket=allow_missing)
        total_deleted += deleted
        total_errors += errors
        logger.info(
            "S3 purge for ws=%s: deleted=%d errors=%d (s3://%s/%s)",
            workspace_id, deleted, errors, bucket, prefix,
        )
    result.s3_objects_deleted = total_deleted
    result.s3_errors = total_errors


# Why a purge stopped (``PurgeResult.skipped_reason``). The erase routes pass on all but
# PURGE_RAISED as they are (api/gdpr.py); any other reason reaches the caller as "failed".
WORKSPACE_NOT_FOUND = "workspace_not_found"
NOT_SOFT_DELETED = "not_soft_deleted"
# A memory store could not be erased: nothing past the memories ran.
MEMORY_ERASE_FAILED = "memory_erase_failed"
# The purge raised: the detail is in its log line, never in the result (CodeQL).
PURGE_RAISED = "exception"
# Some of the workspace's S3 objects could not be deleted: nothing past S3 ran.
S3_DELETE_FAILED = "s3_delete_failed"
# S3 Vectors could not be fully purged for the workspace's documents.
S3_VECTORS_DELETE_FAILED = "s3_vectors_delete_failed"
# Local workspace document files on disk could not be deleted.
LOCAL_DELETE_FAILED = "local_delete_failed"
# One or more SQL tables failed to purge; transaction rolled back so rerun finishes it.
SQL_DELETE_FAILED = "sql_delete_failed"


def _workspace_vector_file_ids(db: Session, workspace_id: UUID) -> list[str]:
    """Collect document and cloud-document IDs whose vectors live in S3 Vectors."""
    ws = str(workspace_id)
    ids: set[str] = set()
    queries = (
        "SELECT id::text FROM documents WHERE workspace_id::text = :wid",
        "SELECT external_file_id FROM cloud_documents WHERE workspace_id::text = :wid AND external_file_id IS NOT NULL",
    )
    for sql in queries:
        sp = db.begin_nested()
        try:
            rows = db.execute(text(sql), {"wid": ws}).fetchall()
            sp.commit()
            for row in rows:
                if row[0]:
                    ids.add(str(row[0]))
        except Exception as exc:  # noqa: BLE001 — optional table in minimal schemas
            sp.rollback()
            logger.debug("Skipping S3 vector ID lookup (%s) for ws=%s: %s", sql, ws, exc)
    return sorted(ids)


def _erase_workspace_s3_vectors(db: Session, workspace_id: UUID, result: "PurgeResult") -> bool:
    """Erase S3 Vectors chunks for all workspace documents when S3 Vectors is enabled."""
    if not (getattr(config, "S3_VECTORS_ENABLED", False) and (getattr(config, "S3_VECTORS_BUCKET", None) or "").strip()):
        return True
    file_ids = _workspace_vector_file_ids(db, workspace_id)
    if not file_ids:
        return True
    try:
        from modules.search.vector_store.backends.s3_vectors_backend import S3VectorsBackend

        backend = S3VectorsBackend(workspace_id=str(workspace_id))
        deleted, errors = backend.delete_workspace_files(file_ids)
        result.s3_vectors_deleted = deleted
        result.s3_vectors_errors = errors
    except Exception:  # noqa: BLE001 — hold purge on vector erase failure
        logger.exception("S3 Vectors purge raised for workspace %s", workspace_id)
        result.s3_vectors_errors += 1
    if result.s3_vectors_errors:
        result.skipped_reason = S3_VECTORS_DELETE_FAILED
        logger.error("Purge of %s held: %d S3 Vectors delete error(s)", workspace_id, result.s3_vectors_errors)
        return False
    return True


def _purge_workspace_local_files(workspace_id: UUID, result: "PurgeResult") -> bool:
    """Delete local workspace files under ``DOCUMENT_STORAGE_DIR/<workspace_id>``."""
    raw_root = getattr(config, "DOCUMENT_STORAGE_DIR", None) or ""
    if not str(raw_root).strip():
        return True
    root = Path(str(raw_root)).resolve()
    target = (root / str(workspace_id)).resolve()
    if target.parent != root:
        logger.error("Refusing to purge local path outside storage root for ws=%s", workspace_id)
        result.local_file_errors += 1
        result.skipped_reason = LOCAL_DELETE_FAILED
        return False
    if not target.exists():
        return True
    try:
        file_count = sum(1 for p in target.rglob("*") if p.is_file() or p.is_symlink())
        shutil.rmtree(target)
        result.local_files_deleted = file_count
        logger.info("Local storage purge for ws=%s: deleted %d file(s)", workspace_id, file_count)
        return True
    except OSError:
        logger.exception("Local storage purge failed for ws=%s", workspace_id)
        result.local_file_errors += 1
        result.skipped_reason = LOCAL_DELETE_FAILED
        return False


def _invalidate_workspace_caches(workspace_id: UUID, result: "PurgeResult") -> None:
    """Drop Redis search/workspace cache entries and in-memory knowledge-graph cache."""
    ws = str(workspace_id)
    try:
        from core.cache.service import get_cache_service

        result.cache_keys_deleted = get_cache_service().clear_workspace(ws, raise_on_error=True)
    except Exception:  # noqa: BLE001
        logger.exception("Redis cache invalidation failed for workspace %s", ws)
        result.cache_errors += 1
    try:
        from modules.knowledge.graph_service import get_graph_service

        get_graph_service().invalidate_cache(ws)
    except Exception:  # noqa: BLE001
        logger.exception("Knowledge graph cache invalidation failed for workspace %s", ws)
        result.cache_errors += 1


@refused_while_it_owns_a_product  # PRD-274 W5: a product's owner workspace stays while it owns one
@jobs_stop_first  # PRD-276 §6.8: a workspace's jobs go before its data
def _s3_purged(workspace_id: UUID, result: "PurgeResult") -> bool:
    """The workspace's S3 objects deleted, counted into ``result``; False (``S3_DELETE_FAILED``)
    when some could not be (CodeRabbit on #1443): deleting the row then would leave those
    objects where no retry could find them, so the purge stops and a rerun finishes it."""
    _purge_workspace_s3(workspace_id, result)
    if not result.s3_errors:
        return True
    result.skipped_reason = S3_DELETE_FAILED
    logger.error("Purge of %s held: %d S3 delete(s) failed; rerun it to finish", workspace_id, result.s3_errors)
    return False


def _erase_workspace_memories(workspace_id: UUID, result: "PurgeResult") -> bool:
    """Delete the workspace's durable (L3) and field memories in Qdrant, counting into ``result`` (#1432).

    The same erasers the GDPR workspace erasure uses (``gdpr_service._erase_durable_memory``
    and ``_erase_field_memory``), so every purge path erases memory alike: before this, the
    admin delete and ``purge_test_workspace.py`` deleted the SQL rows and left the memories,
    unreachable but stored. A failure is counted in ``memory_erase_errors`` and logged, never
    hidden; with no Qdrant configured there is nothing to erase. Returns whether every erase
    worked: when one failed the purge stops there (``MEMORY_ERASE_FAILED``), before the
    sign-in and the rows, so the workspace stays soft-deleted for a rerun to finish.
    """
    if not config.QDRANT_URL:
        return True  # nothing to erase
    from services import gdpr_service  # imported here: gdpr_service imports this module

    erasers = (
        ("durable_memory_deleted", gdpr_service._erase_durable_memory),
        ("field_memory_deleted", gdpr_service._erase_field_memory),
    )
    for count_field, erase in erasers:
        try:
            setattr(result, count_field, int(erase(workspace_id) or 0))
        except Exception:
            logger.exception("Memory erase (%s) failed for workspace %s", count_field, workspace_id)
            result.memory_erase_errors += 1
    if result.memory_erase_errors:
        # Deleting the rows now would strand those memories where nothing could reach them again.
        result.skipped_reason = MEMORY_ERASE_FAILED
        logger.error("Purge of %s held: %d memory erase(s) failed; rerun it to finish",
                     workspace_id, result.memory_erase_errors)
        return False
    return True


def _owner_has_nothing_left(db: Session, owner_id: Optional[int], workspace_id: UUID) -> bool:
    """True when purging ``workspace_id`` leaves its owner with no workspace at all (#1431).

    Another workspace they own, or one they are a member of, keeps their account (their
    sign-in and their users row). Never where a purge keeps the person
    (``last_workspace_purge_deletes_person`` off, the local edition): its users are the
    install's operator, whose main workspace often has no ``owner_id``, so an ownership
    count alone found "nothing left" and the purge tried to delete the operator.
    """
    if not owner_id or not editions.current().last_workspace_purge_deletes_person:
        return False
    elsewhere = db.execute(
        text(
            "SELECT 1 FROM workspaces WHERE owner_id = :oid AND id <> CAST(:ws AS uuid) "
            "UNION ALL "
            "SELECT 1 FROM workspace_members WHERE user_id = :oid AND workspace_id <> CAST(:ws AS uuid) "
            "LIMIT 1"
        ),
        {"oid": owner_id, "ws": str(workspace_id)},
    ).fetchone()
    return elsewhere is None


def _resolve_owner_clerk_id(db: Session, owner_id: Optional[int]) -> Optional[str]:
    if not owner_id:
        return None
    row = clerk_id_row(db, owner_id)
    return row[0] if row and row[0] else None


async def _delete_clerk_user(clerk_user_id: str) -> bool:
    """Delete the Clerk user. Failures logged, not raised (best-effort cleanup)."""
    try:
        clerk = get_clerk_auth()
        return await clerk.delete_user(clerk_user_id)
    except Exception as exc:  # noqa: BLE001 — never block DB cleanup on Clerk
        logger.exception("Clerk user delete raised: %s", exc)
        return False


def _pre_cascade_external_refs(
    db: Session,
    workspace_id: UUID,
    *,
    ref_predicates: Optional[Dict[str, str]] = None,
    skip_ref_tables: frozenset[str] = frozenset(),
) -> Dict[str, int]:
    """Delete rows from non-workspace-scoped tables that reference
    workspace-scoped tables via NO ACTION / RESTRICT FKs.

    These are the rows that *permanently* block deletion of a workspace-scoped
    parent: they don't carry `workspace_id` themselves (so the main loop's
    discovery skips them), and their FK delete rule won't auto-clear them.
    Examples in this DB: `agent_skills.agent_id`, `tasks.assigned_to`,
    `workflow_agents.agent_id`, `learning_outcomes.agent_id`, …

    Discovered dynamically from `information_schema`, so new dependents
    added by future migrations are handled automatically — no hardcoded
    table list. CASCADE / SET NULL FKs are intentionally excluded because
    Postgres handles them on its own.

    Two optional knobs, used by the PRD-222 onboarding-reset path (defaults keep
    the full-purge behavior byte-identical):
      * ``ref_predicates`` — extra SQL appended to a ref table's
        ``SELECT id … WHERE workspace_id = :wid`` subquery, so only the parents
        actually being deleted have their dependents cleared (e.g. spare the
        system/onboarding agents' skills by cascading dependents of the
        *non-survivor* agents only).
      * ``skip_ref_tables`` — ref tables to leave entirely alone (the survivor
        tables the reset keeps, so their dependents are never touched).
    Predicate strings are hardcoded constants at the call site (never user
    input), consistent with the identifier interpolation already used below.
    """
    ref_predicates = ref_predicates or {}
    refs = db.execute(text(
        """
        WITH ws_tables AS (
          SELECT DISTINCT table_name FROM information_schema.columns
           WHERE column_name = 'workspace_id'
             AND table_schema = 'public'
        )
        SELECT tc.table_name  AS dep_table,
               kcu.column_name AS dep_column,
               ccu.table_name  AS ref_table
          FROM information_schema.table_constraints tc
          JOIN information_schema.key_column_usage kcu
            ON tc.constraint_name = kcu.constraint_name
           AND tc.table_schema   = kcu.table_schema
          JOIN information_schema.constraint_column_usage ccu
            ON tc.constraint_name = ccu.constraint_name
           AND tc.table_schema   = ccu.table_schema
          JOIN information_schema.referential_constraints rc
            ON tc.constraint_name = rc.constraint_name
           AND tc.table_schema   = rc.constraint_schema
         WHERE tc.constraint_type = 'FOREIGN KEY'
           AND tc.table_schema    = 'public'
           AND ccu.table_name IN (SELECT table_name FROM ws_tables)
           AND tc.table_name  NOT IN (SELECT table_name FROM ws_tables)
           AND rc.delete_rule IN ('NO ACTION', 'RESTRICT')
        """
    )).fetchall()

    counts: Dict[str, int] = {}
    for r in refs:
        if r.ref_table in skip_ref_tables:
            continue
        sp = db.begin_nested()  # SAVEPOINT — isolate per-FK failure
        try:
            ref_pred = ref_predicates.get(r.ref_table, "")
            sql = text(
                f'DELETE FROM "{r.dep_table}" '
                f'WHERE "{r.dep_column}" IN '
                f'(SELECT id FROM "{r.ref_table}" WHERE workspace_id::text = :wid {ref_pred})'
            )
            result = db.execute(sql, {"wid": str(workspace_id)})
            sp.commit()
            n = result.rowcount or 0
            if n:
                counts[r.dep_table] = counts.get(r.dep_table, 0) + n
        except Exception as exc:  # noqa: BLE001
            sp.rollback()
            logger.warning(
                "Pre-cascade %s.%s -> %s failed for ws=%s: %s",
                r.dep_table, r.dep_column, r.ref_table, workspace_id, exc,
            )
    return counts


def _delete_rows(
    db: Session,
    workspace_id: UUID,
    *,
    skip_tables: frozenset[str] = frozenset(),
    only_tables: Optional[frozenset[str]] = None,
    row_predicates: Optional[Dict[str, str]] = None,
    ref_predicates: Optional[Dict[str, str]] = None,
    pre_cascade: bool = True,
) -> Dict[str, int]:
    """Delete from every workspace-scoped table; return per-table row counts.

    Tables are discovered dynamically from `information_schema` so new
    workspace-scoped tables are purged automatically. Each table runs in
    its own SAVEPOINT so a single failure doesn't abort the whole purge.

    Two-stage strategy:
      1. Pre-cascade: clear non-scoped dependents (NO ACTION FKs from tables
         without `workspace_id`) — these would otherwise permanently block
         their workspace-scoped parents.
      2. Multi-pass scoped delete: alphabetical order naturally violates FK
         dependencies between scoped tables (e.g. `agents` before `chats`
         even though `chats.current_agent_id` references agents). Retry
         failed tables across passes; each pass removes more dependents,
         eventually unblocking the rest. Bounded at 4 passes.

    All keyword knobs default to the full-purge behavior (byte-identical to the
    original) and exist so the PRD-222 onboarding-reset path can REUSE this exact
    discovery + FK-safe ordering instead of maintaining a second table list:
      * ``skip_tables`` — tables excluded from discovery AND from pre-cascade
        (the reset's identity/access/credential survivors).
      * ``only_tables`` — restrict the scoped delete to this set ∩ discovery
        (the credential-only wipe).
      * ``row_predicates`` — extra SQL appended to a table's DELETE ``WHERE``
        (spare the system/onboarding agents row-level).
      * ``ref_predicates`` — same, forwarded to the pre-cascade subqueries.
      * ``pre_cascade`` — skip stage 1 when the target set has no blocking
        non-scoped dependents (the credential-only wipe).
    """
    row_predicates = row_predicates or {}
    counts: Dict[str, int] = (
        _pre_cascade_external_refs(
            db, workspace_id,
            ref_predicates=ref_predicates,
            skip_ref_tables=skip_tables,
        )
        if pre_cascade else {}
    )
    discovered: set[str] = set(_discover_scoped_tables(db, skip=skip_tables))
    if only_tables is not None:
        discovered &= set(only_tables)
    pending: set[str] = discovered
    last_errors: Dict[str, Exception] = {}

    for _ in range(4):
        if not pending:
            break
        succeeded_this_pass: set[str] = set()
        for tbl in sorted(pending):
            sp = db.begin_nested()  # SAVEPOINT — isolates per-table failures
            try:
                pred = row_predicates.get(tbl, "")
                result = db.execute(
                    text(f'DELETE FROM "{tbl}" WHERE workspace_id::text = :wid {pred}'),
                    {"wid": str(workspace_id)},
                )
                sp.commit()
                count = result.rowcount or 0
                if count:
                    counts[tbl] = count
                succeeded_this_pass.add(tbl)
            except Exception as exc:  # noqa: BLE001
                sp.rollback()
                last_errors[tbl] = exc
        if not succeeded_this_pass:
            # No progress this pass — remaining tables have unresolvable
            # blockers (likely a non-workspace-scoped referencer). Bail.
            break
        pending -= succeeded_this_pass

    for tbl in pending:
        logger.warning(
            "Skip purge of %s for ws=%s: %s",
            tbl, workspace_id, last_errors.get(tbl),
        )
        counts[tbl] = -1  # sentinel: errored — kept in result for visibility
    return counts


def _key_service_users(db: Session, workspace_id: UUID) -> list[int]:
    """The users rows the workspace's server keys chat as (PRD-274 W1, ``sdk_api_keys.service_user_id``):
    never a login or a member, and kept when a key is revoked (its conversations are theirs)."""
    return [row[0] for row in db.execute(
        text("SELECT service_user_id FROM sdk_api_keys WHERE workspace_id = :id AND service_user_id IS NOT NULL"),
        {"id": str(workspace_id)})]


def _delete_key_service_users(db: Session, user_ids: list[int], result: "PurgeResult") -> None:
    """Deletes the workspace's keys' service users once its rows are gone, their chats with them. Each in a
    savepoint: one still referenced elsewhere is kept and logged, and the purge goes on."""
    deleted = 0
    for user_id in user_ids:
        try:
            with db.begin_nested():
                deleted += db.execute(text("DELETE FROM users WHERE id = :id"), {"id": user_id}).rowcount
        except IntegrityError:
            logger.exception("[purge] a key's service user %s is still referenced; kept", user_id)
    if deleted:
        result.rows_deleted["users (key service users)"] = deleted


def _delete_person(db: Session, user_id: int, result: "PurgeResult") -> None:
    """Deletes the person's ``users`` row (their personal chats go with it, by cascade). PRD-289 (§5.11)
    first, in the same transaction: their words in rooms become a "removed" line, mentions of them and
    their memberships go, a room they created passes to another member (or the workspace's owner) or,
    when nothing in it is anyone else's, is deleted, and a room left with people but no owner gets one
    (``services.rooms.erasure``). Without it the row's cascade would delete every room they created,
    other people's words with it, and keep the words they wrote in other people's rooms. In the same pass the
    shared fields of the rooms they wrote in are cleared (``services.rooms.field_erasure``); when that cannot
    be done it raises, and the purge is rolled back to run again."""
    from services.rooms.field_erasure import erase_person_and_their_room_fields

    erased = erase_person_and_their_room_fields(db, user_id)
    db.execute(text("DELETE FROM users WHERE id = :id"), {"id": user_id})
    result.rows_deleted["users"] = 1
    if erased.rooms_deleted:
        result.rows_deleted["chats (rooms erased with them)"] = erased.rooms_deleted
    if erased.memberships_deleted:
        result.rows_deleted["chat_members (theirs)"] = erased.memberships_deleted


def purge_workspace_sync(workspace_id: UUID) -> PurgeResult:
    """Synchronous purge entry point — used by `BackgroundTasks` callers.

    Internally runs the async Clerk call via asyncio.run since BackgroundTasks
    invokes plain callables on a thread.
    """
    result = PurgeResult(workspace_id=str(workspace_id))

    db: Session = SessionLocal()
    try:
        ws = db.execute(
            text("SELECT id, owner_id, deleted_at FROM workspaces WHERE id = :id"),
            {"id": str(workspace_id)},
        ).fetchone()

        if not ws:
            result.skipped_reason = WORKSPACE_NOT_FOUND
            logger.info("Purge skipped — workspace %s not found", workspace_id)
            return result

        if ws.deleted_at is None:
            # Defensive: callers MUST soft-delete first. Refuse to purge a live
            # workspace even if a buggy admin path tries to call us directly.
            result.skipped_reason = NOT_SOFT_DELETED
            logger.error("Purge refused — workspace %s is not soft-deleted", workspace_id)
            return result

        owner_id = ws.owner_id
        # #1431: the owner's account goes only when they have nothing left: decided once,
        # before the Clerk step, so the sign-in and the users row share one answer.
        owner_leaves = _owner_has_nothing_left(db, owner_id, workspace_id)
        clerk_uid = _resolve_owner_clerk_id(db, owner_id) if owner_leaves else None

        # 1) S3, S3 Vectors, Qdrant memories (#1432), and local workspace files
        if not (
            _s3_purged(workspace_id, result)
            and _erase_workspace_s3_vectors(db, workspace_id, result)
            and _erase_workspace_memories(workspace_id, result)
            and _purge_workspace_local_files(workspace_id, result)
        ):
            return result  # held: the row stays, soft-deleted, so a rerun erases what is left

        # 2) Clerk (best-effort, never blocks DB cleanup)
        if clerk_uid:
            result.clerk_user_id = clerk_uid
            result.clerk_user_deleted = asyncio.run(_delete_clerk_user(clerk_uid))

        # 3) DB cascade — explicit per-table deletes (its keys go here: note their service users first)
        service_users = _key_service_users(db, workspace_id)
        result.rows_deleted = _delete_rows(db, workspace_id)
        failed_tables = sorted(
            tbl for tbl, count in result.rows_deleted.items()
            if isinstance(count, int) and count < 0
        )
        if failed_tables:
            # Never delete the workspace row when tenant rows could not be erased;
            # rolling back keeps the workspace soft-deleted so a retry can finish.
            result.failed_tables = failed_tables
            db.rollback()
            result.skipped_reason = SQL_DELETE_FAILED
            logger.error(
                "Purge of %s held: %d SQL table(s) failed (%s); rerun it to finish",
                workspace_id, len(failed_tables), ", ".join(failed_tables),
            )
            return result

        # 4) The workspace row itself — must come BEFORE the users row,
        # because workspaces.owner_id has a FK to users.id with NO ACTION.
        # Deleting users first violates that constraint.
        wd = db.execute(text("DELETE FROM workspaces WHERE id = :id"), {"id": str(workspace_id)})
        result.workspace_row_deleted = bool(wd.rowcount)

        _delete_key_service_users(db, service_users, result)  # PRD-274 W1: never a login, nothing of theirs left

        # 5) Owner user row, only when they have nothing left (see _owner_has_nothing_left).
        if owner_leaves:
            _delete_person(db, owner_id, result)

        db.commit()
        # 6) Evict Redis and in-memory caches after commit so no stale tenant state survives.
        _invalidate_workspace_caches(workspace_id, result)
        logger.warning(
            "Workspace purged: id=%s clerk_user=%s s3_deleted=%d local_deleted=%d rows=%s",
            workspace_id, clerk_uid, result.s3_objects_deleted, result.local_files_deleted, result.rows_deleted,
        )
        return result

    except Exception as exc:  # noqa: BLE001
        db.rollback()
        logger.exception("Workspace purge failed for %s: %s", workspace_id, exc)
        result.skipped_reason = PURGE_RAISED  # the detail is in the log above, never in the result (CodeQL)
        return result
    finally:
        db.close()


# =========================================================================== #
# PRD-222 W1·S10 (D9) — scoped reuse for the dev onboarding-reset path.
#
# These REUSE the discovery + FK-safe ordering + S3 machinery above, restricted
# to ONE surviving workspace. They deliberately do NOT run the soft-delete
# precondition, the workspace-row DELETE, the users DELETE, or the Clerk-user
# delete that ``purge_workspace_sync`` performs — a reset keeps the workspace,
# its owner, its membership, and (unless asked) its credentials. No second table
# list is maintained anywhere: the survivors below are the only hardcoded names,
# and they are EXCLUSIONS from the dynamic discovery, not a copy of it.
# =========================================================================== #

# Identity/access rows that keep the workspace a valid, owned, reachable
# workspace after a reset. ``workspace_members`` gates auth (a member row with
# ``is_active`` is what lets the operator back in) — wiping it would lock them
# out of the very workspace they are trying to re-onboard.
_RESET_ACCESS_SURVIVOR_TABLES: frozenset[str] = frozenset({"workspace_members"})

# The workspace's credential stores. Onboarding does NOT "build" these, so the
# built-artifact wipe always spares them; ``wipe_credentials`` deletes them on
# its own, separate path. ``credential_audit_logs`` is NOT listed: it has no
# ``workspace_id`` and CASCADEs from ``credentials`` automatically.
_CREDENTIAL_TABLES: frozenset[str] = frozenset({"user_api_keys", "credentials"})

# The record of files Automatos marked as AI-generated (PRD-264 EUAI-10). Those files
# are already out in the world; wiping the rows would make the public check answer
# "no" for content the workspace published. Only full erasure (``purge_workspace_sync``,
# GDPR ``erase_workspace``) deletes them.
_RESET_RECORD_SURVIVOR_TABLES: frozenset[str] = frozenset({"content_provenance"})

# The credit ledger and its balances (PRD-265): billing history, and the record that
# keeps the trial once per person. A reset tops the trial back up through the ledger
# (``services.credits.trial.reset_trial``); it never erases what was charged. Only full
# erasure deletes them.
_RESET_BILLING_SURVIVOR_TABLES: frozenset[str] = frozenset({"credit_ledger", "credit_balances"})

# Row-level survivor filter for the ``agents`` table: onboarding builds the
# workspace's ordinary agents, but the platform's system agents and the hidden
# onboarding-role agents (VOYAGER/BLUEPRINT/SCRIBE/FORGE) are seeded, not built —
# they must survive. Applied to BOTH the DELETE and the pre-cascade subquery so
# a spared agent keeps its dependent rows (skills, tool routes, …) too.
#
# MUST be NULL-safe. A built agent has ``required_role IS NULL``; the naive form
# ``AND NOT (is_system_agent IS TRUE OR required_role = 'onboarding')`` evaluates
# to ``NOT (FALSE OR NULL)`` = ``NOT NULL`` = NULL for those rows, and a NULL
# WHERE-clause matches NOTHING — so ordinary built agents would silently survive
# ``wipe_built`` (the common case). Written as two positive, NULL-safe predicates
# instead: ``IS NOT TRUE`` keeps NULL/false system flags out of the survivor set,
# and ``IS DISTINCT FROM 'onboarding'`` treats a NULL role as "not onboarding".
_AGENT_SURVIVOR_SQL: str = "AND is_system_agent IS NOT TRUE AND required_role IS DISTINCT FROM 'onboarding'"


def _wipe_workspace_s3(workspace_id: UUID) -> Dict[str, Any]:
    """Delete the workspace's S3 document prefix, REUSING the purge S3 helpers.

    No AWS creds / bucket → a clean skip (the local + test path), never an error.
    """
    client = _build_s3_client()
    bucket = getattr(config, "S3_DOCUMENTS_BUCKET", None) or "automatos-ai"
    if not client or not bucket:
        return {"s3_objects_deleted": 0, "s3_errors": 0, "skipped": "no_client_or_bucket"}
    prefix = f"workspaces/{workspace_id}/"
    deleted, errors = _purge_s3_prefix(client, bucket, prefix)
    logger.info(
        "Onboarding-reset S3 wipe ws=%s: deleted=%d errors=%d (s3://%s/%s)",
        workspace_id, deleted, errors, bucket, prefix,
    )
    return {"s3_objects_deleted": deleted, "s3_errors": errors}


def purge_built_artifacts(db: Session, workspace_id: UUID, *, wipe_s3: bool = True) -> Dict[str, Any]:
    """Delete what onboarding BUILT in one workspace, sparing survivors.

    Reuses :func:`_delete_rows` (dynamic discovery + FK-safe multi-pass) with:
      * the identity/access, credential, provenance-record and credit-ledger
        tables excluded (survivors), and
      * the ``agents`` table filtered to non-system, non-onboarding rows.
    Then wipes the workspace's S3 document prefix via :func:`_purge_s3_prefix`.
    Never touches the workspace row, users, membership, or Clerk. Does NOT commit
    — the caller (``reset_onboarding``) owns the transaction.
    """
    rows = _delete_rows(
        db,
        workspace_id,
        skip_tables=(_RESET_ACCESS_SURVIVOR_TABLES | _CREDENTIAL_TABLES | _RESET_RECORD_SURVIVOR_TABLES
                     | _RESET_BILLING_SURVIVOR_TABLES),
        row_predicates={"agents": _AGENT_SURVIVOR_SQL},
        ref_predicates={"agents": _AGENT_SURVIVOR_SQL},
    )
    s3 = _wipe_workspace_s3(workspace_id) if wipe_s3 else {"skipped": "wipe_s3=False"}
    return {"rows_deleted": rows, "s3": s3}


def purge_workspace_credentials(db: Session, workspace_id: UUID) -> Dict[str, int]:
    """Delete ONLY this workspace's credential rows (BYOK keys + generic
    credentials), REUSING the scoped-delete machinery restricted to the credential
    tables. ``credential_audit_logs`` CASCADEs from ``credentials`` on its own, so
    no pre-cascade is needed. Scoped to ``workspace_id`` — another workspace's
    rows (including the platform-key workspace) are never in range. Does NOT
    commit — the caller owns the transaction.
    """
    return _delete_rows(
        db,
        workspace_id,
        only_tables=_CREDENTIAL_TABLES,
        pre_cascade=False,
    )
