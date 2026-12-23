"""
Workspace Hard-Delete (Purge) Service
=====================================

Triggered from the admin "Delete" action on /admin/workspaces.

Sequence:
1. Validate the workspace row is soft-deleted (`deleted_at IS NOT NULL`).
2. Wipe workspace objects across configured S3 buckets, S3 Vectors, and local
   document/staging storage; hold purge on any error so retries are safe.
3. DELETE every row referencing `workspace_id` inside one transaction (hold and
   roll back if any table fails), DELETE the workspace row, key-service users,
   and leaving owner person record, then commit.
4. Post-commit best-effort cleanups: delete the owning Clerk user (if leaving)
   and evict Redis/graph workspace caches.

Designed to run from FastAPI `BackgroundTasks` for admin-triggered, low-volume
deletion. Safe to retry: idempotent at every step (404/empty results = ok).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import UUID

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
from core.workspaces.legal_holds import AN_ACCOUNT
from services.audit_erasure import close_workspace, erase_person
from services.legal_holds import (
    UnderLegalHold,
    ask_again_later,
    keeps_account,
    keeps_workspace,
    purge_waits,
    waits_while_held,
)
from services.products import refused_while_it_owns_a_product
from services.workspace_purge_stores import (
    erase_workspace_s3_vectors as _erase_workspace_s3_vectors,
    invalidate_workspace_caches as _invalidate_workspace_caches,
    purge_s3_prefix as _purge_s3_prefix,
    purge_workspace_local_files as _purge_workspace_local_files,
    purge_workspace_s3 as _purge_workspace_s3_impl,
)

logger = logging.getLogger(__name__)


# Tables ignored even if they have a `workspace_id` column. Reserved for
# audit / billing tables that should outlive a workspace deletion.
#
# PRD-309 D8: `credential_audit_logs` is retained across workspace deletion and
# scrubbed in place (`_scrub_credential_audit_logs`) to pseudonymous `actor_hash`.
_PURGE_SKIP_TABLES: frozenset[str] = frozenset({"credential_audit_logs"})


# The audit log, its seals, receipts and legal holds (PRD-313 §4.5). A full erasure deletes the rows as a step of its own and leaves
# a receipt (``services.audit_erasure.close_workspace``); an onboarding reset keeps them. The GDPR export still
# finds them.
_AUDIT_TABLES: frozenset[str] = frozenset({"audit_logs", "audit_receipts", "audit_seals", "audit_windows", "legal_holds",
                                           "waiting_erasures"})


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


def _purge_workspace_s3(workspace_id: UUID, result: "PurgeResult") -> None:
    """Delete all workspace S3 prefixes across configured buckets, counting into ``result``."""
    _purge_workspace_s3_impl(workspace_id, result, client_factory=_build_s3_client)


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
# One or more SQL tables failed to purge; transaction rolled back so rerun finishes it.
SQL_DELETE_FAILED = "sql_delete_failed"


@refused_while_it_owns_a_product  # PRD-274 W5: a product's owner workspace stays while it owns one
@waits_while_held  # PRD-313 US-303: nor is a workspace under a legal hold, until it is lifted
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
    discovered: set[str] = set(_discover_scoped_tables(db, skip=skip_tables | _AUDIT_TABLES))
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
    be done it raises, and the purge is rolled back to run again. What the audit log says about them goes first,
    while their account still says what they are called (PRD-313 §4.7)."""
    from services.rooms.field_erasure import erase_person_and_their_room_fields

    erase_person(db, user_id)
    erased = erase_person_and_their_room_fields(db, user_id)
    db.execute(text("DELETE FROM users WHERE id = :id"), {"id": user_id})
    result.rows_deleted["users"] = 1
    if erased.rooms_deleted:
        result.rows_deleted["chats (rooms erased with them)"] = erased.rooms_deleted
    if erased.memberships_deleted:
        result.rows_deleted["chat_members (theirs)"] = erased.memberships_deleted


def _account_waits(db: Session, user_id: int) -> bool:
    """A legal hold needs them to stay known: their account, sign-in included, is deleted once it is lifted."""
    if not keeps_account(db, user_id):
        return False
    ask_again_later(db, AN_ACCOUNT, None, [user_id], requested_by="purge")
    logger.warning("The account of user %s stays: it is under a legal hold", user_id)
    return True


def _owner_leaves(db: Session, owner_id: Optional[int], workspace_id: UUID) -> tuple[bool, Optional[str]]:
    """Whether the owner's account goes with the workspace, and then its sign-in id."""
    if owner_id is None or not _owner_has_nothing_left(db, owner_id, workspace_id) or _account_waits(db, owner_id):
        return False, None
    return True, _resolve_owner_clerk_id(db, owner_id)


def delete_account_with_nothing_left(user_id: int) -> bool:
    """The account of somebody whose last workspace was purged while a legal hold kept them. Whether nothing is left
    to do: one who is in a workspace again keeps their account."""
    with SessionLocal() as db:
        if db.execute(text("SELECT 1 FROM users WHERE id = :id FOR UPDATE"), {"id": user_id}).first() is None:
            return True
        if not _owner_has_nothing_left(db, user_id, UUID(int=0)):
            return True
        if _account_waits(db, user_id):
            return False
        clerk_uid = _resolve_owner_clerk_id(db, user_id)
        _delete_person(db, user_id, PurgeResult(workspace_id=""))
        db.commit()
    if clerk_uid and not _run_async(_delete_clerk_user(clerk_uid)):
        logger.error("The account of user %s is deleted, and its sign-in could not be", user_id)
    return True


def _run_async(coro: Any) -> Any:
    """Run ``coro`` safely whether or not the current thread already runs an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _purge_external_stores(db: Session, workspace_id: UUID, result: "PurgeResult") -> bool:
    """Erase S3, S3 Vectors, Qdrant memories, and local files before touching SQL."""
    return (
        _s3_purged(workspace_id, result)
        and _erase_workspace_s3_vectors(db, workspace_id, result)
        and _erase_workspace_memories(workspace_id, result)
        and _purge_workspace_local_files(workspace_id, result, db=db)
    )


_PURGE_LOCK_NS = 0x50555247  # "PURG" — 2-arg advisory lock namespace


def _lock_workspace_for_purge(db: Session, workspace_id: UUID) -> Any:
    """Serialize concurrent purges and re-lock the workspace row ``FOR UPDATE``."""
    try:
        with db.begin_nested():
            db.execute(
                text("SELECT pg_advisory_xact_lock(:ns, hashtext(:wid))"),
                {"ns": _PURGE_LOCK_NS, "wid": str(workspace_id)},
            )
    except Exception:  # noqa: BLE001 — lightweight test sessions may not support advisory locks
        pass
    return db.execute(
        text("SELECT id, owner_id, deleted_at FROM workspaces WHERE id = CAST(:id AS uuid) FOR UPDATE"),
        {"id": str(workspace_id)},
    ).fetchone()


def _purge_sql_and_commit(
    db: Session,
    workspace_id: UUID,
    result: "PurgeResult",
) -> tuple[bool, Optional[str]]:
    """Lock workspace, re-verify soft-delete, delete scoped rows + workspace + leaving owner, commit."""
    ws = _lock_workspace_for_purge(db, workspace_id)
    if not ws:
        db.rollback()
        result.skipped_reason = WORKSPACE_NOT_FOUND
        return False, None
    if ws.deleted_at is None:
        db.rollback()
        result.skipped_reason = NOT_SOFT_DELETED
        logger.error("Purge aborted — workspace %s was restored before SQL commit", workspace_id)
        return False, None
    if purge_waits(db, workspace_id, result):  # a hold that was placed since the first step asked
        return False, None

    owner_leaves, clerk_uid = _owner_leaves(db, ws.owner_id, workspace_id)
    service_users = _key_service_users(db, workspace_id)
    _scrub_credential_audit_logs(db, workspace_id)
    result.rows_deleted = _delete_rows(db, workspace_id)
    failed_tables = sorted(
        tbl for tbl, count in result.rows_deleted.items()
        if isinstance(count, int) and count < 0
    )
    if failed_tables:
        result.failed_tables = failed_tables
        db.rollback()
        result.skipped_reason = SQL_DELETE_FAILED
        logger.error(
            "Purge of %s held: %d SQL table(s) failed (%s); rerun it to finish",
            workspace_id, len(failed_tables), ", ".join(failed_tables),
        )
        return False, None

    wd = db.execute(
        text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid) AND deleted_at IS NOT NULL"),
        {"id": str(workspace_id)},
    )
    if not wd.rowcount:
        db.rollback()
        result.skipped_reason = WORKSPACE_NOT_FOUND
        return False, None
    _delete_key_service_users(db, service_users, result)
    if owner_leaves:
        _delete_person(db, ws.owner_id, result)
    if audit_rows := close_workspace(db, workspace_id):  # last: the steps above may write a row
        result.rows_deleted["audit_logs"] = audit_rows
    db.commit()
    result.workspace_row_deleted = True
    return True, clerk_uid


def _scrub_credential_audit_logs(db: Session, workspace_id: UUID) -> None:
    """GDPR Art. 17: retain pseudonymous credential audit entries while scrubbing PII.

    Runs BEFORE ``_delete_rows`` deletes ``credentials`` so legacy rows with ``workspace_id IS NULL``
    that still reference this workspace's credentials are also scrubbed in the same transaction.
    """
    from sqlalchemy import inspect as sa_inspect, or_
    from sqlalchemy.exc import NoInspectionAvailable
    from core.credentials.external_sources import scrub_audit_metadata
    from core.models.credentials import Credential, CredentialAuditLog

    if not hasattr(db, "connection") and not hasattr(db, "get_bind"):
        return
    try:
        conn = db.connection() if hasattr(db, "connection") else db.get_bind()
        insp = sa_inspect(conn)
    except NoInspectionAvailable:
        return
    if not insp.has_table("credential_audit_logs"):
        return
    cols = {c["name"] for c in insp.get_columns("credential_audit_logs")}
    if "workspace_id" not in cols:
        return
    cred_ids = []
    if insp.has_table("credentials"):
        cred_ids = [
            r[0]
            for r in db.query(Credential.id).filter(Credential.workspace_id == workspace_id).all()
        ]
    with db.begin_nested():
        pred = (
            or_(
                CredentialAuditLog.workspace_id == workspace_id,
                CredentialAuditLog.credential_id.in_(cred_ids),
            )
            if cred_ids
            else (CredentialAuditLog.workspace_id == workspace_id)
        )
        rows = db.query(CredentialAuditLog).filter(pred).all()
        for row in rows:
            row.user_id = None
            row.ip_address = None
            row.credential_id = None
            row.audit_metadata = scrub_audit_metadata(row.audit_metadata)


def purge_workspace_sync(workspace_id: UUID) -> PurgeResult:
    """Synchronous purge entry point — used by `BackgroundTasks` callers.

    Runs irreversible Clerk sign-in deletion only AFTER ``db.commit()`` so a held
    SQL failure leaves the owner able to authenticate and retry erasure.
    """
    workspace_id = UUID(str(workspace_id))
    result = PurgeResult(workspace_id=str(workspace_id))
    db: Session = SessionLocal()
    clerk_uid: Optional[str] = None
    try:
        ws = db.execute(
            text("SELECT id, owner_id, deleted_at FROM workspaces WHERE id = CAST(:id AS uuid)"),
            {"id": str(workspace_id)},
        ).fetchone()
        if not ws:
            result.skipped_reason = WORKSPACE_NOT_FOUND
            logger.info("Purge skipped — workspace %s not found", workspace_id)
            return result
        if ws.deleted_at is None:
            result.skipped_reason = NOT_SOFT_DELETED
            logger.error("Purge refused — workspace %s is not soft-deleted", workspace_id)
            return result
        # Release the read transaction before slow external I/O (S3/Qdrant/disk).
        db.rollback()
        if not _purge_external_stores(db, workspace_id, result):
            return result
        db.rollback()
        committed, clerk_uid = _purge_sql_and_commit(db, workspace_id, result)
        if not committed:
            return result
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        result.workspace_row_deleted = False
        logger.exception("Workspace purge failed for %s: %s", workspace_id, exc)
        result.skipped_reason = PURGE_RAISED
        return result
    finally:
        db.close()

    # Post-commit best-effort cleanups: NEVER roll back or mark an already-committed deletion failed.
    if clerk_uid:
        result.clerk_user_id = clerk_uid
        try:
            result.clerk_user_deleted = bool(_run_async(_delete_clerk_user(clerk_uid)))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Post-commit Clerk delete raised for %s: %s", workspace_id, exc)
            result.clerk_user_deleted = False
    _invalidate_workspace_caches(workspace_id, result)
    logger.warning(
        "Workspace purged: id=%s clerk_user=%s clerk_deleted=%s s3_deleted=%d local_deleted=%d rows=%s",
        workspace_id, clerk_uid, result.clerk_user_deleted, result.s3_objects_deleted,
        result.local_files_deleted, result.rows_deleted,
    )
    return result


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
# its own, separate path. ``credential_audit_logs`` is retained across deletions
# (FK ``ON DELETE SET NULL``, scrubbed on GDPR Art. 17 workspace purge).
_CREDENTIAL_TABLES: frozenset[str] = frozenset({"user_api_keys", "credentials"})

# The record of files Automatos marked as AI-generated (PRD-264 EUAI-10). Those files
# are already out in the world; wiping the rows would make the public check answer
# "no" for content the workspace published. Only full erasure (``purge_workspace_sync``,
# GDPR ``erase_workspace``) deletes them.
_RESET_RECORD_SURVIVOR_TABLES: frozenset[str] = frozenset({"content_provenance"})

# The credit ledger and its balances (PRD-265): billing history, and the record that
# keeps the trial once per person. A reset tops the trial back up through the ledger
# (``services.credits.trial.reset_trial``); it never erases what was charged. What a
# product's workspace spent this month stays too (PRD-274): a reset that forgot it would allow
# the cap twice. Only full erasure deletes them.
_RESET_BILLING_SURVIVOR_TABLES: frozenset[str] = frozenset(
    {"credit_ledger", "credit_balances", "product_workspace_spend"})

# The workspace's spending limits, its spend against them and what its owners were told (PRD-307): a
# limit is a person's own setting, and a reset that forgot the spend would allow the period's money twice.
# ``budget_reservations`` may go: they only stand for calls under way. Only full erasure deletes the rest.
_RESET_LIMIT_SURVIVOR_TABLES: frozenset[str] = frozenset(
    {"workspace_budgets", "workspace_budget_spend", "budget_alert_events"})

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


def _refuse_under_a_hold(db: Session, workspace_id: UUID) -> None:
    if keeps_workspace(db, workspace_id):
        raise UnderLegalHold(f"workspace {workspace_id} is under a legal hold")


def purge_built_artifacts(db: Session, workspace_id: UUID, *, wipe_s3: bool = True) -> Dict[str, Any]:
    """Delete what onboarding BUILT in one workspace, sparing survivors.

    Reuses :func:`_delete_rows` (dynamic discovery + FK-safe multi-pass) with:
      * the identity/access, credential, provenance-record, credit-ledger and
        spending-limit tables excluded (survivors), and
      * the ``agents`` table filtered to non-system, non-onboarding rows.
    Then wipes the workspace's S3 document prefix via :func:`_purge_s3_prefix`.
    Never touches the workspace row, users, membership, or Clerk. Does NOT commit
    — the caller (``reset_onboarding``) owns the transaction.
    """
    _refuse_under_a_hold(db, workspace_id)
    rows = _delete_rows(
        db,
        workspace_id,
        skip_tables=(_RESET_ACCESS_SURVIVOR_TABLES | _CREDENTIAL_TABLES | _RESET_RECORD_SURVIVOR_TABLES
                     | _RESET_BILLING_SURVIVOR_TABLES | _RESET_LIMIT_SURVIVOR_TABLES),
        row_predicates={"agents": _AGENT_SURVIVOR_SQL},
        ref_predicates={"agents": _AGENT_SURVIVOR_SQL},
    )
    s3 = _wipe_workspace_s3(workspace_id) if wipe_s3 else {"skipped": "wipe_s3=False"}
    return {"rows_deleted": rows, "s3": s3}


def purge_workspace_credentials(db: Session, workspace_id: UUID) -> Dict[str, int]:
    """Delete ONLY this workspace's credential rows (BYOK keys + generic
    credentials), REUSING the scoped-delete machinery restricted to the credential
    tables. ``credential_audit_logs`` rows are preserved with ``credential_id``
    set to NULL via ``ON DELETE SET NULL`` (PRD-309 D8). Scoped to
    ``workspace_id`` — another workspace's rows (including the platform-key
    workspace) are never in range. Does NOT commit — the caller owns the
    transaction.
    """
    _refuse_under_a_hold(db, workspace_id)
    return _delete_rows(
        db,
        workspace_id,
        only_tables=_CREDENTIAL_TABLES,
        pre_cascade=False,
    )
