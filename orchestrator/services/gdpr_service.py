"""PRD-181 S3 + S4 — GDPR data export + erasure-with-derived-data-cascade.

Risk #4 (UK right-to-erasure, pilot-binding): a delete that leaves the subject in
field memory / vectors / durable memory is **not** a GDPR delete. This service is the real
cascade — it reaches every store, primary and derived:

  - **SQL** — reuses ``services.workspace_purge`` (self-maintaining over every
    ``workspace_id`` table, incl. learned-edge tables + S3 document objects).
  - **Qdrant field memory** — ``VectorFieldSharedContext.erase_workspace`` /
    ``scroll_workspace`` (workspace_id payload filter, PRD-166 S1), and its rooms' entries.
  - **durable memories** — ``UnifiedMemoryService.erase_workspace_memories``
    (one workspace-filter delete on the in-process Qdrant store, PRD-187 S1) /
    ``DurableMemoryStore.scroll_workspace``.
  - **RAG document vectors** — S3 Vectors chunks are deleted via
    ``S3VectorsBackend.delete_keys`` (with ``delete_workspace_files`` fallback)
    during workspace purge; pgvector rows carry ``workspace_id`` and are caught
    by the SQL purge.
  - **Known remaining gap:** files stored on the separate ``workspace-worker``
    volume (``/workspaces/<id>/``) are not yet deleted by this backend-only purge
    because the backend mounts that volume read-only and the worker does not yet
    expose a workspace-delete endpoint.

Every export and every erasure is audited (governance action).

**Subject granularity:** subject-level erasure is implemented where a
data-subject tag exists. PRD-196 S6 added the ``subject_id`` tag to field memory
and durable memory, so a subject erase now does a real filter-delete in both
(reported as deleted counts). **SQL** remains workspace-scoped (a documented
``gaps`` entry — per-table subject resolution belongs to the Shopify redact
handler), and rows written *before* the tag existed are reported as an
``untagged_history`` caveat (additive, no backfill — never claimed erased). The
single ``erase_data_subject`` / ``erase_workspace`` entrypoints are what the
Shopify ``customers/redact`` webhook calls.

The store-specific readers/erasers are module-level functions so they can be
swapped in tests and so the sync↔async bridge (SQL/audit are sync; Qdrant legs
are async) lives in exactly one place (:func:`_run_async`).
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, AsyncIterator, Callable, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from core.workspaces.legal_holds import A_SUBJECT, A_WORKSPACE
from services import audit_erasure, legal_holds
from services.gdpr_audit import audit_gdpr
from services.workspace_move.rows import redacted as without_redacted_keys
from services.workspace_move.rules import looks_secret
from services.workspace_move.table_map import SECRET_TABLES, TABLE_RULES
from services.workspace_move.writer import json_value

logger = logging.getLogger(__name__)

# PRD-273 US-273-04: v2 leaves out the secret tables and columns and carries the workspace's
# allow-listed settings (the brand kit, the Orchestrator block, voice and push).
EXPORT_FORMAT = "automatos.gdpr.export/v2"

# PRD-266 K16, PRD-273 §5.6: columns an export never carries, by table — secrets the server keeps
# for itself, named once in PRD-273's table map (``services/workspace_move/table_map.py``): a
# phone's hashes, push key and Expo token (anyone holding it can push to that phone), a paired
# machine's hashes, an invitation's token, a site's secrets, a credential link. A column whose
# name looks like a secret (``rules.SECRET_COLUMN_NAME``) is left out too, named or not.
EXPORT_REDACTED_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    table: rule.secret_columns for table, rule in TABLE_RULES.items() if rule.secret_columns
})


# The parts of an export, as its ``failed`` names them (a table is ``sql.<table>``).
SQL_PART = "sql"
FIELD_MEMORY_PART = "field_memory"
DURABLE_MEMORY_PART = "durable_memory"


# ---------------------------------------------------------------------------
# Async bridge — SQL purge + audit are sync; the Qdrant legs are async. Callers
# (a FastAPI endpoint / a webhook) may or may not have a running loop, so run the
# async legs on a fresh loop when needed.
# ---------------------------------------------------------------------------

def _run_async(coro) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # A loop is already running (shouldn't happen from the sync API path, but be
    # safe): run the coroutine on a dedicated loop in this thread.
    new_loop = asyncio.new_event_loop()
    try:
        return new_loop.run_until_complete(coro)
    finally:
        new_loop.close()


# ---------------------------------------------------------------------------
# Store adapters (module-level so tests can monkeypatch each independently).
# ---------------------------------------------------------------------------

def _exported_row(table: str, row: Mapping[str, Any]) -> dict:
    """One row as the export carries it: without the columns ``EXPORT_REDACTED_COLUMNS`` names for
    its table, nor any whose name looks like a secret, nor a secret-looking key inside a JSON value,
    nor the JSON keys its rule removes (a Playbook trigger's webhook id and secret)."""
    redacted = EXPORT_REDACTED_COLUMNS.get(table, ())
    kept = {column: value for column, value in row.items() if column not in redacted and not looks_secret(column)}
    return without_redacted_keys(kept, TABLE_RULES.get(table))


def _read_table(db: Any, name: str, workspace_id: UUID | str) -> List[dict]:
    """The workspace's rows of one table, read inside a savepoint: a read that fails is undone alone,
    so the tables after it (and the audit row) can still use the session."""
    from sqlalchemy import String, cast, column, select, table, text

    own_rows = cast(column("workspace_id"), String) == str(workspace_id)
    with db.begin_nested():
        rows = db.execute(select(text("*")).select_from(table(name)).where(own_rows)).mappings().all()
    return [_exported_row(name, row) for row in rows]


def _export_sql_tables(db: Any, workspace_id: UUID | str) -> Tuple[Dict[str, List[dict]], List[str]]:
    """Every ``workspace_id``-scoped SQL table as plain rows (portable), less the tables that hold
    nothing but secrets and connections (PRD-273 §5.6: credentials, API keys, channel and Composio
    connections); and the parts that could not be read: ``sql.<table>`` for a table, ``sql`` when not
    even the list of tables was."""
    from services.workspace_purge import _discover_scoped_tables

    try:
        with db.begin_nested():
            tables = _discover_scoped_tables(db)
    except Exception:
        logger.exception("[gdpr] export of ws=%s: the list of tables could not be read", workspace_id)
        return {}, [SQL_PART]
    out: Dict[str, List[dict]] = {}
    failed: List[str] = []
    for table in (name for name in tables if name not in SECRET_TABLES):
        try:
            out[table] = _read_table(db, table, workspace_id)
        except Exception:
            logger.exception("[gdpr] export of ws=%s: table %s could not be read", workspace_id, table)
            failed.append(f"{SQL_PART}.{table}")
    return out, failed


def _export_workspace_settings(db: Any, workspace_id: UUID | str) -> Optional[dict]:
    """PRD-273 US-273-04: the workspace's name and allow-listed settings, as a move's
    ``workspace.json`` carries them; None when the workspace is gone."""
    from services.workspace_move.auto_part import WorkspaceGone, workspace_document

    try:
        return workspace_document(db, workspace_id)
    except WorkspaceGone:
        return None


async def _every_item(*sources: AsyncIterator[List[dict]]) -> List[dict]:
    """The items of every page of each source, in order, to the last page."""
    return [item for pages in sources async for page in pages for item in page]


def _export_field_memory(workspace_id: UUID | str) -> List[dict]:
    """Every field-memory pattern of the workspace's Missions, then every entry of its rooms' fields
    (PRD-289 W3), without a cap. A store that cannot be read raises."""
    from config import config as _config

    if not getattr(_config, "QDRANT_URL", ""):
        return []  # PRD-238 S10: field memory is off in this edition — nothing to export
    from modules.context.adapters.room_field import RoomField
    from modules.context.adapters.vector_field import EXPORT_KEYS, VectorFieldSharedContext

    store, ws = VectorFieldSharedContext(), str(workspace_id)

    async def missions() -> AsyncIterator[List[dict]]:
        async for page in store.scroll_workspace(ws):
            yield [{key: payload.get(key) for key in EXPORT_KEYS} for payload in page]

    return _run_async(_every_item(missions(), RoomField(store).scroll_workspace(ws)))


def _export_durable_memory(workspace_id: UUID | str) -> List[dict]:
    """Every durable memory of the workspace, without a cap; none when durable memory is off in this
    edition. A store that cannot be read raises."""
    from modules.memory.durable_store import DurableMemoryStore

    store = DurableMemoryStore()

    async def memories() -> AsyncIterator[List[dict]]:
        async for page in store.scroll_workspace(str(workspace_id)):
            yield [store._item_from_payload(point_id, payload) for point_id, payload in page]

    return _run_async(_every_item(memories()))


def _close_workspace(workspace_id: UUID | str) -> bool:
    """Mark the workspace deleted, as the admin delete does, before anything is erased (#1442).

    The purge refuses a workspace that was not soft-deleted first, and closing it
    first also stops new writes landing while the stores are erased. Idempotent: a
    workspace already closed keeps its ``deleted_at``. False when there is no
    such workspace.
    """
    from sqlalchemy import text

    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        row = db.execute(
            text("UPDATE workspaces SET deleted_at = COALESCE(deleted_at, NOW()), is_active = false "
                 "WHERE id = :id RETURNING id"),
            {"id": str(workspace_id)},
        ).fetchone()
        db.commit()
        return row is not None
    finally:
        db.close()


def _purge_sql(workspace_id: UUID | str) -> Dict[str, Any]:
    """Reuse the self-maintaining workspace purge for the SQL + S3 legs."""
    from services.workspace_purge import purge_workspace_sync

    result = purge_workspace_sync(workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id)))
    return result.to_dict()


def _erase_subject_sql(db: Any, workspace_id: UUID | str, subject_id: str) -> Dict[str, Any]:
    """Subject-level SQL erasure (see the GDPR-GAP note below)."""
    # GDPR-GAP: the platform's SQL schema is workspace-scoped, not
    # data-subject-scoped — there is no generic `subject_id` column across the
    # scoped tables to filter a single human's rows. Subject rows would have to
    # be resolved per-table (e.g. a Shopify customer id on commerce tables),
    # which is domain-specific and belongs to the Shopify pod's redact handler.
    # This returns 0 and the gap is surfaced; workspace-level SQL erasure is the
    # supported path today.
    logger.warning(
        "[gdpr] subject-level SQL erasure requested for ws=%s but no "
        "generic data-subject column exists (GDPR-GAP) — 0 rows",
        workspace_id,
    )
    return {"deleted": 0}


def _erase_field_memory(workspace_id: UUID | str, subject_id: Optional[str] = None) -> int:
    from config import config as _config

    if not getattr(_config, "QDRANT_URL", ""):
        return 0  # field memory is off in this edition: nothing to erase, not a failure (#1442)
    from modules.context.adapters.vector_field import VectorFieldSharedContext

    svc = VectorFieldSharedContext()
    if subject_id is not None:
        return _run_async(svc.erase_subject(str(workspace_id), subject_id))
    return _run_async(svc.erase_workspace(str(workspace_id)))


def _erase_durable_memory(workspace_id: UUID | str, subject_id: Optional[str] = None) -> int:
    from modules.memory.unified_memory_service import UnifiedMemoryService

    svc = UnifiedMemoryService()
    if subject_id is not None:
        return _run_async(svc.erase_subject_memories(str(workspace_id), subject_id))
    return _run_async(svc.erase_workspace_memories(str(workspace_id)))


# ---------------------------------------------------------------------------
# Gap ledger — the stores that still lack a data-subject tag, surfaced (never
# hidden) on a subject-level operation. PRD-196 S6 closed field_memory and
# durable_memory (they now filter-delete by subject_id), so only SQL remains a
# structural gap. Pre-tag rows in the tagged stores are reported separately as
# an untagged-history caveat (below) — never claimed erased.
# ---------------------------------------------------------------------------

_AUDIT_GAP: Dict[str, str] = {
    "store": "audit_log",
    "reason": "The audit log could not be changed; ask again to finish.",
}

# A memory store that has the tag but did not take the delete, by store.
_MEMORY_GAPS: Mapping[str, Dict[str, str]] = MappingProxyType({
    store: {"store": store, "reason": "This memory store could not be erased; ask again to finish."}
    for store in (FIELD_MEMORY_PART, DURABLE_MEMORY_PART)
})


def _erase_from_audit(db: Any, workspace_id: UUID | str, subject_id: str, reference: str) -> Dict[str, Any]:
    """What the audit log says about them (PRD-313 §4.7), committed."""
    try:
        erased = audit_erasure.erase_subject(db, workspace_id, subject_id, reference=reference)
        db.commit()
        return erased
    except Exception:
        db.rollback()
        raise


_SUBJECT_GAPS: List[Dict[str, str]] = [
    {
        "store": "sql",
        "reason": "SQL schema is workspace-scoped, not subject-scoped; per-table "
                  "subject resolution (e.g. Shopify customer id on commerce tables) "
                  "is domain-specific and owned by the Shopify redact handler.",
    },
]

# PRD-196 S6: the subject tag is ADDITIVE (no backfill — there is no identity to
# backfill from). Memories written before the tag existed carry no subject_id and
# cannot be attributed to a subject, so they stay under workspace-level erasure.
# Reported honestly on every subject erase — never silently claimed erased.
_UNTAGGED_HISTORY_CAVEAT: Dict[str, Any] = {
    "stores": ["field_memory", "durable_memory"],
    "reason": "Subject tagging is additive from PRD-196 S6 onward. Memories "
              "written before the tag existed carry no data-subject tag and are "
              "NOT attributable to a subject for deletion; they remain reachable "
              "only by workspace-level erasure. This is reported, never hidden.",
}


# ===========================================================================
# S3 — export
# ===========================================================================

def _memories_or_none(read: Callable[[UUID | str], List[dict]], workspace_id: UUID | str,
                      part: str) -> Optional[List[dict]]:
    """One memory store's part of the export; None when it could not be read."""
    try:
        return read(workspace_id)
    except Exception:
        logger.exception("[gdpr] export of ws=%s: %s could not be read", workspace_id, part)
        return None


def _portable(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """The bundle in JSON's own types: a time in ISO 8601, a UUID or a decimal as text, as a workspace's
    move writes them (``json_value``), and a number JSON has no form for (NaN) as its name."""
    return json.loads(json.dumps(bundle, default=json_value), parse_constant=str)


def export_workspace(db: Any, workspace_id: UUID | str, *, requested_by: str = "system") -> Dict[str, Any]:
    """Export a portable JSON bundle of a workspace's data across all stores.

    ``complete`` is true only when every part was read; ``failed`` names each one that was not
    (``sql.<table>``, ``sql``, ``field_memory``, ``durable_memory``), so nobody takes a part that is
    missing for one that was empty."""
    settings = _export_workspace_settings(db, workspace_id)
    tables, failed = _export_sql_tables(db, workspace_id)
    memories = {
        FIELD_MEMORY_PART: _memories_or_none(_export_field_memory, workspace_id, FIELD_MEMORY_PART),
        DURABLE_MEMORY_PART: _memories_or_none(_export_durable_memory, workspace_id, DURABLE_MEMORY_PART),
    }
    failed = [*failed, *(part for part, items in memories.items() if items is None)]
    bundle = _portable({
        "format": EXPORT_FORMAT,
        "workspace_id": str(workspace_id),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "requested_by": requested_by,
        "complete": not failed,
        "failed": failed,
        "workspace": settings,
        "sql": tables,
        "derived": {part: items or [] for part, items in memories.items()},
    })
    audit_gdpr(db, workspace_id, "gdpr:export", requested_by=requested_by, complete=not failed, failed=failed)
    return bundle


# ===========================================================================
# S4 — erasure cascade
# ===========================================================================

def erase_workspace(db: Any, workspace_id: UUID | str, *, requested_by: str) -> Dict[str, Any]:
    """Erase a whole workspace across SQL + Qdrant field + durable memory (the real cascade).

    This is the ``erase_workspace`` entrypoint the future Shopify webhook and the
    admin purge path call. SQL (incl. S3 objects + learned-edge tables) via the
    self-maintaining purge; derived stores via their workspace erasers.

    #1442: the workspace is closed (soft-deleted) first, since the purge refuses a
    live one. ``complete`` is true only when every step ran: ``failed`` names any
    step that raised, an SQL purge that did not delete the workspace row, and S3
    objects it could not delete.
    """
    closed = _safe(lambda: _close_workspace(workspace_id), "close")
    if closed is not None and (reference := _workspace_waits(workspace_id, requested_by)):
        return _held_workspace(db, workspace_id, requested_by, reference)
    field_deleted, durable_deleted = _erase_memories_once_closed(workspace_id, closed)
    sql_result = _purge_unless_memories_remain(workspace_id, field_deleted, durable_deleted)
    failed = _failed_steps(
        {"close": closed, "field_memory": field_deleted, "durable_memory": durable_deleted}, sql_result,
    )
    if failed:
        logger.error("[gdpr] workspace erasure incomplete ws=%s failed=%s", workspace_id, failed)

    result = {
        "workspace_id": str(workspace_id),
        "erased_at": datetime.now(timezone.utc).isoformat(),
        "requested_by": requested_by,
        "sql": sql_result,
        "derived": {
            "field_memory_deleted": field_deleted or 0,
            "durable_memory_deleted": durable_deleted or 0,
        },
        "failed": failed,
        "complete": not failed,
    }
    audit_gdpr(
        db, workspace_id, "gdpr:erasure",
        workspace_absent=bool(
            sql_result.get("workspace_row_deleted")
            or sql_result.get("skipped_reason") == "workspace_not_found"
            or closed is False
        ),
        requested_by=requested_by,
        scope="workspace",
        workspace_row_deleted=bool(sql_result.get("workspace_row_deleted")),
        clerk_user_delete_attempted=bool(sql_result.get("clerk_user_id")),
        clerk_user_deleted=bool(sql_result.get("clerk_user_deleted")),
        field_memory_deleted=field_deleted or 0,
        durable_memory_deleted=durable_deleted or 0,
        sql_rows=sql_result.get("rows_deleted"),
        failed=failed,
        complete=not failed,
    )
    return result


def _workspace_waits(workspace_id: UUID | str, requested_by: str) -> Optional[str]:
    """PRD-313 US-303: the reference of the erasure that waits, when a legal hold keeps anything in the workspace. It
    is closed all the same, and erased once the hold is lifted."""
    from core.database.database import SessionLocal

    with SessionLocal() as db:
        if not legal_holds.keeps_workspace(db, workspace_id):
            return None
        reference = legal_holds.ask_again_later(db, A_WORKSPACE, workspace_id, [], requested_by=requested_by)
        db.commit()
    return reference


def _held_workspace(db: Any, workspace_id: UUID | str, requested_by: str, reference: str) -> Dict[str, Any]:
    audit_gdpr(db, workspace_id, "gdpr:erasure", requested_by=requested_by, scope="workspace", reference=reference,
               held=True, complete=False)
    return {
        "workspace_id": str(workspace_id),
        "requested_by": requested_by,
        "reference": reference,
        "held": True,
        "sql": {"skipped_reason": legal_holds.UNDER_LEGAL_HOLD},
        "failed": [],
        "complete": False,
    }


def _erase_memories_once_closed(workspace_id: UUID | str, closed: Any) -> tuple:
    """Both memory stores' erase counts, run only once the workspace is closed (CodeRabbit on
    #1443): erasing a live workspace's memories leaves it half erased when the purge then
    refuses it. When the close failed (None) neither runs, both count as not done, and the
    retry, which closes it again, erases them."""
    if closed is None:
        logger.warning("[gdpr] memories of ws=%s left for the retry: the workspace could not be closed", workspace_id)
        return None, None
    return (_safe(lambda: _erase_field_memory(workspace_id), "field_memory"),
            _safe(lambda: _erase_durable_memory(workspace_id), "durable_memory"))


def _purge_unless_memories_remain(workspace_id: UUID | str, field_deleted: Any, durable_deleted: Any) -> Dict[str, Any]:
    """The SQL and S3 purge, which deletes the workspace row: only once both memory stores are
    erased (#1442). When one failed the row stays, closed, so the caller's retry finds the
    workspace and erases what is left; deleting it first would strand those memories."""
    if field_deleted is None or durable_deleted is None:
        logger.warning("[gdpr] SQL purge held for ws=%s until its memories are erased", workspace_id)
        return {}
    return _safe(lambda: _purge_sql(workspace_id), "sql") or {}


def _failed_steps(steps: Mapping[str, Any], sql_result: Mapping[str, Any]) -> List[str]:
    """The erasure steps that did not do their job (#1442): a step ``_safe`` caught raising
    (None), an SQL purge that left the workspace row or errored on any table (``-1`` sentinel
    or ``failed_tables``), and S3 / S3 Vectors / local-file errors.

    Post-commit ``cache_errors`` are logged best-effort and intentionally do NOT flip
    ``complete=False`` once the workspace row has already been committed as deleted.
    """
    failed = [name for name, outcome in steps.items() if outcome is None]
    rows_deleted = sql_result.get("rows_deleted") or {}
    has_sql_table_errors = (
        any(isinstance(v, int) and v < 0 for v in rows_deleted.values())
        or bool(sql_result.get("failed_tables"))
    )
    if (
        not sql_result.get("workspace_row_deleted")
        or has_sql_table_errors
        or bool(sql_result.get("skipped_reason"))
    ):
        failed.append("sql")
    if sql_result.get("s3_errors"):
        failed.append("s3")
    if sql_result.get("s3_vectors_errors"):
        failed.append("s3_vectors")
    if sql_result.get("local_file_errors"):
        failed.append("local_files")
    return failed




def _erase_subject_trajectories(db: Any, workspace_id: UUID | str, subject_id: str) -> Dict[str, int]:
    try:
        uid = UUID(str(subject_id))
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    except (TypeError, ValueError):
        return {"deleted_trajectories": 0, "deleted_blobs": 0}
    from services.trajectories.repository import erase_user_trajectories

    return erase_user_trajectories(db, workspace_id=ws_uuid, user_id=uid)


def erase_data_subject(
    db: Any, *, workspace_id: UUID | str, subject_id: str, requested_by: str, reference: Optional[str] = None
) -> Dict[str, Any]:
    """Erase a single data subject's data where a subject tag exists (S4).

    The single subject-level entrypoint the future Shopify ``customers/redact``
    webhook calls. Cascades to each store's subject eraser; where a store lacks a
    data-subject tag the erasure returns 0 and the gap is reported in ``gaps`` —
    the caller is never told a subject was erased from a store where it was not.
    Under a legal hold nothing is erased, and it is done once the hold is lifted (``held``).
    """
    reference = reference or audit_erasure.new_reference()
    if waits_as := _subject_waits(workspace_id, subject_id, requested_by, reference):
        return _held_subject(db, workspace_id, subject_id, requested_by, waits_as)
    field_deleted = _safe(lambda: _erase_field_memory(workspace_id, subject_id), "field_memory")
    durable_deleted = _safe(lambda: _erase_durable_memory(workspace_id, subject_id), "durable_memory")
    sql_result = _safe(lambda: _erase_subject_sql(db, workspace_id, subject_id), "sql") or {"deleted": 0}
    traj_result = _safe(lambda: _erase_subject_trajectories(db, workspace_id, subject_id), "trajectories") or {"deleted_trajectories": 0, "deleted_blobs": 0}
    audit_log = _safe(lambda: _erase_from_audit(db, workspace_id, subject_id, reference), "audit_log")
    failed = [name for name, outcome in ((FIELD_MEMORY_PART, field_deleted), (DURABLE_MEMORY_PART, durable_deleted),
                                         ("audit_log", audit_log)) if outcome is None]
    gaps = [*_SUBJECT_GAPS, *(_MEMORY_GAPS.get(name, _AUDIT_GAP) for name in failed)]

    # Dynamic + honest (PRD-196 S6): field/durable report real deleted counts;
    # SQL stays a documented gap; pre-tag rows are an untagged-history caveat.
    result = {
        "workspace_id": str(workspace_id),
        "subject_id": subject_id,
        "reference": reference,  # the one the audit log keeps: it never says who was erased
        "erased_at": datetime.now(timezone.utc).isoformat(),
        "requested_by": requested_by,
        "sql": sql_result,
        "derived": {
            "field_memory_deleted": field_deleted or 0,
            "durable_memory_deleted": durable_deleted or 0,
            "trajectories_deleted": traj_result.get("deleted_trajectories", 0),
        },
        "audit_log": audit_log or {},
        "held": False,
        "failed": failed,
        "gaps": gaps,
        "untagged_history": dict(_UNTAGGED_HISTORY_CAVEAT),
    }
    audit_gdpr(
        db, workspace_id, "gdpr:erasure",
        requested_by=requested_by,
        scope="subject",
        reference=reference,
        field_memory_deleted=field_deleted or 0,
        durable_memory_deleted=durable_deleted or 0,
        failed=failed,
        gaps=[g["store"] for g in gaps],
        untagged_history=True,
    )
    return result


def _subject_waits(workspace_id: UUID | str, subject_id: str, requested_by: str, reference: str) -> Optional[str]:
    """The reference of the erasure that waits, when a legal hold keeps them."""
    from core.database.database import SessionLocal

    with SessionLocal() as db:
        if not legal_holds.keeps_subject(db, workspace_id, subject_id):
            return None
        waits_as = legal_holds.ask_again_later(db, A_SUBJECT, workspace_id, [subject_id], reference=reference,
                                               requested_by=requested_by)
        db.commit()
    return waits_as


def _held_subject(db: Any, workspace_id: UUID | str, subject_id: str, requested_by: str, reference: str) -> Dict[str, Any]:
    audit_gdpr(db, workspace_id, "gdpr:erasure", requested_by=requested_by, scope="subject", reference=reference, held=True)
    return {"workspace_id": str(workspace_id), "subject_id": subject_id, "reference": reference,
            "requested_by": requested_by, "sql": {"deleted": 0},
            "derived": {"field_memory_deleted": 0, "durable_memory_deleted": 0}, "audit_log": {}, "held": True, "failed": [],
            "gaps": []}


def _safe(fn, label: str) -> Any:
    """Run one erasure/export leg; log + swallow so a failure in one store does
    not abort the cascade (partial deletion is reported, never silent)."""
    try:
        return fn()
    except Exception:
        logger.warning("[gdpr] leg '%s' failed", label, exc_info=True)
        return None
