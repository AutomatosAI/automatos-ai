"""Credential key rotation, startup decryption probe, and durable re-encryption jobs.

Implements PRD-281 Wave 1/2 + PRD-295 S0.2:
- Canonical registry of every store holding values encrypted by ``EncryptionService``
- Startup decryption probe (``verify_credential_key_on_boot``) that runs off the event loop,
  refuses to auto-generate a key when stored data exists or outside first-run local installs,
  tolerates transient DB unavailability (deferring to ``/health/ready``), and fails fast on
  ``EncryptionKeyError`` without logging any secret or ciphertext
- Durable PRD-276 jobs ``credentials.reencrypt`` and ``credentials.key_report`` walking every store
  in short-transaction batches with compare-and-swap writes and durable audit completion rows.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from core import editions
from core.credentials import encryption as _enc
from core.jobs.registry import job_handler

logger = logging.getLogger(__name__)

REENCRYPT_JOB_KIND = "credentials.reencrypt"
REPORT_JOB_KIND = "credentials.key_report"
REENCRYPT_FINISHED_ACTION = "credentials:key_reencrypt_finished"
REPORT_FINISHED_ACTION = "credentials:key_report_finished"
AUDIT_RESOURCE = "credential_encryption_key"
DEFAULT_BATCH_SIZE = 100
STARTUP_PROBE_TIMEOUT_SECONDS = 5.0
STARTUP_SAMPLE_LIMIT = 5
SHOPIFY_TOKEN_KEY = "shopify_access_token"
DELIVERY_CONTACT_KEY = "contact_sealed"
DELIVERY_JOB_KIND = "widget_destination.deliver"

BatchResult = Tuple[List[Tuple[Any, str]], Optional[Any]]


@dataclass(frozen=True)
class EncryptedStoreSpec:
    """Descriptor for one persistent location holding ``EncryptionService`` ciphertexts."""

    name: str
    table_name: str
    schema: Optional[str]
    fetch_batch: Callable[[Session, Optional[Any], int], BatchResult]
    write_cas: Callable[[Session, Any, str, str], bool]
    fetch_newest: Optional[Callable[[Session, int], List[Tuple[Any, str]]]] = None


def _table_exists(db: Session, table_name: str, schema: Optional[str] = None) -> bool:
    bind = db.get_bind()
    if bind is None:
        return False
    inspector = sa_inspect(bind)
    effective_schema = schema if bind.dialect.name == "postgresql" else None
    return bool(inspector.has_table(table_name, schema=effective_schema))


def _is_postgres(db: Session) -> bool:
    bind = db.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def _make_column_store(
    name: str,
    model_loader: Callable[[], Tuple[Any, str, str]],
) -> EncryptedStoreSpec:
    def _fetch(db: Session, last_id: Optional[Any], limit: int) -> BatchResult:
        model, pk_name, col_name = model_loader()
        pk_col = getattr(model, pk_name)
        val_col = getattr(model, col_name)
        query = db.query(pk_col, val_col).filter(val_col.isnot(None), val_col != "")
        if last_id is not None:
            query = query.filter(pk_col > last_id)
        rows = query.order_by(pk_col.asc()).limit(limit).all()
        items = [(row[0], str(row[1])) for row in rows]
        next_cursor = rows[-1][0] if len(rows) == limit else None
        return items, next_cursor

    def _fetch_newest(db: Session, limit: int) -> List[Tuple[Any, str]]:
        model, pk_name, col_name = model_loader()
        pk_col = getattr(model, pk_name)
        val_col = getattr(model, col_name)
        rows = (
            db.query(pk_col, val_col)
            .filter(val_col.isnot(None), val_col != "")
            .order_by(pk_col.desc())
            .limit(limit)
            .all()
        )
        return [(row[0], str(row[1])) for row in rows]

    def _write_cas(db: Session, row_id: Any, old_val: str, new_val: str) -> bool:
        model, pk_name, col_name = model_loader()
        pk_col = getattr(model, pk_name)
        val_col = getattr(model, col_name)
        updated = (
            db.query(model)
            .filter(pk_col == row_id, val_col == old_val)
            .update({col_name: new_val}, synchronize_session=False)
        )
        return updated == 1

    model, _, _ = model_loader()
    table = model.__table__
    return EncryptedStoreSpec(
        name=name,
        table_name=table.name,
        schema=table.schema,
        fetch_batch=_fetch,
        write_cas=_write_cas,
        fetch_newest=_fetch_newest,
    )


def _fetch_workspace_shopify_tokens(
    db: Session, last_id: Optional[Any], limit: int
) -> BatchResult:
    from core.models.workspaces import Workspace

    query = db.query(Workspace.id, Workspace.settings).filter(Workspace.settings.isnot(None))
    if last_id is not None:
        query = query.filter(Workspace.id > last_id)
    rows = query.order_by(Workspace.id.asc()).limit(limit).all()
    out: List[Tuple[Any, str]] = []
    for ws_id, settings in rows:
        token = (settings or {}).get(SHOPIFY_TOKEN_KEY) if isinstance(settings, dict) else None
        if isinstance(token, str) and token:
            out.append((ws_id, token))
    next_cursor = rows[-1][0] if len(rows) == limit else None
    return out, next_cursor


def _fetch_newest_workspace_shopify_tokens(db: Session, limit: int) -> List[Tuple[Any, str]]:
    from core.models.workspaces import Workspace

    rows = (
        db.query(Workspace.id, Workspace.settings)
        .filter(Workspace.settings.isnot(None))
        .order_by(Workspace.id.desc())
        .limit(max(limit * 10, 50))
        .all()
    )
    out: List[Tuple[Any, str]] = []
    for ws_id, settings in rows:
        token = (settings or {}).get(SHOPIFY_TOKEN_KEY) if isinstance(settings, dict) else None
        if isinstance(token, str) and token:
            out.append((ws_id, token))
            if len(out) >= limit:
                break
    return out


def _write_workspace_shopify_token(
    db: Session, row_id: Any, old_val: str, new_val: str
) -> bool:
    from core.models.workspaces import Workspace

    query = db.query(Workspace).filter(Workspace.id == row_id)
    if _is_postgres(db):
        query = query.with_for_update()
    ws = query.first()
    if ws is None or not isinstance(ws.settings, dict):
        return False
    if ws.settings.get(SHOPIFY_TOKEN_KEY) != old_val:
        return False
    updated = dict(ws.settings)
    updated[SHOPIFY_TOKEN_KEY] = new_val
    ws.settings = updated
    flag_modified(ws, "settings")
    return True


def _fetch_pending_delivery_jobs(
    db: Session, last_id: Optional[Any], limit: int
) -> BatchResult:
    from core.models.jobs import DONE, DEAD, Job

    query = db.query(Job.id, Job.payload).filter(
        Job.kind == DELIVERY_JOB_KIND,
        Job.status.notin_((DONE, DEAD)),
    )
    if last_id is not None:
        query = query.filter(Job.id > last_id)
    rows = query.order_by(Job.id.asc()).limit(limit).all()
    out: List[Tuple[Any, str]] = []
    for job_id, payload in rows:
        sealed = (payload or {}).get(DELIVERY_CONTACT_KEY) if isinstance(payload, dict) else None
        if isinstance(sealed, str) and sealed:
            out.append((job_id, sealed))
    next_cursor = rows[-1][0] if len(rows) == limit else None
    return out, next_cursor


def _write_pending_delivery_job(
    db: Session, row_id: Any, old_val: str, new_val: str
) -> bool:
    from core.models.jobs import Job

    query = db.query(Job).filter(Job.id == row_id)
    if _is_postgres(db):
        query = query.with_for_update()
    job = query.first()
    if job is None or not isinstance(job.payload, dict):
        return False
    if job.payload.get(DELIVERY_CONTACT_KEY) != old_val:
        return False
    updated = dict(job.payload)
    updated[DELIVERY_CONTACT_KEY] = new_val
    job.payload = updated
    flag_modified(job, "payload")
    return True


def _credential_loader() -> Tuple[Any, str, str]:
    from core.models.credentials import Credential

    return Credential, "id", "encrypted_data"


def _user_api_key_loader() -> Tuple[Any, str, str]:
    from core.models.core import UserApiKey

    return UserApiKey, "id", "encrypted_key"


def _signing_secret_loader() -> Tuple[Any, str, str]:
    from core.models.run_callbacks import WorkspaceSigningSecret

    return WorkspaceSigningSecret, "workspace_id", "secret_encrypted"


def _workflow_start_loader() -> Tuple[Any, str, str]:
    from core.models.workflow_definitions import WorkflowStart

    return WorkflowStart, "id", "secret_encrypted"


def _workflow_start_previous_loader() -> Tuple[Any, str, str]:
    from core.models.workflow_definitions import WorkflowStart

    return WorkflowStart, "id", "previous_secret_encrypted"


def _workflow_delivery_replay_loader() -> Tuple[Any, str, str]:
    from core.models.workflow_definitions import WorkflowWebhookDelivery

    return WorkflowWebhookDelivery, "id", "replay_payload_encrypted"


def _workflow_signal_endpoint_loader() -> Tuple[Any, str, str]:
    from core.models.workflow_events import WorkflowSignalEndpoint

    return WorkflowSignalEndpoint, "id", "secret_encrypted"


def _telemetry_datasource_loader() -> Tuple[Any, str, str]:
    from core.models.dashboards import TelemetryDatasource

    return TelemetryDatasource, "id", "credential_encrypted"


def get_encrypted_stores() -> Tuple[EncryptedStoreSpec, ...]:
    """Return every store holding values encrypted by ``EncryptionService``."""
    from core.models.jobs import Job
    from core.models.workspaces import Workspace

    return (
        _make_column_store("credentials.encrypted_data", _credential_loader),
        _make_column_store("user_api_keys.encrypted_key", _user_api_key_loader),
        _make_column_store("workspace_signing_secrets.secret_encrypted", _signing_secret_loader),
        _make_column_store("workflow_starts.secret_encrypted", _workflow_start_loader),
        _make_column_store("workflow_starts.previous_secret_encrypted", _workflow_start_previous_loader),
        _make_column_store("workflow_webhook_deliveries.replay_payload_encrypted", _workflow_delivery_replay_loader),
        _make_column_store("workflow_signal_endpoints.secret_encrypted", _workflow_signal_endpoint_loader),
        _make_column_store("telemetry_datasources.credential_encrypted", _telemetry_datasource_loader),
        EncryptedStoreSpec(
            name="workspaces.settings.shopify_access_token",
            table_name=Workspace.__table__.name,
            schema=Workspace.__table__.schema,
            fetch_batch=_fetch_workspace_shopify_tokens,
            write_cas=_write_workspace_shopify_token,
            fetch_newest=_fetch_newest_workspace_shopify_tokens,
        ),
        EncryptedStoreSpec(
            name="jobs.payload.contact_sealed",
            table_name=Job.__table__.name,
            schema=Job.__table__.schema,
            fetch_batch=_fetch_pending_delivery_jobs,
            write_cas=_write_pending_delivery_job,
        ),
    )


def _sample_stored_ciphertexts(
    db: Session,
    stores: Optional[Iterable[EncryptedStoreSpec]] = None,
    limit_per_store: int = STARTUP_SAMPLE_LIMIT,
) -> List[Tuple[str, str]]:
    """Return up to ``limit_per_store`` newest ciphertexts from the first non-empty store."""
    for spec in (stores if stores is not None else get_encrypted_stores()):
        if not _table_exists(db, spec.table_name, spec.schema):
            continue
        if spec.fetch_newest is not None:
            rows = spec.fetch_newest(db, limit_per_store)
        else:
            rows, _ = spec.fetch_batch(db, None, limit_per_store)
        if rows:
            return [(spec.name, ct) for _, ct in rows]
    return []


def verify_credential_key_at_startup(
    db: Session,
    *,
    stores: Optional[Iterable[EncryptedStoreSpec]] = None,
    encryption: Optional[_enc.EncryptionService] = None,
) -> None:
    """Fail-closed startup check (PRD-281 US-102 / PRD-295 S0.2).

    - Refuses to auto-generate a key when stored encrypted data exists or outside first-run local.
    - Probes newest stored values against configured key(s); fails if stored rows exist and none
      decrypts, without ever logging secrets or ciphertext.
    """
    samples = _sample_stored_ciphertexts(db, stores=stores)

    if encryption is None and not _enc.has_configured_key():
        if samples:
            raise _enc.EncryptionKeyError(
                f"CREDENTIAL_ENCRYPTION_KEY is missing while encrypted data exists in {samples[0][0]}; "
                "refusing to generate a replacement key."
            )
        if not editions.current().generates_first_run_credential_key:
            raise _enc.EncryptionKeyError(
                f"CREDENTIAL_ENCRYPTION_KEY must be configured in AUTH_EDITION={editions.current_name()}."
            )

    service = encryption if encryption is not None else _enc.get_encryption_service()
    if not samples:
        return

    for _store_name, ciphertext in samples:
        try:
            service.decrypt(ciphertext)
            return
        except _enc.EncryptionKeyError:
            continue

    raise _enc.EncryptionKeyError(
        f"Configured CREDENTIAL_ENCRYPTION_KEY cannot decrypt existing data in {samples[0][0]}; "
        "check CREDENTIAL_ENCRYPTION_KEY and CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS."
    )


def _verify_on_own_session() -> None:
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        verify_credential_key_at_startup(db)
    finally:
        db.close()


async def verify_credential_key_on_boot() -> None:
    """Run the startup credential-key probe off the asyncio event loop.

    Key mismatches and missing required keys raise ``EncryptionKeyError`` (aborting boot).
    Transient DB connectivity/timeout failures are logged so ``/health/ready`` reports DB state.
    """
    if not _enc.has_configured_key() and not editions.current().generates_first_run_credential_key:
        raise _enc.EncryptionKeyError(
            f"CREDENTIAL_ENCRYPTION_KEY must be configured in AUTH_EDITION={editions.current_name()}."
        )
    try:
        await asyncio.wait_for(
            asyncio.to_thread(_verify_on_own_session),
            timeout=STARTUP_PROBE_TIMEOUT_SECONDS,
        )
    except _enc.EncryptionKeyError:
        raise
    except (SQLAlchemyError, OSError, asyncio.TimeoutError) as exc:
        logger.warning(
            "Startup credential-key probe skipped because database is unreachable (%s); "
            "readiness will remain degraded until DB recovers.",
            type(exc).__name__,
        )


def _reencrypt_store(
    db: Session,
    spec: EncryptedStoreSpec,
    service: _enc.EncryptionService,
    batch_size: int,
) -> Dict[str, Any]:
    counts: Dict[str, Any] = {
        "rewritten": 0,
        "already_current": 0,
        "skipped_concurrent": 0,
        "unreadable": 0,
        "unreadable_rows": [],
    }
    if not _table_exists(db, spec.table_name, spec.schema):
        return counts

    cursor: Optional[Any] = None
    while True:
        items, next_cursor = spec.fetch_batch(db, cursor, batch_size)
        for row_id, ciphertext in items:
            if service.is_encrypted_with_primary(ciphertext):
                counts["already_current"] += 1
                continue
            try:
                new_ciphertext, changed = service.rotate_token(ciphertext)
            except _enc.EncryptionKeyError:
                counts["unreadable"] += 1
                counts["unreadable_rows"].append(str(row_id))
                logger.warning("Credential re-encrypt skipped unreadable row in %s (id=%s)", spec.name, row_id)
                continue
            if changed and spec.write_cas(db, row_id, ciphertext, new_ciphertext):
                counts["rewritten"] += 1
            elif changed:
                counts["skipped_concurrent"] += 1
        db.commit()
        if next_cursor is None:
            break
        cursor = next_cursor
    return counts


def reencrypt_all_stores(
    db: Session,
    *,
    encryption: Optional[_enc.EncryptionService] = None,
    stores: Optional[Iterable[EncryptedStoreSpec]] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Dict[str, Any]:
    """Walk every registered store in short-transaction batches and re-encrypt onto the primary key."""
    service = encryption if encryption is not None else _enc.get_encryption_service()
    per_store: Dict[str, Dict[str, Any]] = {}
    for spec in (stores if stores is not None else get_encrypted_stores()):
        per_store[spec.name] = _reencrypt_store(db, spec, service, batch_size)
    return {
        "stores": per_store,
        "totals": {
            "rewritten": sum(s["rewritten"] for s in per_store.values()),
            "already_current": sum(s["already_current"] for s in per_store.values()),
            "skipped_concurrent": sum(s["skipped_concurrent"] for s in per_store.values()),
            "unreadable": sum(s["unreadable"] for s in per_store.values()),
        },
    }


def _report_store(
    db: Session,
    spec: EncryptedStoreSpec,
    service: _enc.EncryptionService,
    batch_size: int,
) -> Dict[str, int]:
    counts = {"primary": 0, "previous": 0, "unreadable": 0}
    if not _table_exists(db, spec.table_name, spec.schema):
        return counts
    cursor: Optional[Any] = None
    while True:
        items, next_cursor = spec.fetch_batch(db, cursor, batch_size)
        for _row_id, ciphertext in items:
            if service.is_encrypted_with_primary(ciphertext):
                counts["primary"] += 1
                continue
            try:
                service.decrypt(ciphertext)
                counts["previous"] += 1
            except _enc.EncryptionKeyError:
                counts["unreadable"] += 1
        if next_cursor is None:
            break
        cursor = next_cursor
    return counts


def report_key_usage(
    db: Session,
    *,
    encryption: Optional[_enc.EncryptionService] = None,
    stores: Optional[Iterable[EncryptedStoreSpec]] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Dict[str, Any]:
    """Read-only inventory of values encrypted under primary vs previous keys (safe-to-retire check)."""
    service = encryption if encryption is not None else _enc.get_encryption_service()
    per_store: Dict[str, Dict[str, int]] = {}
    for spec in (stores if stores is not None else get_encrypted_stores()):
        per_store[spec.name] = _report_store(db, spec, service, batch_size)
    total_previous = sum(s["previous"] for s in per_store.values())
    return {
        "stores": per_store,
        "totals": {
            "primary": sum(s["primary"] for s in per_store.values()),
            "previous": total_previous,
            "unreadable": sum(s["unreadable"] for s in per_store.values()),
        },
        "safe_to_remove_previous_keys": total_previous == 0,
    }


def _record_finish_audit(
    db: Session, *, action: str, job: Any, report: Dict[str, Any],
) -> None:
    """Persist a non-sensitive completion summary in ``audit_logs`` for multi-replica status reads."""
    from services import admin_audit

    payload = job.payload or {}
    who = admin_audit.AdminRequest(
        user_id=None,
        workspace_id=payload.get("workspace_id") or getattr(job, "workspace_id", None),
    )
    details = {
        "job_id": str(getattr(job, "id", "")),
        "requested_by": str(payload.get("requested_by") or ""),
        "report": report,
    }
    try:
        admin_audit.record(
            db, who, action=action, resource_type=AUDIT_RESOURCE,
            resource_id=str(getattr(job, "id", "")), details=details,
        )
    except Exception:  # noqa: BLE001 — completion audit must not discard already-committed re-encryption
        logger.exception("Failed to write completion audit for %s (job=%s)", action, getattr(job, "id", ""))


def latest_persisted_rotation_reports(db: Session) -> Dict[str, Optional[Dict[str, Any]]]:
    """Read the latest finished re-encryption and key-report summaries from ``audit_logs``."""
    from core.workspaces.audit import AuditLog

    out: Dict[str, Optional[Dict[str, Any]]] = {"reencrypt": None, "key_report": None}
    mapping = (("reencrypt", REENCRYPT_FINISHED_ACTION), ("key_report", REPORT_FINISHED_ACTION))
    for key, action in mapping:
        row = (
            db.query(AuditLog)
            .filter(AuditLog.action == action)
            .order_by(AuditLog.created_at.desc())
            .first()
        )
        details = getattr(row, "details", None) if row is not None else None
        if isinstance(details, dict) and isinstance(details.get("report"), dict):
            out[key] = details["report"]
    return out


def _run_reencrypt_job(job: Any) -> Dict[str, Any]:
    from core.database.database import SessionLocal

    batch_size = int((job.payload or {}).get("batch_size") or DEFAULT_BATCH_SIZE)
    db = SessionLocal()
    try:
        report = reencrypt_all_stores(db, batch_size=max(1, min(batch_size, 1000)))
        _record_finish_audit(db, action=REENCRYPT_FINISHED_ACTION, job=job, report=report)
        return report
    finally:
        db.close()


def _run_report_job(job: Any) -> Dict[str, Any]:
    from core.database.database import SessionLocal

    batch_size = int((job.payload or {}).get("batch_size") or DEFAULT_BATCH_SIZE)
    db = SessionLocal()
    try:
        report = report_key_usage(db, batch_size=max(1, min(batch_size, 1000)))
        _record_finish_audit(db, action=REPORT_FINISHED_ACTION, job=job, report=report)
        return report
    finally:
        db.close()


@job_handler(REENCRYPT_JOB_KIND, concurrency=1, max_attempts=3)
async def handle_reencrypt_job(job: Any) -> Dict[str, Any]:
    """Durable PRD-276 job handler for staged credential re-encryption."""
    report = await asyncio.to_thread(_run_reencrypt_job, job)
    logger.info("Credential re-encryption completed: %s", report["totals"])
    return report


@job_handler(REPORT_JOB_KIND, concurrency=1, max_attempts=3)
async def handle_key_report_job(job: Any) -> Dict[str, Any]:
    """Durable PRD-276 job handler for credential key-usage reporting."""
    report = await asyncio.to_thread(_run_report_job, job)
    logger.info("Credential key-usage report completed: %s", report["totals"])
    return report
