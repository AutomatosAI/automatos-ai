"""Credential key rotation, startup decryption probe, and durable re-encryption jobs.

Implements PRD-281 Wave 1/2 + PRD-295 S0.2:
- Canonical registry of every store holding values encrypted by ``EncryptionService``
- Startup decryption probe (``verify_credential_key_on_boot``) that runs off the event loop,
  refuses to auto-generate a key when stored data exists or on non-local editions, and fails fast
  when no configured key can decrypt existing data (never logging ciphertext or plaintext)
- Durable PRD-276 jobs ``credentials.reencrypt`` and ``credentials.key_report`` walking every store
  in short-transaction batches with compare-and-swap writes so concurrent user updates are preserved.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import inspect as sa_inspect
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from config import config
from core.credentials.encryption import (
    EncryptionKeyError,
    EncryptionService,
    get_encryption_service,
    has_configured_key,
)
from core.jobs.registry import job_handler

logger = logging.getLogger(__name__)

REENCRYPT_JOB_KIND = "credentials.reencrypt"
REPORT_JOB_KIND = "credentials.key_report"
DEFAULT_BATCH_SIZE = 100
SHOPIFY_TOKEN_KEY = "shopify_access_token"
DELIVERY_CONTACT_KEY = "contact_sealed"
DELIVERY_JOB_KIND = "widget_destination.deliver"

_LAST_REENCRYPT_REPORT: Optional[Dict[str, Any]] = None
_LAST_KEY_REPORT: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class EncryptedStoreSpec:
    """Descriptor for one persistent location holding ``EncryptionService`` ciphertexts."""

    name: str
    table_name: str
    schema: Optional[str]
    fetch_batch: Callable[[Session, Optional[Any], int], List[Tuple[Any, str]]]
    write_cas: Callable[[Session, Any, str, str], bool]


def _table_exists(db: Session, table_name: str, schema: Optional[str] = None) -> bool:
    bind = db.get_bind()
    if bind is None:
        return False
    inspector = sa_inspect(bind)
    effective_schema = schema if bind.dialect.name == "postgresql" else None
    return bool(inspector.has_table(table_name, schema=effective_schema))


def _make_column_store(
    name: str,
    model_loader: Callable[[], Tuple[Any, str, str]],
) -> EncryptedStoreSpec:
    def _fetch(db: Session, last_id: Optional[Any], limit: int) -> List[Tuple[Any, str]]:
        model, pk_name, col_name = model_loader()
        pk_col = getattr(model, pk_name)
        val_col = getattr(model, col_name)
        query = db.query(pk_col, val_col).filter(val_col.isnot(None), val_col != "")
        if last_id is not None:
            query = query.filter(pk_col > last_id)
        return [(row[0], str(row[1])) for row in query.order_by(pk_col.asc()).limit(limit).all()]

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
    )


def _fetch_workspace_shopify_tokens(
    db: Session, last_id: Optional[Any], limit: int
) -> List[Tuple[Any, str]]:
    from core.models.core import Workspace

    query = db.query(Workspace.id, Workspace.settings).filter(Workspace.settings.isnot(None))
    if last_id is not None:
        query = query.filter(Workspace.id > last_id)
    out: List[Tuple[Any, str]] = []
    for ws_id, settings in query.order_by(Workspace.id.asc()).limit(limit).all():
        token = (settings or {}).get(SHOPIFY_TOKEN_KEY) if isinstance(settings, dict) else None
        if isinstance(token, str) and token:
            out.append((ws_id, token))
    return out


def _write_workspace_shopify_token(
    db: Session, row_id: Any, old_val: str, new_val: str
) -> bool:
    from core.models.core import Workspace

    ws = db.query(Workspace).filter(Workspace.id == row_id).first()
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
) -> List[Tuple[Any, str]]:
    from core.models.jobs import DONE, DEAD, Job

    query = db.query(Job.id, Job.payload).filter(
        Job.kind == DELIVERY_JOB_KIND,
        Job.status.notin_((DONE, DEAD)),
    )
    if last_id is not None:
        query = query.filter(Job.id > last_id)
    out: List[Tuple[Any, str]] = []
    for job_id, payload in query.order_by(Job.id.asc()).limit(limit).all():
        sealed = (payload or {}).get(DELIVERY_CONTACT_KEY) if isinstance(payload, dict) else None
        if isinstance(sealed, str) and sealed:
            out.append((job_id, sealed))
    return out


def _write_pending_delivery_job(
    db: Session, row_id: Any, old_val: str, new_val: str
) -> bool:
    from core.models.jobs import Job

    job = db.query(Job).filter(Job.id == row_id).first()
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
    from core.models.core import UserAPIKey

    return UserAPIKey, "id", "encrypted_key"


def _signing_secret_loader() -> Tuple[Any, str, str]:
    from core.models.run_callbacks import WorkspaceSigningSecret

    return WorkspaceSigningSecret, "workspace_id", "secret_encrypted"


def get_encrypted_stores() -> Tuple[EncryptedStoreSpec, ...]:
    """Return every store holding values encrypted by ``EncryptionService``."""
    from core.models.core import Workspace
    from core.models.jobs import Job

    return (
        _make_column_store("credentials.encrypted_data", _credential_loader),
        _make_column_store("user_api_keys.encrypted_key", _user_api_key_loader),
        _make_column_store("workspace_signing_secrets.secret_encrypted", _signing_secret_loader),
        EncryptedStoreSpec(
            name="workspaces.settings.shopify_access_token",
            table_name=Workspace.__table__.name,
            schema=Workspace.__table__.schema,
            fetch_batch=_fetch_workspace_shopify_tokens,
            write_cas=_write_workspace_shopify_token,
        ),
        EncryptedStoreSpec(
            name="jobs.payload.contact_sealed",
            table_name=Job.__table__.name,
            schema=Job.__table__.schema,
            fetch_batch=_fetch_pending_delivery_jobs,
            write_cas=_write_pending_delivery_job,
        ),
    )


def find_one_stored_ciphertext(
    db: Session, stores: Optional[Iterable[EncryptedStoreSpec]] = None
) -> Optional[Tuple[str, str]]:
    """Return ``(store_name, ciphertext)`` for the first stored value found, or ``None``."""
    for spec in (stores if stores is not None else get_encrypted_stores()):
        if not _table_exists(db, spec.table_name, spec.schema):
            continue
        batch = spec.fetch_batch(db, None, 1)
        if batch:
            return spec.name, batch[0][1]
    return None


def verify_credential_key_at_startup(
    db: Session,
    *,
    stores: Optional[Iterable[EncryptedStoreSpec]] = None,
    encryption: Optional[EncryptionService] = None,
) -> None:
    """Fail-closed startup check (PRD-281 US-102 / PRD-295 S0.2).

    - Refuses to auto-generate a key when stored encrypted data already exists or when
      ``AUTH_EDITION != "local"``.
    - Probes one stored value against the configured key(s); raises ``EncryptionKeyError`` if
      unreadable without logging any secret or ciphertext.
    """
    sample = find_one_stored_ciphertext(db, stores=stores)
    edition = (getattr(config, "AUTH_EDITION", "local") or "local").strip().lower()

    if encryption is None and not has_configured_key():
        if sample is not None:
            raise EncryptionKeyError(
                f"CREDENTIAL_ENCRYPTION_KEY is missing while encrypted data exists in {sample[0]}; "
                "refusing to generate a replacement key."
            )
        if edition != "local":
            raise EncryptionKeyError(
                f"CREDENTIAL_ENCRYPTION_KEY must be configured in AUTH_EDITION={edition}."
            )

    service = encryption if encryption is not None else get_encryption_service()
    if sample is None:
        return

    store_name, ciphertext = sample
    try:
        service.decrypt(ciphertext)
    except EncryptionKeyError as exc:
        raise EncryptionKeyError(
            f"Configured CREDENTIAL_ENCRYPTION_KEY cannot decrypt existing data in {store_name}; "
            "check CREDENTIAL_ENCRYPTION_KEY and CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS."
        ) from exc


def _verify_on_own_session() -> None:
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        verify_credential_key_at_startup(db)
    finally:
        db.close()


async def verify_credential_key_on_boot() -> None:
    """Run the startup credential-key probe off the asyncio event loop."""
    await asyncio.to_thread(_verify_on_own_session)


def _reencrypt_store(
    db: Session,
    spec: EncryptedStoreSpec,
    service: EncryptionService,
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

    last_id: Optional[Any] = None
    while True:
        batch = spec.fetch_batch(db, last_id, batch_size)
        if not batch:
            break
        for row_id, ciphertext in batch:
            last_id = row_id
            if service.is_encrypted_with_primary(ciphertext):
                counts["already_current"] += 1
                continue
            try:
                new_ciphertext, changed = service.rotate_token(ciphertext)
            except EncryptionKeyError:
                counts["unreadable"] += 1
                counts["unreadable_rows"].append(str(row_id))
                logger.warning("Credential re-encrypt skipped unreadable row in %s (id=%s)", spec.name, row_id)
                continue
            if changed and spec.write_cas(db, row_id, ciphertext, new_ciphertext):
                counts["rewritten"] += 1
            elif changed:
                counts["skipped_concurrent"] += 1
        db.commit()
    return counts


def reencrypt_all_stores(
    db: Session,
    *,
    encryption: Optional[EncryptionService] = None,
    stores: Optional[Iterable[EncryptedStoreSpec]] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Dict[str, Any]:
    """Walk every registered store in short-transaction batches and re-encrypt onto the primary key."""
    global _LAST_REENCRYPT_REPORT
    service = encryption if encryption is not None else get_encryption_service()
    per_store: Dict[str, Dict[str, Any]] = {}
    for spec in (stores if stores is not None else get_encrypted_stores()):
        per_store[spec.name] = _reencrypt_store(db, spec, service, batch_size)
    report = {
        "stores": per_store,
        "totals": {
            "rewritten": sum(s["rewritten"] for s in per_store.values()),
            "already_current": sum(s["already_current"] for s in per_store.values()),
            "skipped_concurrent": sum(s["skipped_concurrent"] for s in per_store.values()),
            "unreadable": sum(s["unreadable"] for s in per_store.values()),
        },
    }
    _LAST_REENCRYPT_REPORT = report
    return report


def _report_store(
    db: Session,
    spec: EncryptedStoreSpec,
    service: EncryptionService,
    batch_size: int,
) -> Dict[str, int]:
    counts = {"primary": 0, "previous": 0, "unreadable": 0}
    if not _table_exists(db, spec.table_name, spec.schema):
        return counts
    last_id: Optional[Any] = None
    while True:
        batch = spec.fetch_batch(db, last_id, batch_size)
        if not batch:
            break
        for row_id, ciphertext in batch:
            last_id = row_id
            if service.is_encrypted_with_primary(ciphertext):
                counts["primary"] += 1
                continue
            try:
                service.decrypt(ciphertext)
                counts["previous"] += 1
            except EncryptionKeyError:
                counts["unreadable"] += 1
    return counts


def report_key_usage(
    db: Session,
    *,
    encryption: Optional[EncryptionService] = None,
    stores: Optional[Iterable[EncryptedStoreSpec]] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Dict[str, Any]:
    """Read-only inventory of values encrypted under primary vs previous keys (safe-to-retire check)."""
    global _LAST_KEY_REPORT
    service = encryption if encryption is not None else get_encryption_service()
    per_store: Dict[str, Dict[str, int]] = {}
    for spec in (stores if stores is not None else get_encrypted_stores()):
        per_store[spec.name] = _report_store(db, spec, service, batch_size)
    total_previous = sum(s["previous"] for s in per_store.values())
    report = {
        "stores": per_store,
        "totals": {
            "primary": sum(s["primary"] for s in per_store.values()),
            "previous": total_previous,
            "unreadable": sum(s["unreadable"] for s in per_store.values()),
        },
        "safe_to_remove_previous_keys": total_previous == 0,
    }
    _LAST_KEY_REPORT = report
    return report


def last_rotation_reports() -> Dict[str, Optional[Dict[str, Any]]]:
    """Return the latest in-process re-encryption and key-usage reports (no secrets)."""
    return {
        "reencrypt": _LAST_REENCRYPT_REPORT,
        "key_report": _LAST_KEY_REPORT,
    }


def _run_reencrypt_job(job: Any) -> Dict[str, Any]:
    from core.database.database import SessionLocal

    batch_size = int((job.payload or {}).get("batch_size") or DEFAULT_BATCH_SIZE)
    db = SessionLocal()
    try:
        return reencrypt_all_stores(db, batch_size=max(1, min(batch_size, 1000)))
    finally:
        db.close()


def _run_report_job(job: Any) -> Dict[str, Any]:
    from core.database.database import SessionLocal

    batch_size = int((job.payload or {}).get("batch_size") or DEFAULT_BATCH_SIZE)
    db = SessionLocal()
    try:
        return report_key_usage(db, batch_size=max(1, min(batch_size, 1000)))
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
