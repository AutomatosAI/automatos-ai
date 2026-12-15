"""PRD-309 Wave 2: Credential Store binding & non-blocking resolution for Telemetry Datasources."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Optional, Tuple

from sqlalchemy.orm import Session

from core.credentials.encryption import get_encryption_service
from core.credentials.external_sources import SOURCE_INTERNAL, schema_field_list
from core.credentials.providers import resolve_external_async, resolve_external_sync
from core.credentials.resolver import get_credential_resolver
from core.models.credentials import Credential, CredentialType
from core.models.dashboards import TelemetryDatasource
from services.dashboards.telemetry.http_client import TelemetryHttpError, validate_credential_format
from services.module_host.module_pages import UNFIT, PageProblem

_BEARER_KEYS = ("token", "api_key", "apiKey", "bearer_token", "access_token", "value")


@dataclass(frozen=True)
class BoundCredentialSnapshot:
    """Detached DB-only snapshot of a bound Credential row (resolved AFTER DB txn release)."""

    credential_id: int
    workspace_id: Any
    source_kind: str
    encrypted_data: Optional[str]
    external_source_config: Optional[Dict[str, Any]]
    schema_definition: Any
    updated_at: Optional[datetime]


def _schema_field_names(cred_type: Optional[CredentialType]) -> set[str]:
    if cred_type is None:
        return set()
    return {
        str(f.get("name"))
        for f in schema_field_list(cred_type.schema_definition)
        if f.get("name")
    }


def _check_auth_mode_compatibility(auth_mode: str, cred_type: Optional[CredentialType]) -> None:
    if cred_type is None:
        raise PageProblem(UNFIT, "Referenced credential has no active credential type definition.")
    type_name = (cred_type.name or "").lower()
    fields = _schema_field_names(cred_type)
    if not fields:
        raise PageProblem(UNFIT, f"Credential type '{type_name}' defines no schema fields compatible with '{auth_mode}'.")
    if auth_mode in ("bearer", "proxy_token"):
        if type_name == "telemetry_bearer_token" or any(k in fields for k in _BEARER_KEYS):
            return
        raise PageProblem(
            UNFIT,
            f"Credential type '{type_name}' does not provide a bearer token field compatible with auth_mode='{auth_mode}'.",
        )
    if auth_mode == "basic":
        if type_name == "telemetry_basic_auth" or (("username" in fields or "user" in fields) and "password" in fields):
            return
        raise PageProblem(
            UNFIT,
            f"Credential type '{type_name}' must provide username and password fields for auth_mode='basic'.",
        )
    if auth_mode == "header":
        if type_name == "telemetry_custom_header" or ("header_name" in fields and "header_value" in fields):
            return
        raise PageProblem(
            UNFIT,
            f"Credential type '{type_name}' must provide header_name and header_value fields for auth_mode='header'.",
        )


def validate_credential_binding(
    db: Session,
    workspace_id: Any,
    auth_mode: str,
    credential_id: Optional[int],
) -> Optional[Credential]:
    """Validate ``credential_id`` belongs to ``workspace_id``, is active, unexpired, and matches ``auth_mode``."""
    if credential_id is None:
        return None
    if auth_mode in ("none", "cluster_proxy"):
        raise PageProblem(UNFIT, f"credential_id cannot be set when auth_mode is '{auth_mode}'.")
    if isinstance(credential_id, bool) or not isinstance(credential_id, int) or credential_id <= 0:
        raise PageProblem(UNFIT, "credential_id must be a positive integer.")
    cred = (
        db.query(Credential)
        .filter(
            Credential.id == credential_id,
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
        )
        .first()
    )
    if cred is None:
        raise PageProblem(UNFIT, "Referenced credential was not found or is inactive in this workspace.")
    if cred.expires_at is not None and cred.expires_at.replace(tzinfo=None) < datetime.utcnow():
        raise PageProblem(UNFIT, "Referenced credential has expired.")
    cred_type = db.query(CredentialType).filter(CredentialType.id == cred.credential_type_id).first()
    _check_auth_mode_compatibility(auth_mode, cred_type)
    return cred


def load_bound_credential_snapshot(db: Session, row: TelemetryDatasource) -> Optional[BoundCredentialSnapshot]:
    """Load DB-only metadata for a datasource's bound credential (zero outbound HTTP)."""
    if row.auth_mode in ("none", "cluster_proxy") or row.credential_id is None:
        return None
    cred = (
        db.query(Credential)
        .filter(
            Credential.id == row.credential_id,
            Credential.workspace_id == row.workspace_id,
            Credential.is_active.is_(True),
        )
        .first()
    )
    if cred is None:
        raise PageProblem(UNFIT, "The credential bound to this telemetry datasource is missing or inactive.")
    if cred.expires_at is not None and cred.expires_at.replace(tzinfo=None) < datetime.utcnow():
        raise PageProblem(UNFIT, "The credential bound to this telemetry datasource has expired.")
    cred_type = db.query(CredentialType).filter(CredentialType.id == cred.credential_type_id).first()
    return BoundCredentialSnapshot(
        credential_id=int(cred.id),
        workspace_id=cred.workspace_id,
        source_kind=str(getattr(cred, "source_kind", None) or SOURCE_INTERNAL),
        encrypted_data=cred.encrypted_data,
        external_source_config=dict(cred.external_source_config) if isinstance(cred.external_source_config, dict) else None,
        schema_definition=cred_type.schema_definition if cred_type else None,
        updated_at=cred.updated_at,
    )


def _format_resolved_auth(auth_mode: str, fields: Dict[str, Any]) -> str:
    if auth_mode in ("bearer", "proxy_token"):
        for key in _BEARER_KEYS:
            val = fields.get(key)
            if val is not None and str(val).strip():
                formatted = str(val).strip()
                validate_credential_format(auth_mode, formatted)
                return formatted
        raise PageProblem(UNFIT, "Bound credential is missing a bearer token value.")
    if auth_mode == "basic":
        user = str(fields.get("username") or fields.get("user") or "").strip()
        pwd = str(fields.get("password") or "")
        if not user or not pwd:
            raise PageProblem(UNFIT, "Bound credential is missing username or password for basic auth.")
        formatted = f"{user}:{pwd}"
        validate_credential_format(auth_mode, formatted)
        return formatted
    if auth_mode == "header":
        name = str(fields.get("header_name") or "").strip()
        val = str(fields.get("header_value") or "").strip()
        if not name or not val:
            raise PageProblem(UNFIT, "Bound credential is missing header_name or header_value.")
        formatted = f"{name}: {val}"
        validate_credential_format(auth_mode, formatted)
        return formatted
    raise PageProblem(UNFIT, f"Unsupported auth_mode '{auth_mode}' for Credential Store binding.")


def _audit_external_fetch(
    resolver: Any,
    snap: BoundCredentialSnapshot,
    *,
    success: bool,
    error_message: Optional[str] = None,
) -> None:
    cred_ref = SimpleNamespace(
        id=snap.credential_id,
        workspace_id=snap.workspace_id,
        source_kind=snap.source_kind,
    )
    resolver._record_external_audit(
        None,
        cred_ref,
        user_id=None,
        service_name="telemetry_datasource",
        success=success,
        error_message=error_message,
    )


def resolve_snapshot_sync(snap: BoundCredentialSnapshot, auth_mode: str) -> str:
    """Resolve a detached credential snapshot synchronously (outside any DB transaction)."""
    if snap.source_kind == SOURCE_INTERNAL:
        try:
            resolved = get_encryption_service().decrypt_dict(snap.encrypted_data)
            return _format_resolved_auth(auth_mode, resolved or {})
        except PageProblem:
            raise
        except (TelemetryHttpError, Exception) as exc:  # noqa: BLE001
            raise PageProblem(UNFIT, f"Could not resolve bound credential for telemetry datasource: {exc}") from None
    resolver = get_credential_resolver()
    cache_key = resolver._id_cache_key(snap.workspace_id, snap.credential_id, snap.updated_at)
    cached = resolver._get_id_cached(cache_key)
    if cached is not None:
        return _format_resolved_auth(auth_mode, cached)
    try:
        resolved = resolve_external_sync(
            source_kind=snap.source_kind,
            external_source_config=snap.external_source_config or {},
            schema_definition=snap.schema_definition,
            workspace_id=snap.workspace_id,
        )
        _audit_external_fetch(resolver, snap, success=True)
        resolver._put_id_cached(cache_key, resolved, resolver._external_ttl())
        return _format_resolved_auth(auth_mode, resolved or {})
    except PageProblem:
        raise
    except (TelemetryHttpError, Exception) as exc:  # noqa: BLE001
        _audit_external_fetch(resolver, snap, success=False, error_message=str(exc))
        raise PageProblem(UNFIT, f"Could not resolve bound credential for telemetry datasource: {exc}") from None


async def resolve_snapshot_async(snap: BoundCredentialSnapshot, auth_mode: str) -> str:
    """Resolve a detached credential snapshot asynchronously (outside any DB transaction)."""
    if snap.source_kind == SOURCE_INTERNAL:
        try:
            resolved = get_encryption_service().decrypt_dict(snap.encrypted_data)
            return _format_resolved_auth(auth_mode, resolved or {})
        except PageProblem:
            raise
        except (TelemetryHttpError, Exception) as exc:  # noqa: BLE001
            raise PageProblem(UNFIT, f"Could not resolve bound credential for telemetry datasource: {exc}") from None
    resolver = get_credential_resolver()
    cache_key = resolver._id_cache_key(snap.workspace_id, snap.credential_id, snap.updated_at)
    cached = resolver._get_id_cached(cache_key)
    if cached is not None:
        return _format_resolved_auth(auth_mode, cached)
    try:
        resolved = await resolve_external_async(
            source_kind=snap.source_kind,
            external_source_config=snap.external_source_config or {},
            schema_definition=snap.schema_definition,
            workspace_id=snap.workspace_id,
        )
        await asyncio.to_thread(_audit_external_fetch, resolver, snap, success=True)
        resolver._put_id_cached(cache_key, resolved, resolver._external_ttl())
        return _format_resolved_auth(auth_mode, resolved or {})
    except PageProblem:
        raise
    except (TelemetryHttpError, Exception) as exc:  # noqa: BLE001
        await asyncio.to_thread(_audit_external_fetch, resolver, snap, success=False, error_message=str(exc))
        raise PageProblem(UNFIT, f"Could not resolve bound credential for telemetry datasource: {exc}") from None


def load_credential_summaries(
    db: Session,
    workspace_id: Any,
    credential_ids: Iterable[Optional[int]],
) -> Dict[int, Tuple[str, str]]:
    """Return ``{credential_id: (name, source_kind)}`` for workspace credentials."""
    ids = sorted({int(cid) for cid in credential_ids if cid is not None})
    if not ids:
        return {}
    rows = (
        db.query(Credential.id, Credential.name, Credential.source_kind)
        .filter(Credential.workspace_id == workspace_id, Credential.id.in_(ids))
        .all()
    )
    return {int(r[0]): (str(r[1]), str(r[2] or SOURCE_INTERNAL)) for r in rows}
