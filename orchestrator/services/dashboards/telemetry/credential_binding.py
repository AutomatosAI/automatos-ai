"""PRD-309 Wave 2: Credential Store binding & non-blocking resolution for Telemetry Datasources."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.credentials.encryption import get_encryption_service
from core.credentials.external_sources import SOURCE_INTERNAL, schema_field_list
from core.credentials.providers import resolve_external_async, resolve_external_sync
from core.credentials.resolver import get_credential_resolver
from core.models.credentials import Credential, CredentialType
from core.models.dashboards import TelemetryDatasource
from services.dashboards.telemetry.credential_origin import bind_server, origin_of, recorded_servers
from services.dashboards.telemetry.http_client import TelemetryHttpError, url_origin, validate_credential_format
from services.module_host.module_pages import UNFIT, PageProblem

logger = logging.getLogger(__name__)

_BEARER_KEYS = ("token", "api_key", "apiKey", "bearer_token", "access_token", "value")
# The credential types made for a telemetry datasource; any other type is bound only when it is pinned to a host
# (``PIN_FIELD``), and is then sent to that host alone.
TELEMETRY_TYPES = frozenset({"telemetry_bearer_token", "telemetry_basic_auth", "telemetry_custom_header"})
PIN_FIELD = "allowed_host"
NO_CREDENTIAL_MODES = ("none", "cluster_proxy")
NOT_FOR_TELEMETRY = ("Credential type '{type_name}' is not one a telemetry datasource may use: choose a telemetry "
                     "credential, or one pinned to this datasource's host (allowed_host).")
NOT_PINNED_HERE = ("The credential bound to this telemetry datasource is pinned to another host, so it is not sent "
                   "to this one. Bind a credential made for this datasource.")
NOT_SENT_HERE = ("The credential bound to this telemetry datasource is sent to another server, so it is not sent to "
                 "this one. Bind a credential made for this datasource.")
NEW_ADDRESS_NEEDS_CREDENTIAL = ("Changing this datasource's address to another server (its scheme, host or port) needs "
                                "a credential for that server: enter its secret in credential, or send another "
                                "credential_id, with the new base_url; or clear the credential with credential set "
                                "to null.")
# What a person reads when the bound credential cannot be read; the source's own words go to the server log only.
NOT_RESOLVED = ("The credential bound to this telemetry datasource could not be read just now. Check it in Settings, "
                "then try again.")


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
    # For a credential not made for telemetry: the datasource's host, the only one its own ``allowed_host`` may name.
    pin_to_host: Optional[str] = None
    # The servers written for the credential (``credential_origin``; read by ``load_bound_credential_snapshot``, None
    # when not read), and this datasource's: the credential is sent to those alone, and to none when none is written.
    servers: Optional[FrozenSet[str]] = None
    sent_to: Optional[str] = None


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
    if type_name not in TELEMETRY_TYPES and PIN_FIELD not in fields:
        raise PageProblem(UNFIT, NOT_FOR_TELEMETRY.format(type_name=type_name))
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
    *,
    base_url: str,
    bound_by: Any = None,
) -> Optional[Credential]:
    """Validate ``credential_id`` belongs to ``workspace_id``, is active, unexpired and matches ``auth_mode``, and bind
    it to ``base_url``'s server (``credential_origin.bind_server``: checked, then written for ``bound_by``, the
    person binding it, in the caller's transaction). The credential's row is held ``FOR UPDATE`` meanwhile, so two
    binds of one credential never interleave; it is taken after the datasource's own row (``docs/dashboards``)."""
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
        .with_for_update()
        .first()
    )
    if cred is None:
        raise PageProblem(UNFIT, "Referenced credential was not found or is inactive in this workspace.")
    if cred.expires_at is not None and cred.expires_at.replace(tzinfo=None) < datetime.utcnow():
        raise PageProblem(UNFIT, "Referenced credential has expired.")
    cred_type = db.query(CredentialType).filter(CredentialType.id == cred.credential_type_id).first()
    _check_auth_mode_compatibility(auth_mode, cred_type)
    bind_server(db, workspace_id, credential_id, base_url, bound_by)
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
    made_for_telemetry = cred_type is not None and (cred_type.name or "").lower() in TELEMETRY_TYPES
    return BoundCredentialSnapshot(
        credential_id=int(cred.id),
        workspace_id=cred.workspace_id,
        source_kind=str(getattr(cred, "source_kind", None) or SOURCE_INTERNAL),
        encrypted_data=cred.encrypted_data,
        external_source_config=dict(cred.external_source_config) if isinstance(cred.external_source_config, dict) else None,
        schema_definition=cred_type.schema_definition if cred_type else None,
        updated_at=cred.updated_at,
        pin_to_host=None if made_for_telemetry else url_origin(row.base_url)[1],
        servers=recorded_servers(db, row.workspace_id, int(cred.id)),
        sent_to=origin_of(row.base_url),
    )


def _check_format(auth_mode: str, formatted: str) -> str:
    try:
        validate_credential_format(auth_mode, formatted)
    except TelemetryHttpError as exc:
        raise PageProblem(UNFIT, str(exc)) from None
    return formatted


def _format_resolved_auth(auth_mode: str, fields: Dict[str, Any]) -> str:
    if auth_mode in ("bearer", "proxy_token"):
        for key in _BEARER_KEYS:
            val = fields.get(key)
            if val is not None and str(val).strip():
                return _check_format(auth_mode, str(val).strip())
        raise PageProblem(UNFIT, "Bound credential is missing a bearer token value.")
    if auth_mode == "basic":
        user = str(fields.get("username") or fields.get("user") or "").strip()
        pwd = str(fields.get("password") or "")
        if not user or not pwd:
            raise PageProblem(UNFIT, "Bound credential is missing username or password for basic auth.")
        return _check_format(auth_mode, f"{user}:{pwd}")
    if auth_mode == "header":
        name = str(fields.get("header_name") or "").strip()
        val = str(fields.get("header_value") or "").strip()
        if not name or not val:
            raise PageProblem(UNFIT, "Bound credential is missing header_name or header_value.")
        return _check_format(auth_mode, f"{name}: {val}")
    raise PageProblem(UNFIT, f"Unsupported auth_mode '{auth_mode}' for Credential Store binding.")


def _pinned_here(snap: BoundCredentialSnapshot, fields: Mapping[str, Any]) -> None:
    """Refuse a credential whose written servers are not this datasource's (none written refuses too), and, for a
    credential not made for telemetry, one whose own ``allowed_host`` does not name the datasource's host."""
    if snap.servers is not None and snap.sent_to not in snap.servers:
        raise PageProblem(UNFIT, NOT_SENT_HERE)
    if snap.pin_to_host is None:
        return
    pinned = str(fields.get(PIN_FIELD) or "").strip().lower().rstrip(".")
    if pinned != snap.pin_to_host:
        raise PageProblem(UNFIT, NOT_PINNED_HERE)


def _formatted(snap: BoundCredentialSnapshot, auth_mode: str, fields: Optional[Mapping[str, Any]]) -> str:
    """The resolved credential as the request sends it, once it may be sent to this datasource's host."""
    resolved = dict(fields or {})
    _pinned_here(snap, resolved)
    return _format_resolved_auth(auth_mode, resolved)


def credential_for_new_address(row: TelemetryDatasource, base_url: str, auth_mode: str,
                               patch: Mapping[str, Any]) -> None:
    """Refuse a change of the datasource's address to another server (``url_origin``) that keeps its stored or
    bound credential: the change enters a new secret, binds another credential (whose servers
    ``validate_credential_binding`` then checks), or clears it with ``credential`` set to null and no
    ``credential_id``. Sending the bound ``credential_id`` again keeps the credential, so it is not one given for the
    new server."""
    if auth_mode in NO_CREDENTIAL_MODES or _same_origin(row.base_url, base_url):
        return
    holds_one = row.credential_id is not None or row.credential_encrypted is not None
    raw = patch.get("credential")
    new_id = patch.get("credential_id")
    sends_one = (new_id is not None and new_id != row.credential_id) or (raw is not None and str(raw).strip() != "")
    clears_it = "credential" in patch and raw is None and new_id is None
    if holds_one and not (sends_one or clears_it):
        raise PageProblem(UNFIT, NEW_ADDRESS_NEEDS_CREDENTIAL)


def _same_origin(before: str, after: str) -> bool:
    """Whether two addresses name one server; an address that does not parse names no server."""
    try:
        return url_origin(before) == url_origin(after)
    except TelemetryHttpError:
        return False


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


def _not_resolved(snap: BoundCredentialSnapshot) -> PageProblem:
    """The refusal of a credential that could not be read: its detail logged on the server (called inside the
    ``except``, so the log carries it), one fixed sentence for whoever reads the feed (``NOT_RESOLVED``)."""
    logger.warning("[dashboards] the credential %s bound to a telemetry datasource could not be read (%s)",
                   snap.credential_id, snap.source_kind, exc_info=True)
    return PageProblem(UNFIT, NOT_RESOLVED)


def resolve_snapshot_sync(snap: BoundCredentialSnapshot, auth_mode: str) -> str:
    """Resolve a detached credential snapshot synchronously (outside any DB transaction)."""
    if snap.source_kind == SOURCE_INTERNAL:
        try:
            resolved = get_encryption_service().decrypt_dict(snap.encrypted_data)
        except Exception:  # noqa: BLE001
            raise _not_resolved(snap) from None
        return _formatted(snap, auth_mode, resolved)
    resolver = get_credential_resolver()
    cache_key = resolver._id_cache_key(snap.workspace_id, snap.credential_id, snap.updated_at)
    cached = resolver._get_id_cached(cache_key)
    if cached is not None:
        return _formatted(snap, auth_mode, cached)
    try:
        resolved = resolve_external_sync(
            source_kind=snap.source_kind,
            external_source_config=snap.external_source_config or {},
            schema_definition=snap.schema_definition,
            workspace_id=snap.workspace_id,
        )
    except Exception as exc:  # noqa: BLE001
        _audit_external_fetch(resolver, snap, success=False, error_message=str(exc))
        raise _not_resolved(snap) from None
    _audit_external_fetch(resolver, snap, success=True)
    resolver._put_id_cached(cache_key, resolved, resolver._external_ttl())
    return _formatted(snap, auth_mode, resolved)


async def resolve_snapshot_async(snap: BoundCredentialSnapshot, auth_mode: str) -> str:
    """Resolve a detached credential snapshot asynchronously (outside any DB transaction)."""
    if snap.source_kind == SOURCE_INTERNAL:
        try:
            resolved = get_encryption_service().decrypt_dict(snap.encrypted_data)
        except Exception:  # noqa: BLE001
            raise _not_resolved(snap) from None
        return _formatted(snap, auth_mode, resolved)
    resolver = get_credential_resolver()
    cache_key = resolver._id_cache_key(snap.workspace_id, snap.credential_id, snap.updated_at)
    cached = resolver._get_id_cached(cache_key)
    if cached is not None:
        return _formatted(snap, auth_mode, cached)
    try:
        resolved = await resolve_external_async(
            source_kind=snap.source_kind,
            external_source_config=snap.external_source_config or {},
            schema_definition=snap.schema_definition,
            workspace_id=snap.workspace_id,
        )
    except Exception as exc:  # noqa: BLE001
        await asyncio.to_thread(_audit_external_fetch, resolver, snap, success=False, error_message=str(exc))
        raise _not_resolved(snap) from None
    await asyncio.to_thread(_audit_external_fetch, resolver, snap, success=True)
    resolver._put_id_cached(cache_key, resolved, resolver._external_ttl())
    return _formatted(snap, auth_mode, resolved)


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
