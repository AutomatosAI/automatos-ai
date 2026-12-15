"""PRD-309 Wave 2: Credential Store binding & resolution for Telemetry Datasources."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple

from sqlalchemy.orm import Session

from core.credentials.external_sources import SOURCE_INTERNAL, schema_field_list
from core.credentials.resolver import resolve_credential_row_sync
from core.models.credentials import Credential, CredentialType
from core.models.dashboards import TelemetryDatasource
from services.dashboards.telemetry.http_client import TelemetryHttpError, validate_credential_format
from services.module_host.module_pages import UNFIT, PageProblem

_BEARER_KEYS = ("token", "api_key", "apiKey", "bearer_token", "access_token", "value")


def _schema_field_names(cred_type: Optional[CredentialType]) -> set[str]:
    if cred_type is None:
        return set()
    return {
        str(f.get("name"))
        for f in schema_field_list(cred_type.schema_definition)
        if f.get("name")
    }


def _check_auth_mode_compatibility(auth_mode: str, cred_type: Optional[CredentialType]) -> None:
    type_name = (cred_type.name if cred_type else "").lower()
    fields = _schema_field_names(cred_type)
    if auth_mode in ("bearer", "proxy_token"):
        if type_name == "telemetry_bearer_token" or not fields or any(k in fields for k in _BEARER_KEYS):
            return
        raise PageProblem(
            UNFIT,
            f"Credential type '{type_name}' does not provide a bearer token field compatible with auth_mode='{auth_mode}'.",
        )
    if auth_mode == "basic":
        if type_name == "telemetry_basic_auth" or not fields or (
            ("username" in fields or "user" in fields) and "password" in fields
        ):
            return
        raise PageProblem(
            UNFIT,
            f"Credential type '{type_name}' must provide username and password fields for auth_mode='basic'.",
        )
    if auth_mode == "header":
        if type_name == "telemetry_custom_header" or not fields or (
            "header_name" in fields and "header_value" in fields
        ):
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
    """Validate ``credential_id`` belongs to ``workspace_id``, is active, and matches ``auth_mode``."""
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
    cred_type = db.query(CredentialType).filter(CredentialType.id == cred.credential_type_id).first()
    _check_auth_mode_compatibility(auth_mode, cred_type)
    return cred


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


def resolve_bound_credential_sync(db: Session, row: TelemetryDatasource) -> Optional[str]:
    """Resolve runtime auth material for ``row`` via CredentialResolver (internal or external vault)."""
    if row.auth_mode in ("none", "cluster_proxy"):
        return None
    if row.credential_id is None:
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
    try:
        resolved = resolve_credential_row_sync(db, cred, service_name="telemetry_datasource")
        return _format_resolved_auth(row.auth_mode, resolved or {})
    except PageProblem:
        raise
    except (TelemetryHttpError, Exception) as exc:  # noqa: BLE001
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
