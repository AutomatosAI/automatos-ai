"""Workspace-scoped credential resolution for BYO external sandbox drivers (Track C · IDEA-067).

Strictly binds every BYO sandbox driver (``byo_docker_sbx``, ``byo_cloudflare_sandbox``) to
the calling workspace's own active, unexpired ``Credential`` row — NEVER falling back to
global/platform credentials or host environment variables on multi-tenant editions.

Note: ORM models and resolver are imported lazily inside functions so importing
``services.sandbox.manager`` never registers Postgres-specific tables into ``Base.metadata``
for SQLite-backed unit tests.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from sqlalchemy import or_
from sqlalchemy.orm import Session

from services.sandbox.protocol import SandboxError, SandboxPolicyError

BYO_DRIVER_CREDENTIAL_TYPES: Mapping[str, str] = {
    "byo_docker_sbx": "docker_sandboxes",
    "byo_cloudflare_sandbox": "cloudflare_sandbox",
}


class ByoCredentialUnavailableError(SandboxPolicyError):
    """Raised when a workspace has no active, unexpired BYO credential for the requested driver."""


def required_credential_type_for(driver_name: str) -> Optional[str]:
    return BYO_DRIVER_CREDENTIAL_TYPES.get(driver_name)


def list_configured_byo_drivers(db: Session, workspace_id: UUID) -> List[str]:
    """Return sorted BYO sandbox driver names with an active, unexpired credential in ``workspace_id``."""
    from core.models.credentials import Credential, CredentialType

    now = datetime.utcnow()
    needed_types = list(BYO_DRIVER_CREDENTIAL_TYPES.values())
    rows = (
        db.query(CredentialType.name)
        .join(Credential, Credential.credential_type_id == CredentialType.id)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
            or_(Credential.expires_at.is_(None), Credential.expires_at > now),
            CredentialType.name.in_(needed_types),
        )
        .distinct()
        .all()
    )
    active_types = {r[0] for r in rows}
    return sorted(
        drv for drv, ctype in BYO_DRIVER_CREDENTIAL_TYPES.items() if ctype in active_types
    )


def _find_active_byo_credential_row(
    db: Session, workspace_id: UUID, ctype: str, slot_name: Optional[str],
) -> Any:
    from core.models.credentials import Credential, CredentialType

    now = datetime.utcnow()
    query = (
        db.query(Credential)
        .join(CredentialType, Credential.credential_type_id == CredentialType.id)
        .filter(
            Credential.workspace_id == workspace_id,
            Credential.is_active.is_(True),
            or_(Credential.expires_at.is_(None), Credential.expires_at > now),
            CredentialType.name == ctype,
        )
    )
    if slot_name:
        query = query.filter(Credential.name == slot_name.strip())
    return query.order_by(Credential.updated_at.desc(), Credential.id.desc()).first()


def resolve_byo_driver_credentials(
    db: Session,
    workspace_id: UUID,
    driver_name: str,
    *,
    slot_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve decrypted workspace credential data for ``driver_name`` strictly within ``workspace_id``."""
    from core.credentials.resolver import get_credential_resolver

    ctype = required_credential_type_for(driver_name)
    if ctype is None:
        raise SandboxPolicyError(f"Driver '{driver_name}' is not a BYO credentialed sandbox driver.")
    row = _find_active_byo_credential_row(db, workspace_id, ctype, slot_name)
    if row is None:
        raise ByoCredentialUnavailableError(
            f"Workspace has no active '{ctype}' credential configured for BYO sandbox driver '{driver_name}'. "
            "Connect it via Guided Setup or Settings → Credentials first."
        )
    try:
        data = get_credential_resolver().resolve_credential_by_id_sync(
            db, workspace_id, row.id, service_name=driver_name,
        )
    except (ValueError, KeyError) as exc:
        raise ByoCredentialUnavailableError(
            f"Credential '{ctype}' for BYO sandbox driver '{driver_name}' is unavailable ({type(exc).__name__})."
        ) from None
    except Exception as exc:  # noqa: BLE001 — transient DB/crypto errors stay retryable SandboxError
        raise SandboxError(
            f"Transient error resolving '{ctype}' credential for '{driver_name}' ({type(exc).__name__})."
        ) from None
    if not isinstance(data, Mapping):
        raise ByoCredentialUnavailableError(
            f"Could not resolve '{ctype}' credential for BYO sandbox driver '{driver_name}'."
        )
    out = dict(data)
    out["_workspace_id"] = str(workspace_id)
    out["_credential_id"] = str(row.id)
    return out
