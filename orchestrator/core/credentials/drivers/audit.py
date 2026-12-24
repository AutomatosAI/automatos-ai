"""Shared fail-closed audit logging and PRD-286 expiry transitions for Plane 1 auth drivers."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from core.models.credentials import CredentialAuditLog

logger = logging.getLogger(__name__)


class DriverAuditError(RuntimeError):
    """Raised when a fail-closed credential audit row cannot be persisted."""


def _lookup_credential_workspace(db: Any, credential_id: Optional[int]) -> Optional[Any]:
    if credential_id is None or not hasattr(db, "query"):
        return None
    from core.models.credentials import Credential

    try:
        return (
            db.query(Credential.workspace_id)
            .filter(Credential.id == credential_id)
            .scalar()
        )
    except Exception:  # noqa: BLE001 — unit test fakes may not expose credentials table
        return None


def record_driver_audit(
    db: Any,
    *,
    credential_id: int,
    action: str,
    success: bool,
    user_id: Optional[str] = None,
    workspace_id: Optional[Any] = None,
    error_message: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist one ``CredentialAuditLog`` row fail-closed (never logs secrets).

    If persistence fails, rolls back and raises ``DriverAuditError`` so the caller
    withholds the minted or refreshed token.
    """
    from core.credentials.external_sources import compute_actor_hash

    resolved_ws = workspace_id if workspace_id is not None else _lookup_credential_workspace(db, credential_id)
    try:
        entry = CredentialAuditLog(
            credential_id=credential_id,
            workspace_id=resolved_ws,
            action=action,
            user_id=user_id,
            actor_hash=compute_actor_hash(user_id),
            success=bool(success),
            error_message=(error_message or "")[:500] or None,
            audit_metadata=dict(metadata or {}),
        )
        db.add(entry)
        db.commit()
    except Exception as exc:  # noqa: BLE001 — fail closed: withhold token if audit fails
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            pass
        logger.error("Credential driver audit write failed for credential %s (%s)", credential_id, action)
        raise DriverAuditError("Credential access could not be audited, so the token was withheld.") from exc


def mark_credential_expired(
    db: Any,
    *,
    credential: Any,
    workspace_id: Any,
    app_name: str,
    reason: str,
) -> None:
    """Mark a workspace credential as ``expired`` and emit PRD-286 ``notify_expired``."""
    try:
        credential.test_status = "expired"
        credential.test_message = reason[:500]
        credential.last_tested = datetime.now(timezone.utc).replace(tzinfo=None)
        db.commit()
    except Exception:  # noqa: BLE001 — best effort state flip; caller still raises expiry error
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            pass
        logger.warning("Could not persist expired status for credential %s", getattr(credential, "id", None))

    if workspace_id is not None:
        try:
            from core.composio.expiry_notice import notify_expired

            notify_expired(workspace_id, app_name)
        except Exception:  # noqa: BLE001 — notice delivery never hides the expiry error
            logger.debug("notify_expired skipped for workspace %s app %s", workspace_id, app_name)


def clear_credential_expired(db: Any, *, credential: Any, message: str) -> None:
    """Take the ``expired`` mark off a credential its provider has just accepted; other states are kept."""
    if db is None or getattr(credential, "test_status", None) != "expired":
        return
    try:
        credential.test_status = "not_tested"
        credential.test_message = message[:500]
        credential.last_tested = datetime.now(timezone.utc).replace(tzinfo=None)
        db.commit()
    except Exception:  # noqa: BLE001 — the token is good; a mark that stays is cleared by the next one
        db.rollback()
        logger.warning("Could not clear expired status for credential %s", getattr(credential, "id", None))
