"""The audit row of a GDPR export or erasure: who asked for it, and what was done (PRD-181, PRD-313 US-102)."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy import text

from core.workspaces.audit import AuditService
from core.workspaces.audit_actor import ACTOR_PERSON, ACTOR_SYSTEM

logger = logging.getLogger(__name__)

# ``requested_by`` for a signed-in person: this, then their users.id. A webhook names itself instead.
REQUESTED_BY_PERSON = "user:"
REQUESTER_ERASED = "requester_erased"


def _requester(db: Any, requested_by: Optional[str]) -> Dict[str, Any]:
    """The row's actor fields. A person the erasure itself removed is not named: the row says only that
    the requester is gone."""
    given = str(requested_by or "")
    number = given.removeprefix(REQUESTED_BY_PERSON)
    if not given.startswith(REQUESTED_BY_PERSON) or not (number.isascii() and number.isdigit()):
        return {"user_id": None, "actor_type": ACTOR_SYSTEM, "details": {"requested_by": requested_by}}
    if db.execute(text("SELECT 1 FROM users WHERE id = :id"), {"id": int(number)}).fetchone() is None:
        return {"user_id": None, "actor_type": ACTOR_SYSTEM, "details": {REQUESTER_ERASED: True}}
    return {"user_id": int(number), "actor_type": ACTOR_PERSON, "details": {}}


def audit_gdpr(db: Any, workspace_id: UUID | str, action: str, *, requested_by: Optional[str],
               workspace_absent: bool = False, **details: Any) -> None:
    """Write the row. When ``workspace_absent`` (or ``details["workspace_row_deleted"]``) is truthy its
    ``workspace_id`` is NULL, because the ``workspaces`` row is gone; ``resource_id`` keeps the id."""
    try:
        who = _requester(db, requested_by)
        erased = bool(details.get("workspace_row_deleted"))
        payload = {**details, **who.pop("details")}
        if erased:
            payload.setdefault("erased_workspace_id", str(workspace_id))
        AuditService(db).log(
            workspace_id=None if workspace_absent or erased else str(workspace_id),
            action=action,
            resource_type="workspace",
            resource_id=str(workspace_id),
            resource_name=details.get("subject_id"),
            details=payload,
            **who,
        )
    except Exception:
        logger.warning("[gdpr] audit failed for %s", action, exc_info=True)


__all__ = ["REQUESTED_BY_PERSON", "REQUESTER_ERASED", "audit_gdpr"]
