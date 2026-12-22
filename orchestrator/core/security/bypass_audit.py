"""A permission rule that was passed over leaves a row in the workspace's audit log (PRD-140, PRD-313 US-107).

The one bypass there is: Auto and the few named system agents may change what the workspace's hierarchy
would refuse any other agent. The row is in the transaction of the change it allowed. A row that cannot be
written does not stop the call, because permission was already given: it is logged and counted, and the
audit log then says that a row is missing.

``permission_bypass_log``, the table PRD-140 made for this, has never had a row: nothing called its writer.
The audit log says all that it would have said, so this writes to one place.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional
from uuid import UUID

from core.security.hierarchy_permissions import PermissionDecision
from core.workspaces import audit_failures
from core.workspaces.audit import AuditService

logger = logging.getLogger(__name__)

BYPASSED = "permission:bypassed"
_ID = re.compile(r"[0-9]{1,18}|[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def _target(decision: PermissionDecision) -> Optional[str]:
    """The target's id. A model may have typed a name or a sentence there instead: that is not kept."""
    named = decision.target_id or ""
    return named if _ID.fullmatch(named) else None


def record_bypass(db: Any, *, decision: PermissionDecision, workspace_id: UUID | str, tool: str) -> None:
    """Record one allowed bypass by ``tool``. Nothing when the hierarchy itself allowed the call. The caller
    commits. A savepoint keeps a failure here from undoing the caller's work."""
    if not decision.bypass:
        return
    try:
        with db.begin_nested():
            AuditService(db).add(
                workspace_id, None, BYPASSED, resource_type=decision.target_type, resource_id=_target(decision),
                details={"change_type": decision.change_type, "reason": decision.reason, "tool": tool,
                         "agent_id": decision.actor_agent_id})
    except Exception:
        logger.exception("[bypass_audit] a bypass by agent %s was not recorded", decision.actor_agent_id)
        audit_failures.note(str(workspace_id), BYPASSED)


__all__ = ["BYPASSED", "record_bypass"]
