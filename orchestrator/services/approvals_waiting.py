"""PRD-315 2.1: which pending approvals still wait for a person, as the approvals list says it.

An approval nobody answers in time stays ``pending`` in its row, and so does one whose ticket was cancelled or
closed. Needs you leaves both out of its number (``services.needs_you``), while the list gave them as pending like
any other, so Governance showed Grant buttons on approvals nobody was waiting for. Each such row now says that it
stopped waiting, and why, by Needs you's own rule: the page and the number cannot disagree.

It changes nothing about who may answer an approval, or about what an answer given late does.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import or_

from core.models.approval_grants import KIND_APPROVAL, KIND_QUESTION, ApprovalGrant, GrantStatus
from core.services.approval_grants import is_lapsed
from services.needs_you import waiting_approvals

# Why a pending approval no longer waits: the row's ``stopped_waiting``. A row that still waits has no such key.
EXPIRED = "expired"            # its time to be answered passed
TICKET_ENDED = "ticket_ended"  # the ticket it was for is cancelled or closed


def list_order(status: Optional[str], kind: Optional[str]) -> Tuple[Any, ...]:
    """Newest first. The pending approvals start with those still in time, so the list's limit never leaves out
    one a person can answer in favour of one that expired."""
    newest = ApprovalGrant.requested_at.desc()
    if (status, kind) != (GrantStatus.PENDING.value, KIND_APPROVAL):
        return (newest,)
    in_time = or_(ApprovalGrant.expires_at.is_(None), ApprovalGrant.expires_at > datetime.now(timezone.utc))
    return (in_time.desc(), newest)


def with_stopped_waiting(db: Any, workspace_id: Any, grants: List[Any],
                         payloads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``payloads`` (one per grant of ``grants``), each pending approval that waits for nobody saying why
    (``stopped_waiting``). Questions stay open until they are answered, and an answered approval has its status."""
    pending = [g.id for g in grants if getattr(g, "status", None) == GrantStatus.PENDING.value
               and getattr(g, "kind", None) != KIND_QUESTION]
    if not pending:
        return payloads
    stopped = set(pending) - waiting_approvals(db, workspace_id, pending)
    return [{**payload, "stopped_waiting": EXPIRED if is_lapsed(grant) else TICKET_ENDED}
            if grant.id in stopped else payload
            for grant, payload in zip(grants, payloads)]
