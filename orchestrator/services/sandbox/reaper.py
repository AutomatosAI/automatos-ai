"""PRD-276 periodic reaper for expired/orphaned coding sandbox sessions (PRD-296 S2.1)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from core.jobs.registry import job_handler
from core.models.sandbox_sessions import (
    STATUS_ACTIVE,
    STATUS_DESTROYING,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PROVISIONING,
    SandboxSession,
)
from services.sandbox.manager import SandboxManager

logger = logging.getLogger(__name__)

REAP_JOB_KIND = "sandbox.reap_expired"
REAP_INTERVAL_SECONDS = 120
PROVISIONING_GRACE_SECONDS = 300


async def reap_expired_sessions(
    db: Session,
    *,
    manager: Optional[SandboxManager] = None,
    now: Optional[datetime] = None,
) -> Dict[str, int]:
    """Destroy expired active, failed, and stale provisioning sessions and revoke ``gtok_*``."""
    cutoff = now or datetime.now(timezone.utc)
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    prov_cutoff = cutoff - timedelta(seconds=PROVISIONING_GRACE_SECONDS)
    mgr = manager or SandboxManager()
    candidates = (
        db.query(SandboxSession)
        .filter(
            or_(
                and_(SandboxSession.status == STATUS_ACTIVE, SandboxSession.expires_at <= cutoff),
                SandboxSession.status == STATUS_FAILED,
                and_(
                    SandboxSession.status.in_((STATUS_PROVISIONING, STATUS_DESTROYING)),
                    SandboxSession.created_at <= prov_cutoff,
                ),
            )
        )
        .all()
    )
    reaped = 0
    for row in candidates:
        if await mgr.destroy_session(
            db, workspace_id=row.workspace_id, session_id=str(row.id), final_status=STATUS_EXPIRED,
        ):
            reaped += 1
    return {"checked": len(candidates), "reaped": reaped}


@job_handler(REAP_JOB_KIND)
async def handle_reap_expired_job(_job: Any) -> Dict[str, int]:
    """Async PRD-276 job handler executed directly inside ``JobWorker._run``."""
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return await reap_expired_sessions(db)
    finally:
        db.close()
