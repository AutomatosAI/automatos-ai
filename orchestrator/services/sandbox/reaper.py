"""PRD-276 periodic reaper for expired/orphaned coding sandbox sessions (PRD-296 S2.1)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from core.jobs.registry import CATCH_UP_LATEST, job_handler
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


class SandboxReaperScheduler:
    """Declares the periodic sandbox reaper timer on the shared scheduler."""

    def __init__(self) -> None:
        self._scheduler: Any = None

    async def start(self, scheduler: Any) -> None:
        """Declare the anchored interval on the platform schedule (PRD-276 Wave 2c pattern)."""
        from core.jobs.schedules import PLATFORM, interval, schedule

        self._scheduler = scheduler
        schedule(scheduler, REAP_JOB_KIND, PLATFORM, interval(seconds=REAP_INTERVAL_SECONDS))
        logger.info("[sandbox] expired-session reaper scheduled every %ds", REAP_INTERVAL_SECONDS)


_reaper_scheduler: Optional[SandboxReaperScheduler] = None


def get_sandbox_reaper_scheduler() -> SandboxReaperScheduler:
    """The process's one sandbox reaper scheduler service."""
    global _reaper_scheduler
    if _reaper_scheduler is None:
        _reaper_scheduler = SandboxReaperScheduler()
    return _reaper_scheduler


@job_handler(REAP_JOB_KIND, concurrency=1, catch_up=CATCH_UP_LATEST)
async def handle_reap_expired_job(_job: Any) -> Dict[str, int]:
    """Async PRD-276 job handler executed directly inside ``JobWorker._run``."""
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return await reap_expired_sessions(db)
    finally:
        db.close()
