"""PRD-276 periodic reaper for expired/orphaned coding sandbox sessions (PRD-296 S2.1)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from core.jobs.registry import CATCH_UP_LATEST, job_handler
from core.models.sandbox_sessions import (
    OWNER_KIND_WORKFLOW_AGENT,
    OWNER_KIND_WORKFLOW_CHECK,
    STATUS_ACTIVE,
    STATUS_DESTROYING,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PROVISIONING,
    SandboxSession,
)
from core.models.workflow_definitions import RUNNING, WorkflowRun
from services.sandbox.manager import SandboxManager

logger = logging.getLogger(__name__)

REAP_JOB_KIND = "sandbox.reap_expired"
REAP_INTERVAL_SECONDS = 120
PROVISIONING_GRACE_SECONDS = 300


_WORKFLOW_OWNED_KINDS = (OWNER_KIND_WORKFLOW_CHECK, OWNER_KIND_WORKFLOW_AGENT)


def _orphaned_workflow_sessions(
    db: Session, cutoff: datetime,
) -> tuple[list[SandboxSession], int]:
    """Return active non-expired workflow_check/workflow_agent sessions whose WorkflowRun ended or disappeared."""
    active_sessions = (
        db.query(SandboxSession)
        .filter(
            SandboxSession.owner_kind.in_(_WORKFLOW_OWNED_KINDS),
            SandboxSession.status == STATUS_ACTIVE,
            SandboxSession.expires_at > cutoff,
        )
        .all()
    )
    if not active_sessions:
        return [], 0
    run_ids = [row.workflow_run_id for row in active_sessions if row.workflow_run_id is not None]
    live_runs: Dict[Any, str] = {}
    if run_ids:
        for run_id, state in db.query(WorkflowRun.id, WorkflowRun.state).filter(WorkflowRun.id.in_(run_ids)).all():
            live_runs[run_id] = state
    orphaned: list[SandboxSession] = []
    preserved = 0
    for row in active_sessions:
        if row.workflow_run_id is not None and live_runs.get(row.workflow_run_id) == RUNNING:
            preserved += 1
        else:
            orphaned.append(row)
    return orphaned, preserved


async def reap_expired_sessions(
    db: Session,
    *,
    manager: Optional[SandboxManager] = None,
    now: Optional[datetime] = None,
) -> Dict[str, int]:
    """Destroy expired/failed/stale/orphaned sessions while preserving running workflow sandboxes."""
    cutoff = now or datetime.now(timezone.utc)
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    prov_cutoff = cutoff - timedelta(seconds=PROVISIONING_GRACE_SECONDS)
    mgr = manager or SandboxManager()
    expired_candidates = (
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
    orphaned_workflows, _preserved = _orphaned_workflow_sessions(db, cutoff)
    seen = {row.id for row in expired_candidates}
    candidates = [*expired_candidates, *(row for row in orphaned_workflows if row.id not in seen)]
    reaped = 0
    for row in candidates:
        try:
            if await mgr.destroy_session(
                db, workspace_id=row.workspace_id, session_id=str(row.id), final_status=STATUS_EXPIRED,
            ):
                reaped += 1
        except Exception:  # noqa: BLE001 — one tenant's broken Worker/credential must never block other tenants
            logger.exception("[sandbox] reaper failed destroying session %s in workspace %s", row.id, row.workspace_id)
            db.rollback()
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
