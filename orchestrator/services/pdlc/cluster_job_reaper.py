"""PRD-326 Wave 2B (US-204): Periodic background reaper for expired PDLC Cluster Agent jobs.

Runs on the unified PRD-276 scheduler (every 60s) to expire stale ``queued`` / ``leased``
and abandoned ``running`` cluster jobs, purge their ``signed_envelope`` ciphertext, and
reconcile linked ``PdlcEnvironmentPromotion`` rows to ``failed``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from core.jobs.registry import CATCH_UP_LATEST, job_handler

logger = logging.getLogger(__name__)

REAP_CLUSTER_JOBS_KIND = "pdlc.cluster_job_reap_expired"
REAP_CLUSTER_JOBS_INTERVAL_SECONDS = 60


class ClusterJobReaperScheduler:
    """Declares the periodic PDLC Cluster Agent job reaper on the shared scheduler."""

    def __init__(self) -> None:
        self._scheduler: Any = None

    async def start(self, scheduler: Any) -> None:
        """Schedule the anchored platform interval for expired cluster job sweeping."""
        from core.jobs.schedules import PLATFORM, interval, schedule

        self._scheduler = scheduler
        schedule(
            scheduler,
            REAP_CLUSTER_JOBS_KIND,
            PLATFORM,
            interval(seconds=REAP_CLUSTER_JOBS_INTERVAL_SECONDS),
        )
        logger.info("[pdlc-clusters] expired-job reaper scheduled every %ds", REAP_CLUSTER_JOBS_INTERVAL_SECONDS)


_reaper_scheduler: Optional[ClusterJobReaperScheduler] = None


def get_cluster_job_reaper_scheduler() -> ClusterJobReaperScheduler:
    """Return the process's singleton PDLC cluster-job reaper scheduler."""
    global _reaper_scheduler
    if _reaper_scheduler is None:
        _reaper_scheduler = ClusterJobReaperScheduler()
    return _reaper_scheduler


@job_handler(REAP_CLUSTER_JOBS_KIND, concurrency=1, catch_up=CATCH_UP_LATEST)
def handle_reap_expired_cluster_jobs(_job: Any) -> Dict[str, int]:
    """PRD-276 job handler sweeping expired cluster jobs and purging ciphertext."""
    from core.database.database import SessionLocal
    from services.pdlc.cluster_job_service import sweep_expired_cluster_jobs

    db = SessionLocal()
    try:
        expired = sweep_expired_cluster_jobs(db)
        db.commit()
        return {"expired": expired}
    finally:
        db.close()
