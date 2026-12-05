"""Leader reconcile tick — the scheduler worker catches up with the DB.

Production runs several uvicorn workers; exactly one holds the scheduler lock
and hosts APScheduler (services.scheduler). Every write that changes what
should be scheduled — a scheduled task created, paused, resumed or cancelled,
a heartbeat toggled or re-configured — lands on whichever worker served the
request and only touches THAT worker's (usually absent) scheduler. Before this
tick the leader learned of the change at its next restart.

The tick runs on the leader every ``RECONCILE_INTERVAL_SECONDS`` and diffs the
DB against the registered jobs for both sources:

* ``agent_scheduled_tasks`` rows ↔ ``scheduled_task_<id>`` jobs
* ``agents.configuration.heartbeat`` blocks ↔ ``agent_hb_<id>`` jobs
* ``workspaces.settings.orchestrator.heartbeat`` blocks ↔ ``orch_hb_<workspace id>`` jobs
  (PRD-293 US-106: a saved change, a switch-off included, applies within one pass)
* cron playbooks (``workflow_recipes.schedule_config``) ↔ ``playbook_cron_<id>``
  jobs (F132: Auto's schedules reached no scheduler and fired only if a restart
  re-read them)
* scheduled social posts (``social_posts``, PRD-251 D10) ↔ ``social-publish-<id>``
  one-shot jobs at each post's slot (``modules/socials/schedule_jobs.py``)

Both reconcilers are idempotent, so a request-worker edit that DID land on the
leader is simply confirmed.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from services.scheduled_task_service import RECONCILE_INTERVAL_SECONDS, ScheduledTaskService

logger = logging.getLogger(__name__)

RECONCILE_JOB_ID = "schedule_reconcile"


def run_reconcile_once(scheduler: Any, db: Optional[Any] = None) -> Dict[str, Any]:
    """One pass over every source. Opens (and closes) its own session unless given one."""
    from modules.socials import schedule_jobs
    from services.heartbeat_service import get_heartbeat_service
    from services.playbook_scheduler import get_playbook_scheduler

    owns_db = db is None
    if owns_db:
        from core.database.database import SessionLocal

        db = SessionLocal()
    try:
        tasks = ScheduledTaskService(db, workspace_id=None).reconcile_with_scheduler(scheduler)
        heartbeat_service = get_heartbeat_service()
        heartbeats = heartbeat_service.reconcile_agent_heartbeats(db)
        orchestrator_heartbeats = heartbeat_service.reconcile_orchestrator_heartbeats(db)
        playbooks = get_playbook_scheduler().reconcile_with_db(db)
        socials = schedule_jobs.reconcile(scheduler, db)
    finally:
        if owns_db:
            db.close()
    return {
        "tasks": tasks, "heartbeats": heartbeats, "orchestrator_heartbeats": orchestrator_heartbeats,
        "playbooks": playbooks, "socials": socials,
    }


def _tick(scheduler: Any = None) -> None:
    """One pass. Registered WITHOUT args, resolving the live scheduler at call
    time, so the job never carries a scheduler instance."""
    try:
        if scheduler is None:
            from services.scheduler import get_unified_scheduler

            scheduler = get_unified_scheduler().apscheduler
        run_reconcile_once(scheduler)
    except Exception as exc:  # noqa: BLE001 — a failed pass must not kill the job
        logger.warning("[ScheduleReconcile] pass failed: %s", exc)


async def start_schedule_reconcile(scheduler: Any) -> bool:
    """Register the tick on the leader's APScheduler and run the first pass now.

    Returns False when this worker hosts no running scheduler (nothing to do).
    """
    if scheduler is None or not getattr(scheduler, "running", False):
        return False
    from apscheduler.triggers.interval import IntervalTrigger

    scheduler.add_job(
        _tick,
        IntervalTrigger(seconds=RECONCILE_INTERVAL_SECONDS),
        id=RECONCILE_JOB_ID,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    _tick(scheduler)
    logger.info("[ScheduleReconcile] tick registered every %ds", RECONCILE_INTERVAL_SECONDS)
    from services.socials_plan_maker import register as register_plan_tick

    register_plan_tick(scheduler)  # PRD-251B (US-B205): plans make their posts on the leader
    from services.socials_results import register as register_results

    register_results(scheduler)  # PRD-251C (US-C402): posts' numbers are read on the leader
    from services.push import receipts as push_receipts

    push_receipts.register(scheduler)  # PRD-266 US-010e: Expo's push receipts are read on the leader
    from services.mobile import digest as daily_digest

    daily_digest.register(scheduler)  # PRD-266 US-013: the daily digest is posted on the leader
    from services.proactive import retention as proactive_retention

    proactive_retention.register(scheduler)  # PRD-268 §6.2: proactive_runs keeps 90 days, pruned on the leader
    from services.workspace_move import jobs as workspace_move_jobs

    workspace_move_jobs.register(scheduler)  # PRD-273: expired export files are deleted on the leader
    return True
