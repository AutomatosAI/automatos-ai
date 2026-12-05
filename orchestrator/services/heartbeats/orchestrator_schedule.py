"""The orchestrator heartbeat's schedule (PRD-293 US-106): a saved change applies within a minute.

Each workspace's ``settings.orchestrator.heartbeat`` block decides one ``orch_hb_<workspace id>``
job. Only the process that holds the scheduler lock runs a scheduler (``services.scheduler_boot``),
and a save lands on whichever process served it, so:

* the leader's reconcile tick (``services.schedule_reconcile``) brings every job in line with the
  saved blocks each pass: a block switched on gets its job, one switched off loses it, one whose
  settings changed is added again on its interval;
* the save route applies the block at once when the process that served it runs the scheduler,
  and changes nothing elsewhere: the tick catches up;
* a job carries only its workspace id. Each fire reads the block as saved at that moment, so a
  changed checklist, interval or active hours never runs from an older copy.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from services.proactive.heartbeat_bridge import orchestrator_job

logger = logging.getLogger(__name__)

JOB_PREFIX = "orch_hb_"
DEFAULT_INTERVAL_MINUTES = 30
SKIPPED_OFF = "heartbeat_off"

ADDED, CHANGED, REMOVED = "added", "changed", "removed"
OUTCOMES = (ADDED, REMOVED, CHANGED)

Result = Dict[str, Any]


def job_id(workspace_id: Any) -> str:
    """The scheduler job id of a workspace's orchestrator heartbeat."""
    return f"{JOB_PREFIX}{workspace_id}"


def _as_block(block: Any) -> Dict[str, Any]:
    """A copy of a stored heartbeat block, or an empty block when it is missing or not an object."""
    return dict(block) if isinstance(block, dict) else {}


def saved_block(settings: Any) -> Dict[str, Any]:
    """The heartbeat block a workspace's settings hold, or an empty block."""
    orchestrator = settings.get("orchestrator") if isinstance(settings, dict) else None
    return _as_block(orchestrator.get("heartbeat") if isinstance(orchestrator, dict) else None)


def _saved_blocks(db: Any) -> Dict[str, Dict[str, Any]]:
    """Every workspace's heartbeat block by workspace id, reading only ``settings -> 'orchestrator'
    -> 'heartbeat'`` from the database, never the rest of a workspace's settings."""
    from core.models.workspaces import Workspace

    heartbeat = Workspace.settings["orchestrator"]["heartbeat"].label("heartbeat")
    return {str(row.id): _as_block(row.heartbeat) for row in db.query(Workspace.id, heartbeat).all()}


def read_saved_block(workspace_id: str) -> Optional[Dict[str, Any]]:
    """The workspace's heartbeat block as stored now; None when the workspace no longer exists."""
    from core.database.database import SessionLocal
    from core.models.workspaces import Workspace

    db = SessionLocal()
    try:
        workspace = db.query(Workspace).get(workspace_id)
        return saved_block(workspace.settings) if workspace is not None else None
    finally:
        db.close()


class OrchestratorHeartbeatSchedule:
    """The ``orch_hb_*`` jobs on one heartbeat service's scheduler, and what each fire runs."""

    def __init__(self, service: Any) -> None:
        self._service = service
        # workspace id -> heartbeat_signature(...) of the job registered for it, so a pass
        # adds a job again only when its saved block changed.
        self._signatures: Dict[str, str] = {}

    def _runs_here(self) -> bool:
        scheduler = self._service._scheduler
        return bool(scheduler) and bool(getattr(scheduler, "running", False))

    def schedule(self, workspace_id: Any, block: Dict[str, Any]) -> None:
        """Add (or add again) the workspace's job, firing on the block's interval."""
        scheduler = self._service._scheduler
        ws_id = str(workspace_id)
        interval_minutes = block.get("interval_minutes", DEFAULT_INTERVAL_MINUTES)
        if scheduler.get_job(job_id(ws_id)):
            scheduler.remove_job(job_id(ws_id))
        trigger = self._service._interval_to_cron_trigger(interval_minutes)
        scheduler.add_job(
            self.fire,
            trigger,
            id=job_id(ws_id),
            args=[ws_id],
            replace_existing=True,
            max_instances=1,
        )
        self._signatures[ws_id] = self._service.heartbeat_signature(ws_id, block)
        logger.info(
            "[Heartbeat] Scheduled orchestrator heartbeat for ws=%s every %dm (cron: %s)",
            ws_id, interval_minutes, trigger,
        )

    def unschedule(self, workspace_id: Any) -> None:
        """Remove the workspace's job and forget its signature."""
        self._signatures.pop(str(workspace_id), None)
        self._service.unschedule_heartbeat(job_id(workspace_id))

    def sync(self, workspace_id: Any, block: Dict[str, Any]) -> str:
        """Bring one workspace's job in line with its saved block. Returns what changed:
        ``added``, ``changed``, ``removed``, or an empty string for nothing."""
        ws_id = str(workspace_id)
        present = self._service._scheduler.get_job(job_id(ws_id)) is not None
        if not block.get("enabled"):
            if present:
                self.unschedule(ws_id)
                return REMOVED
            return ""
        if not present:
            self.schedule(ws_id, block)
            return ADDED
        if self._signatures.get(ws_id) != self._service.heartbeat_signature(ws_id, block):
            self.schedule(ws_id, block)
            return CHANGED
        return ""

    def _scheduled_workspaces(self) -> List[str]:
        return [
            str(job.id)[len(JOB_PREFIX):]
            for job in self._service._scheduler.get_jobs()
            if str(getattr(job, "id", "")).startswith(JOB_PREFIX)
        ]

    def reconcile(self, db: Any) -> Dict[str, int]:
        """Make this process's ``orch_hb_*`` jobs match every workspace's saved block. A job
        whose workspace is gone is removed. Changes nothing where no scheduler runs."""
        if not self._runs_here():
            return {outcome: 0 for outcome in OUTCOMES}
        saved = _saved_blocks(db)
        desired = {**{ws_id: {} for ws_id in self._scheduled_workspaces()}, **saved}
        outcomes = [self.sync(ws_id, block) for ws_id, block in desired.items()]
        counts = {outcome: outcomes.count(outcome) for outcome in OUTCOMES}
        if any(counts.values()):
            logger.info("[Heartbeat] orchestrator reconcile: %s", counts)
        return counts

    def apply_saved(self, workspace_id: Any, settings: Any) -> bool:
        """Apply a just-saved block in this process when it runs the scheduler. Returns False
        where none runs: the leader's reconcile tick applies it within a minute."""
        if not self._runs_here():
            return False
        self.sync(workspace_id, saved_block(settings))
        return True

    async def fire(self, workspace_id: str) -> Optional[Result]:
        """One fire of the workspace's heartbeat, run from its block as saved now. A block
        switched off, or a workspace gone, since the last reconcile pass runs nothing."""
        block = await asyncio.to_thread(read_saved_block, workspace_id)
        if not block or not block.get("enabled"):
            logger.info("[Heartbeat] orchestrator heartbeat of ws=%s is off: nothing run", workspace_id)
            return {"status": "skipped", "reason": SKIPPED_OFF}
        return await orchestrator_job(self._service)(workspace_id, block)


def apply_saved_heartbeat(workspace_id: str, settings: Any) -> bool:
    """Apply a workspace's saved orchestrator heartbeat in the process that served the save.

    Best effort: the save has already committed, so a failure here is logged and the save
    stands; the leader's reconcile tick applies the block within a minute either way.
    """
    try:
        from services.heartbeat_service import get_heartbeat_service

        return get_heartbeat_service().orchestrator_schedule.apply_saved(workspace_id, settings)
    except Exception:  # noqa: BLE001 — logged; the save stands and the reconcile tick applies it
        logger.exception("[Heartbeat] the saved orchestrator heartbeat of ws=%s was not applied here", workspace_id)
        return False
