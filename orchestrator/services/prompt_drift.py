"""The weekly check that the prompts in use still pass their test cases (PRD-307 §4.3). Off by default.

``PROMPT_EVAL_DRIFT_SWEEP_ENABLED`` starts it (``services/scheduler_boot.py``). Three kinds on the durable queue:

* ``prompts.eval_drift_sweep``, once a week, lists every prompt in use that has test cases: the stored prompts, and
  each open workspace's agent personas and Playbook steps (``workspace_prompt_test_cases``). It queues one check
  each, ``CHECK_EVERY_SECONDS`` apart, so a run never spends its time waiting behind the others;
* ``prompts.eval_drift_check`` runs one prompt's cases on the words in use. A prompt being tested, or that cannot be
  (its agent is gone, its model is not set), is logged and left until next week;
* ``prompts.eval_drift_verdict`` looks at that run until it has ended, and files a ticket when a case that used to
  pass now fails (``prompt_drift_ticket``).

A stored prompt's run is the install's overhead, booked in its default workspace, as every system run of one is. A
workspace's own prompt is run as that workspace's spending, inside its limits.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.jobs.queue import enqueue
from core.jobs.registry import job_handler
from core.models.system_prompts import RUN_ACTIVE_STATES, RUN_DONE, SystemPrompt, SystemPromptTestRun
from core.models.workspace_prompts import AGENT_PERSONA, WorkspacePromptTestCase, WorkspacePromptTestRun
from services.workspace_prompts import runs as workspace_runs
from services.workspace_prompts.versions import Prompt, close_stopped_runs, found

logger = logging.getLogger(__name__)

SWEEP_KIND = "prompts.eval_drift_sweep"
CHECK_KIND = "prompts.eval_drift_check"
VERDICT_KIND = "prompts.eval_drift_verdict"
SWEEP_DAY, SWEEP_HOUR_UTC = "mon", 5
CHECK_EVERY_SECONDS = 120
VERDICT_POLL_SECONDS = 300
VERDICT_POLLS = 12  # an hour of looks: past RUN_STALE_AFTER, when a run a restart stopped is closed

PLAYBOOKS_PAGE = "/assignments?tab=playbooks"  # where a Playbook is edited; its own address opens its Run dialog

STORED, WORKSPACE = "stored", "workspace"
_RUNS = {STORED: SystemPromptTestRun, WORKSPACE: WorkspacePromptTestRun}


def _later(seconds: int) -> datetime:
    return datetime.now(timezone.utc) + timedelta(seconds=seconds)


# ------------------------------------------------------------------ the sweep


def _stored_prompts(db: Session) -> List[Dict[str, str]]:
    from core.services.prompt_route_check import prompts_with_cases

    return [{"source": STORED, "prompt_id": str(prompt.id)} for prompt, _live in prompts_with_cases(db)]


def _workspace_prompts(db: Session) -> List[Dict[str, str]]:
    """Every workspace prompt with a test case, in the workspaces that are open: not paused, not deleted."""
    from core.models.workspaces import Workspace

    cases = WorkspacePromptTestCase
    rows = (db.query(cases.workspace_id, cases.target_kind, cases.target_id)
            .join(Workspace, Workspace.id == cases.workspace_id)
            .filter(Workspace.paused_at.is_(None), Workspace.deleted_at.is_(None))
            .distinct().order_by(cases.workspace_id, cases.target_kind, cases.target_id).all())
    return [{"source": WORKSPACE, "workspace_id": str(workspace_id), "kind": kind, "target_id": target_id}
            for workspace_id, kind, target_id in rows]


def sweep(db: Session, slot: str) -> int:
    """One check queued for every prompt in use that has test cases; how many. A second sweep of the same ``slot``
    queues nothing more. Commits."""
    queued = 0
    for place, prompt in enumerate([*_stored_prompts(db), *_workspace_prompts(db)]):
        key = f"{slot}:{prompt.get('prompt_id') or prompt['kind'] + ':' + prompt['target_id']}"
        job = enqueue(db, CHECK_KIND, prompt, workspace_id=prompt.get("workspace_id"), key=key,
                      run_at=_later(place * CHECK_EVERY_SECONDS))
        queued += job is not None
    db.commit()
    logger.info("[prompt-drift] sweep %s: %d check(s) queued", slot, queued)
    return queued


@job_handler(SWEEP_KIND, concurrency=1, workspace_concurrency=1)
async def run_sweep_job(job: Any) -> None:
    """The week's sweep, off the event loop."""
    from core.jobs.worker import on_own_session

    payload = job.payload if isinstance(job.payload, dict) else {}
    await asyncio.to_thread(on_own_session, sweep, str(payload.get("slot") or job.id))


# ------------------------------------------------------------------ one prompt's check


def _queue_verdict(db: Session, source: str, run_id: Any, workspace_id: str, poll: int = 1) -> None:
    enqueue(db, VERDICT_KIND, {"source": source, "run_id": str(run_id), "poll": poll}, workspace_id=workspace_id,
            key=f"{run_id}:{poll}", run_at=_later(VERDICT_POLL_SECONDS))


def _check_stored(db: Session, payload: Mapping[str, Any]) -> bool:
    """A system run of a stored prompt's live version; False when it cannot be made now."""
    from core.auth.session_audit import audit_workspace
    from core.services.prompt_route_check import SystemRun, route_now, start_system_run
    from core.services.prompt_versions import live_version

    prompt, workspace_id = db.get(SystemPrompt, UUID(str(payload["prompt_id"]))), audit_workspace()
    live = live_version(db, prompt.id) if prompt is not None else None
    route = route_now(db, prompt.slug, workspace_id) if live is not None and workspace_id is not None else None
    if route is None:
        logger.warning("[prompt-drift] stored prompt %s cannot be run now", payload["prompt_id"])
        return False
    wanted = SystemRun(prompt_id=prompt.id, slug=prompt.slug, draft_version_id=live.id, live_version_id=live.id,
                       route=route)
    return start_system_run(db, wanted, workspace_id,
                            lambda session, run: _queue_verdict(session, STORED, run.id, workspace_id)) is not None


def _check_workspace(db: Session, payload: Mapping[str, Any]) -> bool:
    """A run of the words a workspace's prompt sends now; False when it cannot be made now."""
    from core.services.prompt_versions import PromptChangeRefused

    prompt = Prompt(UUID(str(payload["workspace_id"])), str(payload["kind"]), str(payload["target_id"]))
    try:
        close_stopped_runs(db, found(db, prompt))
        run = workspace_runs.start_check(db, prompt)
    except PromptChangeRefused as refused:
        db.rollback()
        logger.info("[prompt-drift] %s %s is not checked this week: %s", prompt.kind, prompt.target_id, refused)
        return False
    _queue_verdict(db, WORKSPACE, run.id, str(prompt.workspace_id))
    db.commit()
    return True


def check(db: Session, payload: Mapping[str, Any]) -> bool:
    """One prompt's cases run on its words in use; whether a run was started."""
    return (_check_workspace if payload.get("source") == WORKSPACE else _check_stored)(db, payload)


@job_handler(CHECK_KIND, concurrency=1, workspace_concurrency=1)
async def run_check_job(job: Any) -> None:
    """One prompt's check, off the event loop."""
    from core.jobs.worker import on_own_session

    payload = job.payload if isinstance(job.payload, dict) else {}
    if payload.get("source") not in _RUNS:
        logger.warning("[prompt-drift] check job %s names no prompt", getattr(job, "id", None))
        return
    await asyncio.to_thread(on_own_session, check, payload)


# ------------------------------------------------------------------ the verdict


def _names(db: Session, run: Any) -> Optional[Dict[str, str]]:
    """How the ticket names the run's prompt and where it is read; None when the prompt is gone."""
    from core.services.prompt_retest_ticket import result_link
    from core.services.prompt_versions import PromptChangeRefused

    if isinstance(run, SystemPromptTestRun):
        prompt = db.get(SystemPrompt, run.prompt_id)
        return {"key": f"{STORED}:{prompt.slug}", "name": prompt.display_name, "link": result_link(prompt.slug, run.id)}
    try:
        target = found(db, Prompt(run.workspace_id, run.target_kind, run.target_id))
    except PromptChangeRefused:
        return None
    if target.is_auto:
        name, link = "Auto’s personality", "/settings/auto"
    elif target.kind == AGENT_PERSONA:
        name, link = f"{target.name}’s persona", f"/agents/{target.agent_id}/persona"
    else:
        name, link = target.name, PLAYBOOKS_PAGE
    return {"key": f"{target.kind}:{target.target_id}", "name": name, "link": link}


def _look_again(db: Session, payload: Mapping[str, Any], workspace_id: str) -> None:
    poll = int(payload.get("poll") or 1)
    if poll >= VERDICT_POLLS:
        logger.warning("[prompt-drift] run %s has not ended after %d looks", payload["run_id"], poll)
        return
    _queue_verdict(db, str(payload["source"]), payload["run_id"], workspace_id, poll + 1)
    db.commit()


def settle(db: Session, payload: Mapping[str, Any], workspace_id: str) -> Optional[int]:
    """The ticket for a check that found a drifted case (its id), or None. A run still going is looked at again; one
    that broke says nothing about the words and is only logged."""
    from core.services.prompt_run_reads import close_stopped
    from services.prompt_drift_ticket import drift_of, file_drift_ticket

    runs, run_id = _RUNS[str(payload["source"])], UUID(str(payload["run_id"]))
    close_stopped(db, runs, runs.id == run_id)
    run = db.get(runs, run_id)
    if run is None:
        return None
    if run.state in RUN_ACTIVE_STATES:
        _look_again(db, payload, workspace_id)
        return None
    if run.state != RUN_DONE:
        logger.warning("[prompt-drift] run %s broke: %s", run_id, run.error)
        return None
    names = _names(db, run)
    drifted = drift_of(db, run, **names) if names is not None else None
    return file_drift_ticket(db, UUID(workspace_id), drifted) if drifted is not None else None


@job_handler(VERDICT_KIND, concurrency=1, workspace_concurrency=1)
async def run_verdict_job(job: Any) -> None:
    """One look at a check's run, off the event loop."""
    from core.jobs.worker import on_own_session

    payload = job.payload if isinstance(job.payload, dict) else {}
    if payload.get("source") not in _RUNS or not payload.get("run_id") or not job.workspace_id:
        logger.warning("[prompt-drift] verdict job %s names no run", getattr(job, "id", None))
        return
    await asyncio.to_thread(on_own_session, settle, payload, str(job.workspace_id))


# ------------------------------------------------------------------ the schedule


class PromptDriftScheduler:
    """Declares the weekly sweep on the shared scheduler."""

    async def start(self, scheduler: Any) -> None:
        """The platform schedule: once a week."""
        from apscheduler.triggers.cron import CronTrigger

        from core.jobs.schedules import PLATFORM, schedule

        schedule(scheduler, SWEEP_KIND, PLATFORM,
                 CronTrigger(day_of_week=SWEEP_DAY, hour=SWEEP_HOUR_UTC, minute=0, timezone=timezone.utc))
        logger.info("[prompt-drift] weekly sweep: %s at %02d:00 UTC", SWEEP_DAY, SWEEP_HOUR_UTC)


def get_prompt_drift_scheduler() -> PromptDriftScheduler:
    """The sweep's scheduler: it holds nothing, so each call makes one."""
    return PromptDriftScheduler()


__all__ = [
    "CHECK_KIND", "PromptDriftScheduler", "STORED", "SWEEP_KIND", "VERDICT_KIND", "VERDICT_POLLS", "WORKSPACE", "check",
    "get_prompt_drift_scheduler", "settle", "sweep",
]
