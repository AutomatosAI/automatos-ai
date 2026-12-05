"""Re-testing stored prompts when the model they run on moves (PRD-294 §4.6, US-301 and US-302).

Two kinds on the durable queue (``core.jobs``); nothing here runs inside a request:

* ``prompt_route.check`` runs the check (``core.services.prompt_route_check``) for the install's default workspace
  (``audit_workspace``): every stored prompt with cases whose route moved gets a re-test, started by the system.
  It is queued
  * right after the Auto model restamp (``auto_model_sync.restamp_after_settings_change``);
  * after a write that changes a setting in ``ROUTE_SETTINGS`` through the System Settings API (update, bulk
    update, reset) or the platform tool (``queue_check_after_settings_write``), ``CHECK_DELAY_SECONDS`` later;
  * once a day at ``DAILY_CHECK_HOUR_UTC`` and once at boot (``PromptRouteScheduler``), which also catches a
    change no writer announces: the environment, the install's model policy, a migration.
  Queueing never raises: a check that cannot be queued is logged, the write that asked for it stands, and the
  daily check catches the change.
* ``prompt_route.verdict`` (key ``<run id>:<look>``) looks at a re-test ``VERDICT_POLL_SECONDS`` after it was
  started; while it is still queued or running it looks again, at most ``VERDICT_POLLS`` times (past the runner's
  ``RUN_STALE_AFTER``, when a run a restart stopped is closed). A finished re-test that failed files the ticket of
  ``core.services.prompt_retest_ticket``. Nothing waits on it (D14).

The re-tests are the install's overhead: the runner books them as ``prompt_test`` (D15).
"""
from __future__ import annotations

import asyncio
import functools
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
from uuid import UUID

from core.jobs.queue import enqueue, enqueue_now
from core.jobs.registry import job_handler

logger = logging.getLogger(__name__)

CHECK_KIND = "prompt_route.check"
VERDICT_KIND = "prompt_route.verdict"
TRIGGER_SETTINGS = "settings"
TRIGGER_RESTAMP = "auto_model_restamp"
TRIGGER_DAILY = "daily"
TRIGGER_BOOT = "boot"
# A check queued off a settings write waits past the life of the install-wide settings read cache.
CHECK_DELAY_SECONDS = 45
BOOT_DELAY_SECONDS = 120  # after the boot's seeds have written the prompts and their cases
DAILY_CHECK_HOUR_UTC = 4
VERDICT_POLL_SECONDS = 300
VERDICT_POLLS = 12  # an hour of looks: past RUN_STALE_AFTER, so a stopped re-test is closed and reported
# The system settings that move a stored prompt's model: the System LLM tier, the verifiers' models and memory
# distilling's. The orchestrator tier moves Auto's model and is announced by the restamp.
ROUTE_SETTINGS = frozenset({
    ("system_llm", "provider"), ("system_llm", "llm_provider"), ("system_llm", "model"), ("system_llm", "llm_model"),
    ("coordination", "verifier_model_mapping"), ("coordination", "verifier_fallback_model"),
    ("memory", "distill_model"), ("memory", "distill_provider"),
})

Changed = Iterable[Tuple[Any, Optional[str]]]  # (system setting, its value before)


def _later(seconds: int) -> datetime:
    return datetime.now(timezone.utc) + timedelta(seconds=seconds)


def moves_a_prompt_route(category: Optional[str], key: Optional[str]) -> bool:
    """Is this system setting one that moves a stored prompt's model?"""
    return (category, key) in ROUTE_SETTINGS


def queue_check(trigger: str, *, delay_seconds: int = CHECK_DELAY_SECONDS) -> bool:
    """One check, queued on a session of its own and committed at once; never raises. False when it could not be
    queued (logged): the daily check catches the change."""
    try:
        enqueue_now(CHECK_KIND, {"trigger": trigger}, run_at=_later(delay_seconds))
    except Exception:
        logger.exception("[prompt-route] a check (%s) could not be queued; the daily check will run it", trigger)
        return False
    return True


def queue_check_after_settings_write(changed: Changed) -> bool:
    """After a settings write: one check when a written setting in ``ROUTE_SETTINGS`` changed value; never raises,
    so the write it follows always stands."""
    try:
        moved = any(moves_a_prompt_route(setting.category, setting.key) and (old or "") != (setting.value or "")
                    for setting, old in changed)
    except Exception:
        logger.exception("[prompt-route] the settings written could not be read; the daily check will run")
        return False
    return queue_check(TRIGGER_SETTINGS) if moved else False


# ------------------------------------------------------------------ the check


def verdict_payload(change: Any, run_id: UUID, poll: int) -> Dict[str, Any]:
    """What the verdict needs that the run does not hold: the prompt, the old route and its failures."""
    return {"run_id": str(run_id), "prompt_id": str(change.prompt_id), "slug": change.slug,
            "display_name": change.display_name, "old": change.old.as_dict(), "old_failed": int(change.old_failed),
            "poll": poll}


def _queue_verdict(db: Any, run: Any, *, change: Any, workspace_id: str) -> None:
    """The re-test's first look, in the transaction that starts it."""
    enqueue(db, VERDICT_KIND, verdict_payload(change, run.id, 1), workspace_id=workspace_id, key=f"{run.id}:1",
            run_at=_later(VERDICT_POLL_SECONDS))


def _retest(db: Any, change: Any, workspace_id: str) -> bool:
    """A re-test of one changed prompt; one that cannot start is logged and the others still start."""
    from core.services.prompt_route_check import start_retest

    queue_verdict = functools.partial(_queue_verdict, change=change, workspace_id=workspace_id)
    try:
        return start_retest(db, change, workspace_id, queue_verdict) is not None
    except Exception:
        db.rollback()
        logger.exception("[prompt-route] %s: its re-test could not be started", change.slug)
        return False


def run_check(db: Any, trigger: Optional[str] = None) -> Dict[str, int]:
    """The check, then a re-test of every prompt whose route moved, booked in the install's default workspace."""
    from core.auth.session_audit import audit_workspace
    from core.services.prompt_route_check import route_changes

    workspace_id = audit_workspace()
    if workspace_id is None:
        logger.warning("[prompt-route] no default workspace (DEFAULT_WORKSPACE_ID) to book a re-test in; "
                       "check (%s) skipped", trigger)
        return {"changed": 0, "started": 0}
    changes = route_changes(db, workspace_id)
    started = sum(1 for change in changes if _retest(db, change, workspace_id))
    logger.info("[prompt-route] check (%s): %d prompt(s) on a new model, %d re-test(s) started",
                trigger, len(changes), started)
    return {"changed": len(changes), "started": started}


@job_handler(CHECK_KIND, concurrency=1, workspace_concurrency=1)
async def run_check_job(job: Any) -> None:
    """One check, off the event loop."""
    from core.jobs.worker import on_own_session

    payload = job.payload if isinstance(job.payload, dict) else {}
    await asyncio.to_thread(on_own_session, run_check, payload.get("trigger"))


# ------------------------------------------------------------------ the verdict


def verdict_of(payload: Mapping[str, Any], run: Any) -> Any:
    """The finished re-test as the ticket reads it."""
    from core.services.prompt_retest_ticket import Verdict, failed_cases
    from core.services.prompt_route_check import route_key, run_route

    old = payload.get("old") if isinstance(payload.get("old"), Mapping) else {}
    return Verdict(
        prompt_id=UUID(str(payload["prompt_id"])), slug=str(payload["slug"]),
        display_name=str(payload.get("display_name") or payload["slug"]), run_id=run.id, run_state=run.state,
        run_error=run.error, cases_run=int(run.cases_run or 0),
        old=route_key(old.get("service"), old.get("provider"), old.get("model")), new=run_route(run),
        old_failed=int(payload.get("old_failed") or 0), new_failed=int(run.draft_failed or 0),
        failed=failed_cases(run.results or []),
    )


def _look_again(db: Any, payload: Mapping[str, Any], workspace_id: str) -> None:
    poll = int(payload.get("poll") or 1)
    if poll >= VERDICT_POLLS:
        logger.warning("[prompt-route] re-test %s has not finished after %d looks; no ticket", payload["run_id"], poll)
        return
    enqueue(db, VERDICT_KIND, {**payload, "poll": poll + 1}, workspace_id=workspace_id,
            key=f"{payload['run_id']}:{poll + 1}", run_at=_later(VERDICT_POLL_SECONDS))
    db.commit()


def settle_verdict(db: Any, payload: Mapping[str, Any], workspace_id: str) -> Optional[int]:
    """The ticket for a finished re-test when it needs one (its id), or None. A re-test still queued or running
    is looked at again; on the last look, a run a restart stopped is closed first, and so reported."""
    from core.models.system_prompts import RUN_QUEUED, RUN_RUNNING, SystemPromptTestRun
    from core.services.prompt_retest_ticket import file_ticket
    from core.services.prompt_run_reads import close_stopped_runs

    if int(payload.get("poll") or 1) >= VERDICT_POLLS:
        close_stopped_runs(db, UUID(str(payload["prompt_id"])))
    run = db.get(SystemPromptTestRun, UUID(str(payload["run_id"])))
    if run is None:
        logger.info("[prompt-route] re-test %s no longer exists; no ticket", payload["run_id"])
        return None
    if run.state in (RUN_QUEUED, RUN_RUNNING):
        _look_again(db, payload, workspace_id)
        return None
    return file_ticket(db, workspace_id, verdict_of(payload, run))


@job_handler(VERDICT_KIND, concurrency=1, workspace_concurrency=1)
async def run_verdict_job(job: Any) -> None:
    """One look at a re-test, by its payload; a payload naming no run, or a job with no workspace, does nothing."""
    from core.jobs.worker import on_own_session

    payload = job.payload if isinstance(job.payload, dict) else {}
    if not payload.get("run_id") or not payload.get("prompt_id") or not job.workspace_id:
        logger.warning("[prompt-route] verdict job %s names no re-test", getattr(job, "id", None))
        return
    await asyncio.to_thread(on_own_session, settle_verdict, payload, str(job.workspace_id))


# ------------------------------------------------------------------ the daily and boot checks


class PromptRouteScheduler:
    """Declares the daily check on the shared scheduler and queues one at boot."""

    async def start(self, scheduler: Any) -> None:
        """The daily platform schedule (PRD-276 Wave 2c's pattern), then the boot check."""
        from apscheduler.triggers.cron import CronTrigger

        from core.jobs.schedules import PLATFORM, schedule

        schedule(scheduler, CHECK_KIND, PLATFORM,
                 CronTrigger(hour=DAILY_CHECK_HOUR_UTC, minute=0, timezone=timezone.utc),
                 payload={"trigger": TRIGGER_DAILY})
        await asyncio.to_thread(queue_check, TRIGGER_BOOT, delay_seconds=BOOT_DELAY_SECONDS)
        logger.info("[prompt-route] daily check at %02d:00 UTC; boot check queued", DAILY_CHECK_HOUR_UTC)


_instance: Optional[PromptRouteScheduler] = None


def get_prompt_route_scheduler() -> PromptRouteScheduler:
    global _instance
    if _instance is None:
        _instance = PromptRouteScheduler()
    return _instance


__all__ = [
    "BOOT_DELAY_SECONDS", "CHECK_DELAY_SECONDS", "CHECK_KIND", "DAILY_CHECK_HOUR_UTC", "PromptRouteScheduler",
    "ROUTE_SETTINGS", "TRIGGER_BOOT", "TRIGGER_DAILY", "TRIGGER_RESTAMP", "TRIGGER_SETTINGS", "VERDICT_KIND",
    "VERDICT_POLLS", "VERDICT_POLL_SECONDS", "get_prompt_route_scheduler", "moves_a_prompt_route", "queue_check",
    "queue_check_after_settings_write", "run_check", "run_check_job", "run_verdict_job", "settle_verdict",
    "verdict_of", "verdict_payload",
]
