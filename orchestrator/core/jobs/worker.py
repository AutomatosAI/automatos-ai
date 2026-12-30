"""The worker loop (PRD-276 §6.3): claim due jobs, run their handlers, renew leases, record outcomes.

PRD-161's dispatch loop, generalised to any registered kind. Each tick asks which kinds have a job
due, sweeps expired leases if there are any, then claims, for each due kind, as many jobs as the
kind's concurrency leaves room for in this process, and runs each as its own task. A running job's
lease is renewed every third of its length; a handler that raises is logged, recorded, and its job
goes back in the queue at the kind's next delay, or dead. A job that ended while the database did not answer
is marked done once it does. Database work runs off the event loop.
A stopped worker claims nothing more and gives its running jobs ``DRAIN_SECONDS`` to end; one that does
not is left to its lease, a failed attempt like any other: a job that was half done is never put back as new.
Wave 1a polls (``JOBS_POLL_SECONDS``); with no kind registered a tick does nothing at all.
"""
from __future__ import annotations

import asyncio
import functools
import logging
import os
import socket
import time
from collections import defaultdict
from typing import Any, Callable, Dict, Optional, Set, Tuple

from core.jobs import queue
from core.jobs.registry import JobKind, kind_of, registered

logger = logging.getLogger(__name__)

PRUNE_EVERY_TICKS = 1800  # about an hour at the default poll
RETRY_HANDLERS_EVERY_TICKS = 30  # about a minute: a handler module that failed to load is tried again
# The modules whose ``@job_handler``s define the kinds, imported when a worker starts so that every
# worker process can claim every kind, whichever role it has (PRD-276 §6.7: a worker service in
# Wave 4 has no scheduler and serves no route that would import them otherwise).
HANDLER_MODULES = (
    "services.run_callbacks",  # run_callback.deliver (Wave 1b), run_callback.sweep (Wave 2c)
    "services.destinations.delivery_jobs",  # widget_destination.deliver (Wave 1b)
    "services.credits.jobs",  # credits.meter, credits.overhead, credits.expiry (Wave 2b)
    "services.end_user_retention",  # end_users.retention_sweep (Wave 2c)
    "services.push.receipts",  # push.receipts (Wave 2c)
    "services.mobile.digest",  # mobile.digest (Wave 2c)
    "services.memory_jobs",  # the eight memory jobs (Wave 2c)
    "services.edge_builder_scheduler",  # graph.edge_builder (Wave 2c)
    "services.composio_sync_scheduler",  # composio.action_sync (Wave 2c)
    "services.model_catalog_scheduler",  # models.catalog_refresh (PRD-287 US-103)
    "jobs.promote_field_memory",  # memory.field_promotion (Wave 2c)
    "services.proactive.retention",  # proactive.runs_prune (Wave 2c)
    "services.workspace_move.jobs",  # workspace_move.export_sweep (Wave 2c)
    "services.product_purge",  # products.purge_closed (PRD-274 Wave 5c)
    "services.rooms.ask_jobs",  # room_ask.deliver (an ask delivered, its asker woken), room_ask.expire (PRD-289 W2)
    "services.rooms.approval_followup",  # room_approval.followup (post-approval agent wake-up, #1805)
    "services.prompt_route_jobs",  # prompt_route.check, prompt_route.verdict (PRD-294 US-301, US-302)
    "core.services.prompt_test_runner",  # prompt_test.run (a stored prompt's Test, PRD-294 US-203)
    "services.workspace_prompts.runner",  # workspace_prompt_test.run (a workspace's own prompt, PRD-307 §4.3)
    "services.prompt_drift",  # prompts.eval_drift_sweep, _check, _verdict (PRD-307 §4.3)
    "services.harness_prompt_jobs",  # harness_prompt.tick, .draft, .propose (HARNESS and stored prompts, PRD-294 §4.7)
    "core.credentials.rotation",  # credentials.reencrypt, credentials.key_report (PRD-281 / PRD-295 S0.2)
    "services.connector_signals",  # connectors.process_webhook (PRD-295 S2.4)
    "services.connector_poller",  # connectors.poll_reconcile (PRD-295 S2.4)
    "services.sandbox.reaper",  # sandbox.reap_expired (PRD-296 S2.1)
    "services.pdlc.cluster_job_reaper",  # pdlc.cluster_job_reap_expired (PRD-326 W2B)
    "services.slack_events",  # slack.event: a message to the shared Slack app (PRD-314)
    "services.slack_replies",  # slack.reply: a reply Slack did not take, sent again (PRD-314)
    "services.dashboards.feed_scheduler",  # dashboards.feeds (PRD-300 US-111)
)
MIN_POLL_SECONDS = 0.5  # a zero or negative JOBS_POLL_SECONDS would spin the loop
# A renewal, or the mark that a job is done, is tried again this soon when it failed: a pool that ran dry can take
# half a minute to say so, and a try a third of the lease later would come after the lease had run out.
RENEW_RETRY_SECONDS = 5.0
# How long a stopping process waits for its running jobs: short, because a container is killed some seconds after
# it was asked to stop (10 by default in Docker, 30 in docker-compose.yml), and open requests may take the first 5.
DRAIN_SECONDS = 4.0
STOP_MARGIN_SECONDS = 0.5  # for the tick that was under way when the stop came
WORKER_ROLE = "worker"


def on_own_session(work: Callable[..., Any], *args: Any) -> Any:
    """``work(db, *args)`` on a session of its own, always closed (threadpool)."""
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return work(db, *args)
    finally:
        db.close()


class JobWorker:
    """Runs the registered kinds' jobs in this process."""

    def __init__(self, worker_id: Optional[str] = None, missing_handlers: Tuple[str, ...] = ()) -> None:
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}"
        self._inflight: Dict[str, Set[asyncio.Task]] = defaultdict(set)
        self._ticks = 0
        self._stop: Optional[asyncio.Event] = None  # set by ``run``: a tick under way stops claiming too
        self.missing_handlers = tuple(missing_handlers)  # modules that failed to load, retried until they do

    def inflight(self) -> int:
        return sum(len(tasks) for tasks in self._inflight.values())

    async def tick(self) -> int:
        """One pass: sweep lapsed leases, then claim and start what fits. One read first says which kinds
        have anything to do, so an idle worker costs the database one question a tick, not a claim per
        kind. Answers how many jobs it started."""
        kinds = registered()
        if not kinds:
            return 0
        due, lapsed = await asyncio.to_thread(on_own_session, queue.waiting)
        if lapsed:
            await asyncio.to_thread(on_own_session, queue.sweep_expired)
            due, _ = await asyncio.to_thread(on_own_session, queue.waiting)  # a swept job may be due at once
        started = 0
        for kind in (k for k in kinds if k in due):
            if self._stopping():
                break
            spec = kind_of(kind)
            room = spec.concurrency - len(self._inflight[kind])
            jobs = await asyncio.to_thread(on_own_session, queue.claim, spec, self.worker_id, room) if room > 0 else []
            for job in jobs:
                task = asyncio.create_task(self._run(spec, job))
                self._inflight[kind].add(task)
                task.add_done_callback(self._inflight[kind].discard)
                started += 1
        return started

    def _stopping(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    async def _run(self, spec: JobKind, job: queue.Job) -> None:
        renewing = asyncio.create_task(self._keep_renewed(spec, job))
        try:
            await spec.handler(job)
        except Exception as exc:  # noqa: BLE001 — logged, recorded, and the attempt is failed below
            renewing.cancel()
            logger.exception("[jobs] %s %s failed on attempt %d", job.kind, job.id, job.attempts)
            await asyncio.to_thread(_record, job, exc)
            await asyncio.to_thread(on_own_session, queue.fail, job, f"{type(exc).__name__}: {exc}")
            return
        finally:
            renewing.cancel()  # however the handler stopped, cancelled included: its lease is no longer renewed
        if not await self._completed(spec, job):
            logger.info("[jobs] %s %s was finished by its handler or lost its claim", job.kind, job.id)

    async def _completed(self, spec: JobKind, job: queue.Job) -> bool:
        """Marks the job done; False when it was no longer this claim's. A failure is logged and tried again for as
        long as a lease lasts: a job left as running would be run a second time once its lease ran out."""
        until = time.monotonic() + spec.lease_seconds
        while True:
            try:
                return await asyncio.to_thread(on_own_session, queue.complete, job)
            except Exception:  # noqa: BLE001 — logged; tried again, and raised once the lease must have run out
                logger.exception("[jobs] could not mark %s %s done", job.kind, job.id)
                if time.monotonic() >= until:
                    raise
            await asyncio.sleep(RENEW_RETRY_SECONDS)

    async def _keep_renewed(self, spec: JobKind, job: queue.Job) -> None:
        """Renews the lease until cancelled, or until the claim is lost. A renewal that fails says nothing about
        the claim, so it is logged and tried again: giving up would let the lease run out under a running job,
        and another worker would run that job a second time."""
        every = max(1.0, spec.lease_seconds / 3)
        wait = every
        while True:
            await asyncio.sleep(wait)
            try:
                held = await asyncio.to_thread(on_own_session, queue.renew, job, spec.lease_seconds)
            except Exception:  # noqa: BLE001 — logged; the lease is renewed on the next try
                logger.exception("[jobs] could not renew the lease of %s %s; trying again", job.kind, job.id)
                wait = min(every, RENEW_RETRY_SECONDS)
                continue
            wait = every
            if not held:
                logger.warning("[jobs] %s %s lost its claim; its handler's fenced writes will refuse", job.kind, job.id)
                return

    async def run(self, stop: asyncio.Event, poll_seconds: float, retention_days: int) -> None:
        """Ticks until ``stop`` is set, waiting at least ``MIN_POLL_SECONDS`` between ticks; prunes
        finished jobs about once an hour. Then waits for the jobs it is running (``_drain``)."""
        self._stop = stop
        poll_seconds = max(MIN_POLL_SECONDS, poll_seconds)
        logger.info("[jobs] worker %s started", self.worker_id)
        while not stop.is_set():
            try:
                await self.tick()
                self._ticks += 1
                if self._ticks % PRUNE_EVERY_TICKS == 0:
                    await asyncio.to_thread(on_own_session, queue.prune, retention_days)
                if self.missing_handlers and self._ticks % RETRY_HANDLERS_EVERY_TICKS == 0:
                    self.missing_handlers = load_handlers(self.missing_handlers)
            except Exception:  # noqa: BLE001 — logged; the next tick tries again
                logger.exception("[jobs] worker tick failed")
            try:
                await asyncio.wait_for(stop.wait(), timeout=poll_seconds)
            except asyncio.TimeoutError:
                continue
        await self._drain(DRAIN_SECONDS)

    async def _drain(self, seconds: float) -> None:
        """Waits up to ``seconds`` for the running jobs to end and be recorded."""
        running = {task for tasks in self._inflight.values() for task in tasks}
        if not running:
            return
        logger.info("[jobs] worker %s is stopping; waiting for %d running job(s)", self.worker_id, len(running))
        _, unfinished = await asyncio.wait(running, timeout=seconds)
        if unfinished:
            logger.warning("[jobs] worker %s stopped with %d job(s) unfinished; their leases run out and the queue "
                           "counts a failed attempt", self.worker_id, len(unfinished))


def _record(job: queue.Job, exc: Exception) -> None:
    try:
        from core.utils.exception_telemetry import record_error

        record_error(subsystem="jobs", operation=job.kind, error=exc, workspace_id=job.workspace_id)
    except Exception:  # noqa: BLE001 — telemetry never stops the retry
        logger.warning("[jobs] could not record the failure of %s", job.id, exc_info=True)


def load_handlers(modules: Tuple[str, ...] = HANDLER_MODULES) -> Tuple[str, ...]:
    """Imports ``modules``, so their kinds are registered here; answers those that failed. Each failure
    is logged; the worker runs the rest and tries the failed ones again (``RETRY_HANDLERS_EVERY_TICKS``)."""
    import importlib

    failed = []
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception:  # noqa: BLE001 — logged; retried, and its kinds stay queued until it loads
            logger.exception("[jobs] could not load the job handlers in %s; retrying", module)
            failed.append(module)
    if modules != HANDLER_MODULES and not failed:
        logger.info("[jobs] job handlers loaded at last: %s", ", ".join(modules))
    return tuple(failed)


def roles() -> Set[str]:
    """This process's roles (``PROCESS_ROLES``, §6.1): all three by default."""
    from config import config

    return {r.strip() for r in str(config.PROCESS_ROLES).split(",") if r.strip()}


def also_starts_the_job_worker(start_board_dispatch: Callable[..., None]) -> Callable[..., None]:
    """Wraps ``main._start_board_dispatch``: after it, a process with the ``worker`` role starts the job
    worker the same way, once trust passed, unless ``JOBS_ENABLED`` is off."""

    @functools.wraps(start_board_dispatch)
    def started(app_instance: Any, trust_passed: bool) -> None:
        start_board_dispatch(app_instance, trust_passed)
        from config import config

        if not (trust_passed and config.JOBS_ENABLED and WORKER_ROLE in roles()):
            return
        missing = load_handlers()
        app_instance.state.job_worker_stop = asyncio.Event()
        app_instance.state.job_worker_task = asyncio.create_task(JobWorker(missing_handlers=missing).run(
            app_instance.state.job_worker_stop, float(config.JOBS_POLL_SECONDS), int(config.JOBS_RETENTION_DAYS)))
        from core.jobs.metrics import observe_queue

        observe_queue()  # §10-7: queue depth and wait, from the worker role only
        logger.info("Job worker started (PRD-276)")

    return started


async def stop_job_worker(app_instance: Any) -> None:
    """The process is shutting down: the worker claims no more jobs, and its running ones get ``DRAIN_SECONDS``
    to end. Bounded, and it never raises the worker's own failure, so the rest of the shutdown always runs."""
    task = getattr(app_instance.state, "job_worker_task", None)
    if task is None:
        return
    app_instance.state.job_worker_stop.set()
    done, _ = await asyncio.wait({task}, timeout=DRAIN_SECONDS + STOP_MARGIN_SECONDS)
    if not done:
        logger.warning("Job worker did not stop in time; its jobs are left to their leases")
    elif not task.cancelled() and task.exception() is not None:
        logger.error("Job worker had failed before the shutdown", exc_info=task.exception())
    else:
        logger.info("Job worker stopped")
