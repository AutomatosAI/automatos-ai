"""Boot-time orphaned-run reaper (PRD-142 Wave 1 · WS-C · W1-S6).

On restart, an in-flight row whose background ``asyncio`` executor died with the
old process is stranded forever — nothing remains to move it to a terminal
state. ``reap_orphaned_runs`` runs once per deploy (under the boot leader lock)
and sweeps the three durable-launch surfaces:

  - **board task** stuck ``in_progress`` → ``failed`` with the reason, through
    the one completion writer (``finalize_board_task_run``): the owner is told
    (task_failed) and the report written, as for any failed run (F175's rule);
  - **wizard profile** stuck ``scraping``/``scanning`` → ``failed`` +
    ``quality_findings`` (the wizard's own failure convention);
  - **workflow execution** stuck ``pending``/``running`` → ``failed`` +
    ``error_message`` + ``completed_at``;
  - **social post** stuck ``rendering`` (PRD-251 S1.1c) → ``failed``, the reason
    in its ``review_log`` (the post lifecycle's own render failure), so it can
    be edited and rendered again;
  - **render reservation** (P251W1-RVW-3): the seconds a render held against its
    workspace's render quota, which a render that died with the old process
    never gave back → deleted once its render's deadline has passed.

A row is reaped only once it has been in-flight longer than
``BOOT_REAPER_STALE_MINUTES`` — long enough that no legitimately running job
(the wizard scrape, ~10–20 min, is the slowest) could still own it. A Playbook run
can last longer: it says when it last made progress, and that counts instead of its
start (``_lost_playbook_runs``). Staleness is filtered in Python: the row volume is
tiny pre-launch and the cutoff logic stays unit-testable. Each surface's rows are
committed before the next surface runs, so one that fails undoes only its own. Each
reaped surface fires ``record_error(subsystem=<surface>, operation="boot_reap")`` so
the sweep surfaces on the ERRORS-by-subsystem dashboard tile (the WS-A sink).

A render lost to a restart inside that window is not stale at that boot:
``end_lost_renders`` is the same rule for posts alone, run by the leader's reconcile
tick (``schedule_jobs.reconcile``) while the app is up.

Missions are deliberately EXCLUDED: ``OrchestrationRun`` rows are owned by the
coordinator's reconcile loop, which already resumes/cleans RUNNING runs. Reaping
them here would race that state machine.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, FrozenSet, List, Optional, Union

from config import config
from core.boot.stuck_documents import reap_stuck_documents
from core.models.business_profiles import BusinessProfile
from core.models.core import BoardTask, RecipeExecution, WorkflowExecution
from core.utils.exception_telemetry import record_error

logger = logging.getLogger(__name__)

_ORPHAN_REASON = "orphaned_on_restart"
# A Playbook step a session works on is a ticket of its own, "recipe:<execution_id>:<step>",
# and the run waits for it while it has one of these statuses.
STEP_TICKET_PREFIX = "recipe:"
STEP_TICKET_OPEN = ("assigned", "in_progress", "blocked")
# PRD-251 US-301: a social post's channel still uploading when its publish was lost.
# Boot waits on each orphan's close: its task_failed notice can reach Telegram or
# Slack. The status is committed before the notice, so a slow channel only cuts
# the notice short (review MEDIUM on adc84365e). The bound cuts awaits, not the
# row lock the close takes first; nothing else holds an orphan's row at boot (the
# old process is gone and the dispatcher starts after the reaper).
ORPHAN_CLOSE_SECONDS = 15


class OrphanedRunError(RuntimeError):
    """Synthetic error recorded when the reaper marks an orphaned run terminal.

    The reaper is proactive (it isn't catching a live exception), but
    ``record_error`` takes an ``Exception`` — this gives the ``error_events`` row
    a meaningful ``error_type`` instead of a generic ``RuntimeError``.
    """


def _coerce_aware(ts: datetime) -> datetime:
    """Treat a tz-naive timestamp as UTC so it compares against an aware cutoff.

    ``WorkflowExecution.started_at`` is tz-NAIVE; ``BoardTask`` and
    ``BusinessProfile`` timestamps are tz-AWARE. Normalising to aware-UTC lets a
    single cutoff serve all three surfaces.
    """
    return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts


def _is_stale(ts: Optional[datetime], cutoff: datetime) -> bool:
    """True iff ``ts`` is older than ``cutoff``.

    A ``None`` timestamp can't be proven stale, so it is left alone — a later
    deploy will catch the row once it carries a real timestamp.
    """
    if ts is None:
        return False
    return _coerce_aware(ts) < cutoff


def _lease_is_live(lease_until: Optional[datetime], now: datetime) -> bool:
    """True while the ticket's claim is leased: its executor is alive and renewing it, so it
    is no orphan of this restart. A CLI host's session renews the lease with every events
    batch (PRD-161); an expired lease is the dispatcher's sweeper's to requeue."""
    return lease_until is not None and _coerce_aware(lease_until) > now


async def _reap_board_tasks(db, cutoff: datetime, now: datetime) -> int:
    """An orphaned ticket is a failed run (F175's rule, night 6 #1078/#1091 closed
    'done'): the one completion writer closes it 'failed' with the reason, tells
    the owner and writes its report. A ticket no longer in progress is left alone,
    and so is one whose lease is live (5 Nov: a uvicorn worker that respawned ran this
    sweep and failed two morning tickets whose Claude sessions were still running)."""
    from api.board_tasks import finalize_board_task_run

    rows = db.query(BoardTask).filter(BoardTask.status == "in_progress").all()
    stale = [(r.id, str(r.workspace_id), r.assigned_agent_id)
             for r in rows
             if _is_stale(r.started_at or r.updated_at, cutoff) and not _lease_is_live(r.lease_until, now)]
    closed = []
    for task_id, workspace_id, agent_id in stale:
        try:
            if await asyncio.wait_for(finalize_board_task_run(
                db, task_id=task_id, workspace_id=workspace_id, agent_id=agent_id,
                exec_result={"status": "error", "error": f"{_ORPHAN_REASON}: executor lost on restart"},
            ), timeout=ORPHAN_CLOSE_SECONDS):
                closed.append(task_id)
        except Exception:  # noqa: BLE001 — one ticket never stops the rest of the sweep
            db.rollback()
            logger.exception("Boot reaper: closing orphaned board task %s did not finish", task_id)
            if db.query(BoardTask.status).filter(BoardTask.id == task_id).scalar() == "failed":
                closed.append(task_id)  # closed; only its notice or report was cut short
    if closed:
        record_error(
            subsystem="board",
            operation="boot_reap",
            error=OrphanedRunError(f"reaped {len(closed)} orphaned board task(s)"),
            extra={"reaped_ids": closed, "reason": _ORPHAN_REASON},
        )
    return len(closed)


def _reap_business_profiles(db, cutoff: datetime, now: datetime) -> int:
    rows = (
        db.query(BusinessProfile)
        .filter(BusinessProfile.status.in_(["scraping", "scanning"]))
        .all()
    )
    # updated_at is bumped on each status transition, so it marks when the row
    # entered the in-flight state.
    stale = [r for r in rows if _is_stale(r.updated_at, cutoff)]
    for r in stale:
        r.status = "failed"  # wizard's own failure convention
        findings = dict(r.quality_findings or {})
        errors = list(findings.get("errors") or [])
        errors.append(f"{_ORPHAN_REASON}: scrape executor lost on restart")
        findings["errors"] = errors
        r.quality_findings = findings
    if stale:
        record_error(
            subsystem="wizard",
            operation="boot_reap",
            error=OrphanedRunError(f"reaped {len(stale)} orphaned wizard profile(s)"),
            extra={"reaped_ids": [str(r.id) for r in stale], "reason": _ORPHAN_REASON},
        )
    return len(stale)


def _reap_workflow_executions(db, cutoff: datetime, now: datetime) -> int:
    rows = (
        db.query(WorkflowExecution)
        .filter(WorkflowExecution.status.in_(["pending", "running"]))
        .all()
    )
    stale = [r for r in rows if _is_stale(r.started_at, cutoff)]
    # completed_at is a tz-NAIVE column here, unlike the aware board column.
    naive_now = now.replace(tzinfo=None) if now.tzinfo is not None else now
    for r in stale:
        r.status = "failed"
        r.error_message = f"{_ORPHAN_REASON}: executor lost on restart"
        r.completed_at = naive_now
    if stale:
        record_error(
            subsystem="workflow",
            operation="boot_reap",
            error=OrphanedRunError(
                f"reaped {len(stale)} orphaned workflow execution(s)"
            ),
            extra={"reaped_ids": [r.id for r in stale], "reason": _ORPHAN_REASON},
        )
    return len(stale)


def _last_progress(run: Any) -> Optional[datetime]:
    """When the run last showed it was alive: its latest progress stamp
    (``execution_metadata.last_progress_at``, naive UTC like ``started_at``), else its start."""
    stamped = (run.execution_metadata or {}).get("last_progress_at")
    if run.started_at is None or not stamped:
        return run.started_at
    try:
        progress = datetime.fromisoformat(stamped)
    except (TypeError, ValueError):
        logger.warning("Boot reaper: playbook run %s has an unreadable progress time", run.execution_id)
        return run.started_at
    return max(_coerce_aware(run.started_at), _coerce_aware(progress))


def _runs_with_an_open_step(db) -> FrozenSet[str]:
    """The execution ids of the runs one of whose steps still has an open ticket."""
    tickets = db.query(BoardTask.source_id).filter(
        BoardTask.source_type == "recipe",
        BoardTask.source_id.like(f"{STEP_TICKET_PREFIX}%"),
        BoardTask.status.in_(STEP_TICKET_OPEN),
    ).all()
    return frozenset(source_id.removeprefix(STEP_TICKET_PREFIX).rpartition(":")[0] for (source_id,) in tickets)


def _lost_playbook_runs(db, runs: List[Any], cutoff: datetime) -> List[Any]:
    """The runs with no progress since ``cutoff`` and no step a session still works on: the rule
    ``services/task_reconciler.py`` calls a run stalled by. Another worker, or a session on its
    own host, can be running one that started long before this boot."""
    quiet = [run for run in runs if _is_stale(_last_progress(run), cutoff)]
    if not quiet:
        return []
    working = _runs_with_an_open_step(db)
    return [run for run in quiet if run.execution_id not in working]


def _reap_recipe_executions(db, cutoff: datetime, now: datetime) -> int:
    """Sweep stuck ``RecipeExecution`` rows (the Playbook execution log) —
    PRD-142 Wave 3 W3-S12.

    Mirrors the workflow surface: ``pending``/``running`` with no sign of life for
    the staleness window (``_lost_playbook_runs``) is an orphan (process crashed
    mid-execution), and the row would otherwise stay ``running`` forever.
    ``RecipeExecution.started_at`` is tz-NAIVE (column default ``func.now()``) and ``completed_at`` is also
    tz-NAIVE — same naive_now handling as the workflow surface keeps the
    timestamp comparable to existing rows.

    The subsystem tag ``"playbook"`` (not ``"recipe"``) matches the
    canonical noun (CLAUDE.md §10 / GUARDRAILS C1) so the WS-A
    ERRORS-by-subsystem tile groups under the right name.
    """
    rows = (
        db.query(RecipeExecution)
        .filter(RecipeExecution.status.in_(["pending", "running"]))
        .all()
    )
    # Defensive Python-side status guard — belt-and-braces on top of the SQL
    # filter so a future refactor that drops the IN clause can NOT silently
    # re-mark an already-terminal row (§H DoD #6 — no double-writes to a
    # row whose status is the final word).
    in_flight = [r for r in rows if r.status in ("pending", "running")]
    stale = _lost_playbook_runs(db, in_flight, cutoff)
    naive_now = now.replace(tzinfo=None) if now.tzinfo is not None else now
    for r in stale:
        r.status = "failed"
        r.error_message = f"{_ORPHAN_REASON}: playbook executor lost on restart"
        r.completed_at = naive_now
    if stale:
        record_error(
            subsystem="playbook",
            operation="boot_reap",
            error=OrphanedRunError(
                f"reaped {len(stale)} orphaned playbook execution(s)"
            ),
            extra={
                "reaped_execution_ids": [r.execution_id for r in stale],
                "reason": _ORPHAN_REASON,
            },
        )
    return len(stale)


def _fail_lost_render(post: Any) -> None:
    """rendering → failed, saying why, through the post lifecycle."""
    from modules.socials import service as socials

    socials.fail_render(
        post,
        _ORPHAN_REASON,
        "The render was lost when the server restarted. Render again.",
        report={"code": _ORPHAN_REASON},
    )


def _record_lost_renders(post_ids: List[str]) -> None:
    record_error(
        subsystem="socials",
        operation="boot_reap",
        error=OrphanedRunError(f"reaped {len(post_ids)} orphaned social render(s)"),
        extra={"reaped_ids": post_ids, "reason": _ORPHAN_REASON},
    )


def _stale_renders(db, cutoff: datetime) -> List[Any]:
    """The posts rendering since before ``cutoff``."""
    from core.models.socials import SocialPost
    from modules.socials import service as socials

    rows = db.query(SocialPost).filter(SocialPost.status == socials.RENDERING).all()
    return [r for r in rows if r.status == socials.RENDERING and _is_stale(r.updated_at, cutoff)]


def _reap_social_renders(db, cutoff: datetime, now: datetime) -> int:
    """Sweep ``social_posts`` stuck in ``rendering`` — PRD-251 S1.1c.

    The render runs as a background task of the process that started it; a
    restart kills it and nothing else ends the render. ``updated_at`` is bumped
    when the post enters ``rendering``, and a live render never outlasts
    ``SOCIALS_RENDER_MAX_WAIT_SECONDS``, which stays under the stale cutoff, so
    a reaped post has no task left to finish it. The failure goes through the
    post lifecycle (``fail_render``), which writes the reason to ``review_log``.
    What the render's footage and voice spent stays in ``llm_usage``: each was
    booked before its toolkit was called (P251W1-RVW-5), and the provider may
    still bill a job the dead process submitted.
    """
    stale = _stale_renders(db, cutoff)
    for post in stale:
        _fail_lost_render(post)
    if stale:
        _record_lost_renders([str(r.id) for r in stale])
    return len(stale)


def end_lost_renders(db, now: datetime) -> int:
    """End each post whose render is past the stale cutoff, while the app is up.

    A restart inside the cutoff leaves a rendering post that boot's own sweep is too early for,
    and it would wait for the next restart. A compare-and-set per post, so a write that lands
    first wins (``schedule_jobs.end_lost_publishes`` does the same for a publish). How many it ended.
    """
    from core.models.socials import SocialPost
    from modules.socials import service as socials

    if not config.BOOT_REAPER_ENABLED:
        return 0
    cutoff = now - timedelta(minutes=config.BOOT_REAPER_STALE_MINUTES)
    post_ids = [post.id for post in _stale_renders(db, cutoff)]
    ended: List[str] = []
    for post_id in post_ids:
        post = db.get(SocialPost, post_id)
        if post is None or post.status != socials.RENDERING:
            continue
        content_hash = post.content_hash
        _fail_lost_render(post)
        if not socials.claim_unchanged(db, post, status=socials.RENDERING, content_hash=content_hash):
            db.rollback()
            continue
        db.commit()
        ended.append(str(post_id))
        logger.warning("[Socials] post %s was still rendering with no render left: it ended failed", post_id)
    if ended:
        _record_lost_renders(ended)
    return len(ended)


async def _tell_publish_outcomes(ended) -> None:
    """Tell each workspace how its lost publish ended (US-301), each notice bounded."""
    from modules.socials import notify

    for workspace_id, post_id, title, status in ended:
        try:
            await asyncio.wait_for(
                notify.dispatch_publish_outcome(workspace_id, post_id, title, status), timeout=ORPHAN_CLOSE_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning("Boot reaper: the publish notice of post %s timed out", post_id)


async def _reap_social_publishes(db, cutoff: datetime, now: datetime) -> int:
    """End ``social_posts`` stuck in ``publishing`` — PRD-251 US-301.

    The publish runs as a background task of the process that started it, and lives
    at most ``SOCIALS_PUBLISH_RUN_MAX_SECONDS`` (under the stale cutoff), so a
    publishing post older than the cutoff has no task left to finish it. A target it
    left uploading fails, saying the platform may have taken it; a published target
    keeps its receipt; the post ends by its targets (published, partially published
    or failed) through the lifecycle, which logs it in ``review_log``
    (``publish_records.end_lost``). One lost to a restart inside the cutoff is ended
    by the leader's reconcile tick (``schedule_jobs.end_lost_publishes``).

    The workspace is told how each ended, as a run's own end tells it: the ends are
    committed here first (a notice never announces an end that is not written), then
    each notice gets ``ORPHAN_CLOSE_SECONDS`` at most.
    """
    from core.models.socials import SocialPost
    from modules.socials import service as socials
    from modules.socials.publish_records import end_lost

    rows = db.query(SocialPost).filter(SocialPost.status == socials.PUBLISHING).all()
    stale = [r for r in rows if r.status == socials.PUBLISHING and _is_stale(r.updated_at, cutoff)]
    ended = [(r.workspace_id, r.id, r.title or "", end_lost(r, _ORPHAN_REASON)) for r in stale]
    if ended:
        db.commit()
        record_error(
            subsystem="socials",
            operation="boot_reap",
            error=OrphanedRunError(f"reaped {len(ended)} orphaned social publish(es)"),
            extra={"reaped_ids": [str(post_id) for _, post_id, _, _ in ended], "reason": _ORPHAN_REASON},
        )
        await _tell_publish_outcomes(ended)
    return len(ended)


def _reap_render_reservations(db, cutoff: datetime, now: datetime) -> int:
    """Release render-quota reservations whose render is gone — P251W1-RVW-3.

    A render holds its seconds against the workspace's quota until it ends
    (``core/media_render_quota.py``); one that died with the old process never
    gave them back. Past its render's deadline a reservation no longer counts,
    and here it is deleted, whichever path rendered it (a Socials post, or
    ``generate_document``). A post reaped above is always past it: its render's
    wait and the reservation's grace stay under the stale cutoff.
    """
    from core.media_render_quota import release_expired_reservations

    released = release_expired_reservations(db, now)
    if released:
        record_error(
            subsystem="media_render",
            operation="boot_reap",
            error=OrphanedRunError(f"released {released} orphaned render reservation(s)"),
            extra={"reason": _ORPHAN_REASON},
        )
    return released


async def _run_surface(
    db,
    cutoff: datetime,
    now: datetime,
    subsystem: str,
    fn: Callable[[object, datetime, datetime], Union[int, Awaitable[int]]],
) -> int:
    """Run one surface reaper in isolation and commit what it reaped — a failure is
    recorded, not raised.

    One broken surface must not stop the others from being swept, and its rollback
    must not take back what an earlier one did.
    """
    try:
        swept = fn(db, cutoff, now)
        reaped = await swept if inspect.isawaitable(swept) else swept
        if reaped:
            db.commit()
        return reaped
    except Exception as exc:  # noqa: BLE001 — surface isolation by design
        db.rollback()  # a failed statement would poison the session for the next surface
        logger.exception("Boot reaper: %s surface failed", subsystem)
        record_error(subsystem=subsystem, operation="boot_reap", error=exc)
        return 0


async def reap_orphaned_runs(db, *, now: Optional[datetime] = None) -> int:
    """Sweep orphaned in-flight rows across board / wizard / workflow surfaces.

    Returns the number of rows marked terminal. Each surface is committed on its own
    and never raises out of here, so one failure can't abort the rest or undo them.
    """
    if not config.BOOT_REAPER_ENABLED:
        logger.info("Boot reaper disabled (BOOT_REAPER_ENABLED=false) — skipping")
        return 0

    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(minutes=config.BOOT_REAPER_STALE_MINUTES)

    reaped = 0
    reaped += await _run_surface(db, cutoff, now, "board", _reap_board_tasks)
    reaped += await _run_surface(db, cutoff, now, "wizard", _reap_business_profiles)
    reaped += await _run_surface(db, cutoff, now, "workflow", _reap_workflow_executions)
    # PRD-142 Wave 3 · W3-S12: Playbook restart-durability — port the Mission
    # durability primitive (boot-time terminal-transition sweep) onto the
    # RecipeExecution log so an in-flight playbook cannot silently die when
    # the process restarts (§H DoD #3 + §A E1).
    reaped += await _run_surface(db, cutoff, now, "playbook", _reap_recipe_executions)
    # PRD-251 S1.1c: a post whose render task died with the old process.
    reaped += await _run_surface(db, cutoff, now, "socials", _reap_social_renders)
    # PRD-251 US-301: a post whose publish task died with the old process.
    reaped += await _run_surface(db, cutoff, now, "socials", _reap_social_publishes)
    # P251W1-RVW-3: the render minutes such a render still held against its quota.
    reaped += await _run_surface(db, cutoff, now, "media_render", _reap_render_reservations)
    reaped += await _run_surface(db, cutoff, now, "documents", reap_stuck_documents)

    if reaped:
        logger.warning("Boot reaper: marked %d orphaned run(s) terminal", reaped)

    return reaped
