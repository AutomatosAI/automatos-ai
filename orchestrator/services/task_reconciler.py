"""
TaskReconciler — Stall Detection + Auto-Retry
==============================================
Symphony-inspired tick loop that runs every TASK_RECONCILE_INTERVAL_SECONDS
on the UnifiedScheduler.

Each tick:
1. Detects running executions that exceeded TASK_STALL_TIMEOUT_SECONDS
2. Detects pending executions stuck longer than TASK_PENDING_TIMEOUT_SECONDS
3. Marks stalled executions as failed
4. Retries eligible executions with exponential backoff

A run's task stamps it (execution_metadata.last_progress_at) for as long as it lives, while it
waits for its turn too (api/recipe_run_state): only a run whose worker is gone stops being
stamped, and only such a run is failed and started again.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from apscheduler.schedulers.asyncio import AsyncIOScheduler

logger = logging.getLogger(__name__)


ORPHANED_BOARD_SQL = """
    SELECT bt.id, bt.source_type, bt.source_id, bt.started_at, bt.workspace_id, bt.assigned_agent_id
    FROM board_tasks bt
    WHERE bt.status = 'in_progress'
      AND bt.started_at < :cutoff
      AND (bt.lease_until IS NULL OR bt.lease_until < :now)
      AND (
          bt.source_type IN ('user', 'room')
          OR (bt.source_type = 'recipe' AND EXISTS (
              SELECT 1 FROM recipe_executions re
              WHERE re.execution_id = bt.source_id
                AND re.status IN ('completed', 'failed', 'cancelled')
          ))
      )
"""


# The run is failed only as it was found: still in that status, and still without a sign of life.
# One that moved on in the meantime (started, stamped, cancelled, finished) is left alone.
FAIL_STALLED_SQL = """
    UPDATE recipe_executions
    SET status = 'failed',
        error_message = :error,
        completed_at = :now,
        execution_metadata = CAST(:meta AS jsonb)
    WHERE execution_id = :eid
      AND status = :found_as
      AND GREATEST(
            started_at,
            COALESCE((execution_metadata->>'last_progress_at')::timestamp, started_at)
          ) < :cutoff
"""


class TaskReconciler:

    def __init__(self):
        self._scheduler: Optional[AsyncIOScheduler] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self, scheduler: AsyncIOScheduler):
        """Register reconciliation tick on the shared scheduler."""
        from config import config as app_config

        self._scheduler = scheduler
        interval = app_config.TASK_RECONCILE_INTERVAL_SECONDS

        self._scheduler.add_job(
            self._tick,
            "interval",
            seconds=interval,
            id="task_reconciler_tick",
            replace_existing=True,
            max_instances=1,
        )
        logger.info(
            "[TaskReconciler] Started — tick every %ds, stall=%ds, pending=%ds, max_retries=%d",
            interval,
            app_config.TASK_STALL_TIMEOUT_SECONDS,
            app_config.TASK_PENDING_TIMEOUT_SECONDS,
            app_config.TASK_MAX_RETRIES,
        )

    async def stop(self):
        """Remove the tick job from the scheduler."""
        if self._scheduler and self._scheduler.get_job("task_reconciler_tick"):
            self._scheduler.remove_job("task_reconciler_tick")
            logger.info("[TaskReconciler] Stopped")

    # ------------------------------------------------------------------
    # Tick
    # ------------------------------------------------------------------

    async def _tick(self):
        """Single reconciliation pass — detect stalls, mark failed, retry."""
        from config import config as app_config
        from core.database.database import SessionLocal
        from sqlalchemy import text

        db = SessionLocal()
        try:
            now = datetime.now(timezone.utc)
            self._note_waiting_missions(db, now, app_config.MISSION_WAIT_NOTE_AFTER_SECONDS)

            # 1. Stalled running executions
            stalled_running = db.execute(
                text("""
                    SELECT execution_id, recipe_id, workspace_id, input_data,
                           COALESCE(attempt_count, 1) AS attempt_count,
                           execution_metadata, started_at
                    FROM recipe_executions
                    WHERE status = 'running'
                      -- PRD-239 S3b: a run that keeps marking progress is not stalled —
                      -- a step legitimately runs for many minutes, and the run's task
                      -- stamps execution_metadata.last_progress_at while it waits.
                      AND GREATEST(
                            started_at,
                            COALESCE((execution_metadata->>'last_progress_at')::timestamp, started_at)
                          ) < :cutoff
                      -- F114 (run 4): nor is a run one of whose steps a session is
                      -- still working — the ticket is the progress.
                      AND NOT EXISTS (
                            SELECT 1 FROM board_tasks bt
                            WHERE bt.source_type = 'recipe'
                              AND bt.source_id LIKE 'recipe:' || recipe_executions.execution_id || ':%'
                              AND bt.status IN ('assigned', 'in_progress', 'blocked')
                          )
                """),
                {"cutoff": now - _timedelta_seconds(app_config.TASK_STALL_TIMEOUT_SECONDS)},
            ).fetchall()

            # 2. Stuck pending executions (never started)
            stuck_pending = db.execute(
                text("""
                    SELECT execution_id, recipe_id, workspace_id, input_data,
                           COALESCE(attempt_count, 1) AS attempt_count,
                           execution_metadata, started_at
                    FROM recipe_executions
                    WHERE status = 'pending'
                      -- A run that waits for its turn keeps stamping, and a retry is
                      -- stamped with the time it is due: neither is stuck.
                      AND GREATEST(
                            started_at,
                            COALESCE((execution_metadata->>'last_progress_at')::timestamp, started_at)
                          ) < :cutoff
                """),
                {"cutoff": now - _timedelta_seconds(app_config.TASK_PENDING_TIMEOUT_SECONDS)},
            ).fetchall()

            # 3. Orphaned board tasks — in_progress with no backing async task
            #    (standalone user tasks executed via fire-and-forget, or recipe
            #    tasks whose execution already finished/failed but bridge missed).
            #    PRD-234: a ticket with a LIVE lease is not orphaned — a CLI host
            #    renews the lease for every session it runs (heartbeat + events),
            #    and the board dispatcher's lease sweep already re-queues a run
            #    whose lease lapsed. Without this guard every Claude Code session
            #    longer than TASK_STALL_TIMEOUT_SECONDS was force-closed as done
            #    (tickets 79/80, 2026-09-03) and the host's real result refused.
            orphaned_board = db.execute(
                text(ORPHANED_BOARD_SQL),
                {"cutoff": now - _timedelta_seconds(app_config.TASK_STALL_TIMEOUT_SECONDS), "now": now},
            ).fetchall()

            total = len(stalled_running) + len(stuck_pending) + len(orphaned_board)
            if total == 0:
                return

            logger.warning(
                "[TaskReconciler] Found %d stalled (running=%d, pending=%d, orphan_board=%d)",
                total, len(stalled_running), len(stuck_pending), len(orphaned_board),
            )

            for row in stalled_running:
                await self._handle_stalled(row, db, reason="running", timeout=app_config.TASK_STALL_TIMEOUT_SECONDS)
                db.commit()  # each on its own: no run's row stays locked while the next things are awaited

            for row in stuck_pending:
                await self._handle_stalled(row, db, reason="pending", timeout=app_config.TASK_PENDING_TIMEOUT_SECONDS)
                db.commit()

            # F175 (night 6): an orphan used to close 'done', so #1094 read as delivered
            # with no result. It is a failed run: the one completion writer closes it
            # 'failed' with the reason, tells the owner (task_failed) and writes its
            # report, as for any failed run. A task no longer in progress is left alone.
            from api.board_tasks import finalize_board_task_run

            for row in orphaned_board:
                error_msg = (
                    f"Stalled: in_progress for >{app_config.TASK_STALL_TIMEOUT_SECONDS}s "
                    f"with no active execution (source={row.source_type})"
                )
                closed = await finalize_board_task_run(
                    db, task_id=row.id, workspace_id=str(row.workspace_id), agent_id=row.assigned_agent_id,
                    exec_result={"status": "error", "error": error_msg},
                )
                logger.warning("[TaskReconciler] Board task %d stalled, closed %s — %s",
                               row.id, closed or "by nobody (no longer in progress)", error_msg)

            db.commit()

        except Exception as e:
            logger.error("[TaskReconciler] Tick failed: %s", e, exc_info=True)
            db.rollback()
        finally:
            db.close()

    @staticmethod
    def _note_waiting_missions(db, now: datetime, wait_after_s: int) -> None:
        """F170 (B52/B62): a running mission whose steps sit queued behind another
        mission's Claude Code step says so, once per wait. This job keeps running
        while the coordinator tick is held by that step. Its own commit; a failure
        here never touches the reconciliation that follows."""
        try:
            from services.mission_wait import narrate_waits, note_waiting_missions

            noted = note_waiting_missions(db, now, wait_after_s)
            if noted:
                db.commit()
                narrate_waits(db, noted)
        except Exception:  # noqa: BLE001
            logger.warning("[TaskReconciler] could not note the missions waiting on a session", exc_info=True)
            db.rollback()

    # ------------------------------------------------------------------
    # Handle a single stalled execution
    # ------------------------------------------------------------------

    async def _handle_stalled(self, row, db, *, reason: str, timeout: int):
        """Mark execution as failed and optionally schedule a retry. A run that is no longer
        as it was found is left alone, and never retried: its own task is working it."""
        from config import config as app_config

        execution_id = row.execution_id
        attempt_count = row.attempt_count
        metadata = row.execution_metadata or {}
        max_retries = _get_max_retries(metadata, app_config.TASK_MAX_RETRIES)

        # F114 (run 4): a run whose session steps already ran keeps them — the
        # failure names each step ticket (their results are on the board) and
        # the run is not retried from step 1, which would run them again.
        step_tickets = _step_tickets(db, execution_id)
        error_msg = _stalled_error(timeout, reason, step_tickets)
        if step_tickets:
            metadata = {**metadata, "step_tickets": step_tickets}
        if not _mark_failed(db, execution_id, error_msg, metadata, found_as=reason, timeout=timeout):
            return

        # Check retry eligibility
        if step_tickets:
            logger.info(
                "[TaskReconciler] Execution %s not retried — %d of its steps already went to a session; "
                "a fresh run would repeat them", execution_id, len(step_tickets),
            )
            return
        if attempt_count >= max_retries:
            logger.info(
                "[TaskReconciler] Execution %s exhausted retries (%d/%d)",
                execution_id, attempt_count, max_retries,
            )
            return
        self._schedule_retry(db, row, metadata, attempt_count + 1, max_retries)

    def _schedule_retry(self, db, row, metadata: dict, next_attempt: int, max_retries: int) -> None:
        """Insert the retry's execution record and fire it after its backoff."""
        from sqlalchemy import text

        from api.recipe_run_state import progress_time

        execution_id, recipe_id, workspace_id = row.execution_id, row.recipe_id, row.workspace_id
        input_data = row.input_data or {}
        backoff_ms = self._calculate_backoff_ms(next_attempt)
        backoff_seconds = backoff_ms / 1000.0

        retry_execution_id = f"retry-{uuid4().hex[:12]}"
        retry_metadata = {
            **metadata,
            "retry_of": execution_id,
            "backoff_ms": backoff_ms,
            "attempt": next_attempt,
            # Not stuck before it is due: a long backoff outlasts TASK_PENDING_TIMEOUT_SECONDS.
            "last_progress_at": progress_time(after_seconds=backoff_seconds),
        }

        # Insert new execution record
        db.execute(
            text("""
                INSERT INTO recipe_executions
                    (execution_id, recipe_id, workspace_id, status, input_data,
                     triggered_by, execution_metadata, attempt_count, retry_of, started_at)
                VALUES
                    (:eid, :rid, :wid, 'pending', CAST(:input AS jsonb),
                     'auto_retry', CAST(:meta AS jsonb), :attempt, :retry_of, :now)
            """),
            {
                "eid": retry_execution_id,
                "rid": recipe_id,
                "wid": str(workspace_id),
                "input": _json_dumps(input_data),
                "meta": _json_dumps(retry_metadata),
                "attempt": next_attempt,
                "retry_of": execution_id,
                "now": datetime.now(timezone.utc),
            },
        )

        logger.info(
            "[TaskReconciler] Scheduling retry %s for recipe %d (attempt %d/%d, backoff %.1fs)",
            retry_execution_id, recipe_id, next_attempt, max_retries, backoff_seconds,
        )

        # Fire after backoff delay
        loop = asyncio.get_event_loop()
        loop.call_later(
            backoff_seconds,
            lambda: asyncio.ensure_future(
                self._launch_retry(retry_execution_id, recipe_id, workspace_id, input_data)
            ),
        )

    async def _launch_retry(
        self,
        execution_id: str,
        recipe_id: int,
        workspace_id,
        input_data: dict,
    ):
        """Actually fire the retried execution."""
        try:
            # PRD-142 W3-S12: retried playbooks launch via the engine seam.
            from services.playbook_engine import get_playbook_engine

            get_playbook_engine().launch(
                recipe_execution_id=execution_id,
                recipe_id=recipe_id,
                workspace_id=UUID(str(workspace_id)),
                input_data=input_data,
            )
            logger.info("[TaskReconciler] Launched retry execution %s", execution_id)
        except Exception as e:
            logger.error(
                "[TaskReconciler] Failed to launch retry %s: %s", execution_id, e, exc_info=True,
            )

    # ------------------------------------------------------------------
    # Backoff calculation
    # ------------------------------------------------------------------

    def _calculate_backoff_ms(self, attempt: int) -> int:
        """Exponential backoff: min(10_000 * 2^(attempt-1), MAX_RETRY_BACKOFF_MS)."""
        from config import config as app_config

        backoff = 10_000 * (2 ** (attempt - 1))
        return min(backoff, app_config.TASK_MAX_RETRY_BACKOFF_MS)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def get_status(self) -> dict:
        """Return reconciler status for health checks."""
        has_job = (
            self._scheduler is not None
            and self._scheduler.get_job("task_reconciler_tick") is not None
        )
        return {"active": has_job}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _stalled_error(timeout: int, reason: str, step_tickets: List[Dict[str, Any]]) -> str:
    """The failure a stalled run records. PRD-252 R4: its step tickets by number."""
    error_msg = f"Stalled: no progress for {timeout}s (status was '{reason}')"
    if not step_tickets:
        return error_msg
    named = ", ".join(f"{t.get('number') or 'ticket ' + str(t['id'])} step {t['step']} {t['status']}"
                      for t in step_tickets[:12])
    return (error_msg + " — nothing was driving the run any more. Its step tickets: " + named
            + "; their results are on the board.")


def _mark_failed(db, execution_id: str, error_msg: str, metadata: dict, *, found_as: str, timeout: int) -> bool:
    """Fail the stalled run, and its board ticket with it so it never stays in_progress. False,
    with nothing changed, when the run moved on since it was found."""
    from sqlalchemy import text

    now = datetime.now(timezone.utc)
    marked = db.execute(
        text(FAIL_STALLED_SQL),
        {"error": error_msg, "now": now, "eid": execution_id, "meta": _json_dumps(metadata),
         "found_as": found_as, "cutoff": now - _timedelta_seconds(timeout)},
    )
    if marked.rowcount == 0:
        logger.info("[TaskReconciler] Execution %s moved on since it was found: left alone", execution_id)
        return False
    logger.warning(
        "[TaskReconciler] Marked execution %s as failed — %s", execution_id, error_msg,
    )
    try:
        from services.board_task_bridge import complete_recipe_board_task
        complete_recipe_board_task(db, execution_id, success=False, error_message=error_msg)
    except Exception as bt_err:  # noqa: BLE001 — the run is failed either way
        logger.warning("[TaskReconciler] Board task sync failed for %s: %s", execution_id, bt_err)
    return True


def _step_tickets(db, execution_id: str) -> List[Dict[str, Any]]:
    """The session step tickets a playbook run filed (source 'recipe:<run>:<step>'),
    with their status — what a stalled run already has on the board."""
    from sqlalchemy import text

    from services.ticket_numbers import format_number

    try:
        rows = db.execute(
            text("SELECT id, status, source_id, workspace_seq FROM board_tasks WHERE source_type = 'recipe' "
                 "AND source_id LIKE :prefix ORDER BY id"),
            {"prefix": f"recipe:{execution_id}:%"},
        ).fetchall()
    except Exception:  # noqa: BLE001 — naming them must never stop the reconciler
        logger.warning("[TaskReconciler] step tickets of %s could not be read", execution_id, exc_info=True)
        return []
    tickets = []
    for row in rows:
        step = str(row.source_id).rsplit(":", 1)[-1]
        tickets.append({"id": int(row.id), "number": format_number(row.workspace_seq),  # PRD-252 R4
                        "step": int(step) if step.isdigit() else step, "status": row.status})
    return tickets


def _timedelta_seconds(seconds: int):
    """Return a timedelta for the given seconds."""
    return timedelta(seconds=seconds)


def _get_max_retries(metadata: dict, default: int) -> int:
    """Extract max_retries from execution_config in metadata, or use default."""
    exec_config = metadata.get("execution_config", {})
    if isinstance(exec_config, dict):
        val = exec_config.get("max_retries")
        if val is not None:
            try:
                return int(val)
            except (ValueError, TypeError):
                pass
    return default


def _json_dumps(obj) -> str:
    """Serialize to JSON string for raw SQL params."""
    import json
    return json.dumps(obj, default=str)


# ------------------------------------------------------------------
# Singleton
# ------------------------------------------------------------------

_reconciler: Optional[TaskReconciler] = None


def get_task_reconciler() -> TaskReconciler:
    global _reconciler
    if _reconciler is None:
        _reconciler = TaskReconciler()
    return _reconciler
