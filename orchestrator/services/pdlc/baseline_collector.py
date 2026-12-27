"""Background completion collector for async PDLC baseline runs (Issue #2196).

When ``POST /api/v1/pdlc/apps/{app_id}/baseline`` starts an in-flight sandbox
check that raises ``AppCheckRunningError``, this collector schedules a detached,
tracked asyncio task that polls ``execute_app_check(..., poll_only=True)`` until
the sandbox exec finishes, locks ``PdlcApp`` to record ``main_baseline`` and the
audit row once, and commits — so callers polling read-only
``GET /baseline/{run_id}`` observe completion automatically without needing to
re-POST ``/baseline`` and without holding ASGI request tasks open.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.database.database import SessionLocal
from core.models.pdlc_apps import MAX_TIMEOUT_SECONDS, PdlcApp
from core.models.sandbox_sessions import STATUS_ACTIVE, SandboxSession
from core.workspaces.audit import AuditService
from services.pdlc.app_check import AppCheckRunningError, execute_app_check, record_main_baseline

logger = logging.getLogger(__name__)

_INITIAL_POLL_DELAY_SECONDS = 2.0
_MAX_POLL_DELAY_SECONDS = 5.0
_DEFAULT_MAX_WAIT_SECONDS = 630.0
_MAX_COLLECTOR_WAIT_SECONDS = float(MAX_TIMEOUT_SECONDS + 60)
_PERSIST_RETRY_DELAYS = (1.0, 2.0, 4.0)

_ACTIVE_COLLECTORS: Dict[UUID, asyncio.Task[None]] = {}
_RUN_LOCKS: Dict[UUID, asyncio.Lock] = {}
_RUN_LOCK_REFS: Dict[UUID, int] = {}


@asynccontextmanager
async def baseline_run_lock(run_id: UUID) -> AsyncIterator[None]:
    """Serialize in-process baseline polling/finalization for a single ``run_id``."""
    lock = _RUN_LOCKS.setdefault(run_id, asyncio.Lock())
    _RUN_LOCK_REFS[run_id] = _RUN_LOCK_REFS.get(run_id, 0) + 1
    try:
        async with lock:
            yield
    finally:
        remaining = _RUN_LOCK_REFS.get(run_id, 1) - 1
        if remaining <= 0:
            _RUN_LOCK_REFS.pop(run_id, None)
            _RUN_LOCKS.pop(run_id, None)
        else:
            _RUN_LOCK_REFS[run_id] = remaining


def record_baseline_and_audit(
    db: Session,
    *,
    workspace_id: UUID,
    row: PdlcApp,
    commit: str,
    result: Dict[str, Any],
    actor_id: Optional[int],
    run_id: Optional[UUID] = None,
) -> Dict[str, Any]:
    """Persist ``main_baseline``, level promotion, and the ``pdlc_app:baseline_recorded`` audit row."""
    level_before = row.level
    baseline = record_main_baseline(db, row, result)
    if run_id is not None:
        baseline = {**baseline, "run_id": str(run_id)}
        row.main_baseline = baseline
        db.flush()
    AuditService(db).add(
        workspace_id,
        actor_id,
        "pdlc_app:baseline_recorded",
        resource_type="pdlc_app",
        resource_id=str(row.id),
        resource_name=row.name,
        details={
            "commit": commit,
            "outcome": baseline["outcome"],
            "tests_run": baseline["tests_run"],
            "level_before": level_before,
            "level_after": row.level,
            **({"run_id": str(run_id)} if run_id is not None else {}),
        },
    )
    return baseline


def schedule_baseline_collection(
    *,
    workspace_id: UUID,
    app_id: UUID,
    run_id: UUID,
    commit: str,
    actor_id: Optional[int],
    owner_kind: str,
    max_wait_seconds: float = _DEFAULT_MAX_WAIT_SECONDS,
) -> asyncio.Task[None]:
    """Spawn a detached, tracked collector task once per ``run_id`` outside the HTTP request lifecycle."""
    existing = _ACTIVE_COLLECTORS.get(run_id)
    if existing is not None and not existing.done():
        return existing
    capped = max(5.0, min(float(max_wait_seconds), _MAX_COLLECTOR_WAIT_SECONDS))
    task = asyncio.create_task(
        collect_baseline_in_background(
            workspace_id=workspace_id,
            app_id=app_id,
            run_id=run_id,
            commit=commit,
            actor_id=actor_id,
            owner_kind=owner_kind,
            max_wait_seconds=capped,
        ),
        name=f"pdlc-baseline-collector-{run_id}",
    )
    _ACTIVE_COLLECTORS[run_id] = task
    task.add_done_callback(lambda t: _ACTIVE_COLLECTORS.pop(run_id, None) if _ACTIVE_COLLECTORS.get(run_id) is t else None)
    return task


def cancel_baseline_collectors() -> int:
    """Cancel all in-flight background baseline collector tasks (graceful shutdown hook)."""
    cancelled = 0
    for task in list(_ACTIVE_COLLECTORS.values()):
        if not task.done():
            task.cancel()
            cancelled += 1
    return cancelled


def _has_active_baseline_session(
    workspace_id: UUID, app_id: UUID, run_id: UUID, commit: str, owner_kind: str,
) -> bool:
    """Short read-only DB check off the event loop (never holds a tx across awaits)."""
    db = SessionLocal()
    try:
        row = db.query(PdlcApp.id).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_id).first()
        if row is None:
            return False
        active = (
            db.query(SandboxSession.id)
            .filter(
                SandboxSession.workspace_id == workspace_id,
                SandboxSession.workflow_run_id == run_id,
                SandboxSession.owner_kind == owner_kind,
                SandboxSession.checked_commit == commit,
                SandboxSession.status == STATUS_ACTIVE,
                SandboxSession.active_exec_job_id.isnot(None),
            )
            .first()
        )
        return active is not None
    finally:
        db.close()


def _persist_collected_baseline(
    workspace_id: UUID,
    app_id: UUID,
    run_id: UUID,
    commit: str,
    result: Dict[str, Any],
    actor_id: Optional[int],
) -> None:
    """Lock ``PdlcApp`` and record ``main_baseline`` + audit once per ``run_id``."""
    db = SessionLocal()
    try:
        row = (
            db.query(PdlcApp)
            .filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_id)
            .with_for_update()
            .first()
        )
        if row is None:
            db.rollback()
            return
        existing = row.main_baseline if isinstance(row.main_baseline, dict) else {}
        if existing.get("run_id") == str(run_id):
            db.rollback()
            return
        record_baseline_and_audit(
            db, workspace_id=workspace_id, row=row, commit=commit,
            result=result, actor_id=actor_id, run_id=run_id,
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def collect_baseline_in_background(
    *,
    workspace_id: UUID,
    app_id: UUID,
    run_id: UUID,
    commit: str,
    actor_id: Optional[int],
    owner_kind: str,
    max_wait_seconds: float = _DEFAULT_MAX_WAIT_SECONDS,
) -> None:
    """Poll an in-flight baseline check until it finishes, then record and commit."""
    deadline = asyncio.get_running_loop().time() + max(5.0, min(float(max_wait_seconds), _MAX_COLLECTOR_WAIT_SECONDS))
    delay = _INITIAL_POLL_DELAY_SECONDS
    while asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(delay)
        delay = min(_MAX_POLL_DELAY_SECONDS, delay * 1.5)
        done = await _poll_once(
            workspace_id=workspace_id,
            app_id=app_id,
            run_id=run_id,
            commit=commit,
            actor_id=actor_id,
            owner_kind=owner_kind,
        )
        if done:
            return
    logger.warning("Baseline background collector timed out (app=%s run=%s)", app_id, run_id)


async def _poll_once(
    *,
    workspace_id: UUID,
    app_id: UUID,
    run_id: UUID,
    commit: str,
    actor_id: Optional[int],
    owner_kind: str,
) -> bool:
    async with baseline_run_lock(run_id):
        still_active = await asyncio.to_thread(
            _has_active_baseline_session, workspace_id, app_id, run_id, commit, owner_kind,
        )
        if not still_active:
            return True
        db = await asyncio.to_thread(SessionLocal)
        try:
            result = await execute_app_check(
                db, workspace_id=workspace_id, run_id=run_id, app_ref=str(app_id),
                commit=commit, owner_kind=owner_kind, poll_only=True,
            )
        except AppCheckRunningError:
            await asyncio.to_thread(db.rollback)
            return False
        except Exception:  # noqa: BLE001 — background task must log and exit cleanly
            await asyncio.to_thread(db.rollback)
            logger.exception("Baseline background collector failed (app=%s run=%s)", app_id, run_id)
            return True
        finally:
            await asyncio.to_thread(db.close)
        if result is None:
            return True
        await _persist_with_retry(workspace_id, app_id, run_id, commit, result, actor_id)
        return True


async def _persist_with_retry(
    workspace_id: UUID,
    app_id: UUID,
    run_id: UUID,
    commit: str,
    result: Dict[str, Any],
    actor_id: Optional[int],
) -> bool:
    """Retry persisting a finalized baseline result across transient DB errors without re-polling."""
    attempts = len(_PERSIST_RETRY_DELAYS) + 1
    for attempt in range(attempts):
        try:
            await asyncio.to_thread(
                _persist_collected_baseline, workspace_id, app_id, run_id, commit, result, actor_id,
            )
            return True
        except Exception:  # noqa: BLE001 — bounded retry then exit cleanly
            if attempt >= len(_PERSIST_RETRY_DELAYS):
                logger.exception(
                    "Baseline background persistence exhausted retries (app=%s run=%s)", app_id, run_id,
                )
                return False
            logger.warning(
                "Baseline background persistence failed (attempt %d/%d, app=%s run=%s); retrying",
                attempt + 1, attempts, app_id, run_id,
            )
            await asyncio.sleep(_PERSIST_RETRY_DELAYS[attempt])
    return False
