"""Regression tests proving CoordinatorService.tick offloads synchronous DB work.

Verifies:
1. A concurrent event-loop ticker coroutine keeps firing without stalls while
   ``CoordinatorService.tick()`` runs slow synchronous DB queries and a 50-run
   archival batch (fails if ``asyncio.to_thread`` is reverted).
2. Zero synchronous ``SessionLocal`` operations (open, query, execute, flush,
   commit, rollback, refresh, delete, close) run on the event-loop thread.
3. ``_maybe_archive`` / ``archive_old_runs`` runs on a worker thread with its
   own dedicated ``SessionLocal``, committing on success and rolling back +
   closing cleanly on error.
4. ``contextvars`` propagate into offloaded worker threads (proving
   ``asyncio.to_thread`` is used rather than ``loop.run_in_executor``).
5. Re-entrancy protection (``_tick_running``) still skips concurrent ticks
   while a tick is awaiting offloaded DB work.
"""

from __future__ import annotations

import asyncio
import contextvars
import os
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
os.environ.setdefault("ENVIRONMENT", "test")

_orchestrator_root = str(Path(__file__).resolve().parent.parent)
if _orchestrator_root not in sys.path:
    sys.path.insert(0, _orchestrator_root)

from core.database import database as db_mod  # noqa: E402
from core.models.orchestration import (  # noqa: E402
    OrchestrationEvent,
    OrchestrationRun,
    OrchestrationTask,
    OrchestrationTaskDependency,
)
from modules.coordination.dispatcher import DispatchResult  # noqa: E402
from services import coordinator_service as cs_mod  # noqa: E402

_CTX_MARK: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "coordinator_offload_mark", default=None,
)


def _make_running_run(index: int) -> SimpleNamespace:
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=uuid4(),
        workspace_id=uuid4(),
        goal=f"Active mission {index}",
        plan={"tasks": []},
        config={"field_id": f"field-{index}"},
        state=cs_mod.RunState.RUNNING.value,
        state_type="running",
        stop_reason=None,
        max_concurrent=1,
        replan_count=0,
        tokens_used=0,
        token_budget_estimate=10000,
        created_by="test",
        assigned_coordinator_id="coord-1",
        output_summary=None,
        max_retries=3,
        started_at=now,
        completed_at=None,
        created_at=now,
        updated_at=now,
    )


def _make_archivable_run(index: int) -> SimpleNamespace:
    old = datetime.now(timezone.utc) - timedelta(days=90)
    return SimpleNamespace(
        id=uuid4(),
        workspace_id=uuid4(),
        goal=f"Old terminal mission {index}",
        plan={"tasks": [{"title": f"Step {index}"}]},
        config={"field_id": f"old-field-{index}", "field_archived": True},
        state=cs_mod.RunState.COMPLETED.value,
        state_type="terminal",
        stop_reason="completed",
        max_concurrent=1,
        replan_count=0,
        tokens_used=100,
        token_budget_estimate=1000,
        created_by="test",
        assigned_coordinator_id="coord-1",
        output_summary={"tasks_completed": 1},
        max_retries=3,
        started_at=old,
        completed_at=old,
        created_at=old,
        updated_at=old,
    )


class _TrackedSlowQuery:
    """Simulated slow SQLAlchemy query that records calling thread and ContextVar."""

    def __init__(self, session: _TrackedSlowSession, model, rows_for_all):
        self._session = session
        self._model = model
        self._rows_for_all = rows_for_all
        self._filters: list[str] = []

    def filter(self, *args, **kwargs):
        self._filters.extend(str(a) for a in args)
        return self

    def order_by(self, *args, **kwargs):
        return self

    def limit(self, _n):
        return self

    def all(self):
        self._session.record("query.all")
        time.sleep(self._session.delay_s)
        if self._model is OrchestrationRun:
            joined = " ".join(self._filters)
            if "updated_at" in joined:
                return list(self._session.archivable_runs)
            if "field_archived" in joined or "output_document_id" in joined:
                return []
            return list(self._rows_for_all)
        if self._model in (OrchestrationTask, OrchestrationEvent, OrchestrationTaskDependency):
            return []
        return []

    def first(self):
        self._session.record("query.first")
        time.sleep(self._session.delay_s)
        return None


class _TrackedSlowSession:
    """Fake Session tracking every DB operation's thread id and ContextVar value."""

    def __init__(
        self,
        *,
        running_runs: list[SimpleNamespace],
        archivable_runs: list[SimpleNamespace],
        delay_s: float = 0.002,
    ):
        self.running_runs = running_runs
        self.archivable_runs = archivable_runs
        self.delay_s = delay_s
        self.calls: list[tuple[str, int, str | None]] = []
        self._run_queries = 0
        self.committed = 0
        self.rolled_back = 0
        self.closed = 0
        self.record("open")

    def record(self, op: str) -> None:
        self.calls.append((op, threading.get_ident(), _CTX_MARK.get()))

    def query(self, model):
        self.record("query")
        if model is OrchestrationRun:
            self._run_queries += 1
            rows = self.running_runs if self._run_queries == 1 else []
            return _TrackedSlowQuery(self, model, rows)
        return _TrackedSlowQuery(self, model, [])

    def execute(self, *args, **kwargs):
        self.record("execute")
        time.sleep(self.delay_s)
        res = MagicMock()
        res.fetchall.return_value = []
        return res

    def add(self, _obj):
        self.record("add")

    def delete(self, _obj):
        self.record("delete")
        time.sleep(self.delay_s * 0.25)

    def flush(self):
        self.record("flush")
        time.sleep(self.delay_s)

    def commit(self):
        self.record("commit")
        self.committed += 1
        time.sleep(self.delay_s)

    def rollback(self):
        self.record("rollback")
        self.rolled_back += 1
        time.sleep(self.delay_s)

    def refresh(self, _obj):
        self.record("refresh")
        time.sleep(self.delay_s)

    def close(self):
        self.record("close")
        self.closed += 1
        time.sleep(self.delay_s * 0.25)


@pytest.mark.usefixtures("collector_paused")
@pytest.mark.asyncio
async def test_tick_offloads_slow_db_and_archive_without_blocking_event_loop():
    """Concurrent 10ms ticker keeps firing while tick() runs slow DB + 50-run archive."""
    from sqlalchemy.orm import configure_mappers

    configure_mappers()

    loop_thread_id = threading.get_ident()
    _CTX_MARK.set("tick-trace-context")

    running_runs = [_make_running_run(i) for i in range(3)]
    archivable_runs = [_make_archivable_run(i) for i in range(50)]
    sessions: list[_TrackedSlowSession] = []

    def _session_factory():
        session = _TrackedSlowSession(
            running_runs=running_runs,
            archivable_runs=archivable_runs,
            delay_s=0.002,
        )
        sessions.append(session)
        return session

    svc = cs_mod.CoordinatorService()
    svc._get_field = MagicMock(return_value=None)
    svc._last_archive_at = None
    svc._last_field_compaction_at = datetime.now(timezone.utc)

    ticks_observed = 0
    max_lag_ms = 0.0
    stop_ticker = asyncio.Event()

    async def _ticker():
        nonlocal ticks_observed, max_lag_ms
        interval = 0.010
        while not stop_ticker.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(interval)
            lag_ms = max(0.0, (time.perf_counter() - t0 - interval) * 1000.0)
            max_lag_ms = max(max_lag_ms, lag_ms)
            ticks_observed += 1

    ticker_task = asyncio.create_task(_ticker())
    await asyncio.sleep(0.02)

    with (
        patch.object(db_mod, "SessionLocal", side_effect=_session_factory),
        patch.object(
            cs_mod.MissionDispatcher,
            "dispatch_ready",
            staticmethod(
                lambda db, run, agents: [
                    DispatchResult(dispatched=False, skipped_reason="no_ready_tasks"),
                ]
            ),
        ),
        patch.object(
            cs_mod.MissionReconciler,
            "reconcile",
            new_callable=AsyncMock,
        ),
    ):
        summary = await svc.tick()

    stop_ticker.set()
    await ticker_task

    assert summary["status"] == "success"
    assert summary["runs_processed"] == 3
    assert summary["archived"] == 50

    # Two distinct sessions: one for tick(), one dedicated for _maybe_archive()
    assert len(sessions) == 2
    tick_session, archive_session = sessions
    assert tick_session.closed == 1
    assert archive_session.committed == 1
    assert archive_session.closed == 1

    # Zero synchronous SessionLocal operations on the event-loop thread
    all_calls = tick_session.calls + archive_session.calls
    loop_thread_ops = [op for op, tid, _ in all_calls if tid == loop_thread_id]
    assert loop_thread_ops == [], (
        f"Synchronous DB ops ran on event-loop thread: {loop_thread_ops}"
    )

    # ContextVars propagated cleanly into every worker thread (proves asyncio.to_thread)
    missing_ctx = [op for op, _, mark in all_calls if mark != "tick-trace-context"]
    assert missing_ctx == [], f"ContextVar lost on ops: {missing_ctx}"

    # Event-loop ticker kept firing smoothly during the ~400ms+ tick + 50-run archive
    assert ticks_observed >= 15, f"Event loop stalled; ticker only fired {ticks_observed} times"
    assert max_lag_ms < 50.0, f"Event loop stalled for {max_lag_ms:.1f} ms"


@pytest.mark.asyncio
async def test_maybe_archive_rolls_back_and_closes_dedicated_session_on_error():
    """Archival errors roll back and close the dedicated session without raising."""
    loop_thread_id = threading.get_ident()
    sessions: list[_TrackedSlowSession] = []

    def _session_factory():
        session = _TrackedSlowSession(running_runs=[], archivable_runs=[], delay_s=0.0)
        sessions.append(session)
        return session

    svc = cs_mod.CoordinatorService()
    svc._last_archive_at = None
    summary: dict[str, object] = {}

    with (
        patch.object(db_mod, "SessionLocal", side_effect=_session_factory),
        patch.object(
            cs_mod.CoordinatorService,
            "archive_old_runs",
            staticmethod(lambda _db: (_ for _ in ()).throw(RuntimeError("db boom"))),
        ),
    ):
        await svc._maybe_archive(summary)

    assert len(sessions) == 1
    archive_session = sessions[0]
    assert archive_session.rolled_back == 1
    assert archive_session.closed == 1
    assert archive_session.committed == 0
    assert "archived" not in summary
    assert all(tid != loop_thread_id for _, tid, _ in archive_session.calls)


@pytest.mark.asyncio
async def test_tick_reentrancy_guard_skips_overlapping_tick_while_offloaded():
    """_tick_running skips concurrent tick invocations while DB work runs in a thread."""
    entered = threading.Event()
    release = threading.Event()

    class _BlockingSession(_TrackedSlowSession):
        def query(self, model):
            entered.set()
            release.wait(timeout=5.0)
            return super().query(model)

    svc = cs_mod.CoordinatorService()
    svc._get_field = MagicMock(return_value=None)
    svc._last_archive_at = datetime.now(timezone.utc)
    svc._last_field_compaction_at = datetime.now(timezone.utc)

    with patch.object(
        db_mod,
        "SessionLocal",
        side_effect=lambda: _BlockingSession(running_runs=[], archivable_runs=[], delay_s=0.0),
    ):
        first_tick = asyncio.create_task(svc.tick())
        while not entered.is_set():
            await asyncio.sleep(0.005)

        overlap_result = await svc.tick()
        release.set()
        first_result = await first_tick

    assert overlap_result == {"status": "skipped", "reason": "already_running"}
    assert first_result["status"] == "success"
    assert svc._tick_running is False
