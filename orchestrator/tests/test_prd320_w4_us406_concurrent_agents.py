"""PRD-320 US-406: agent steps of different runs execute side by side.

Proves:
1. Two workflow runs with ready agent steps overlap in flight and finish in
   under one step's time + overhead (not serially queued behind each other).
2. A second run started while the first run's agent step is already in flight
   starts on the next tick and completes without waiting for the first run.
3. Multiple coordinator ticks while an agent step is in flight never double-
   dispatch the step and never falsely mark it stalled.
4. An unhandled exception in one run's agent step does not crash the
   coordinator or block another run executing alongside it.
5. Global concurrency cap bounds simultaneous in-flight steps across runs
   while allowing every run to finish as slots free up.
6. Rule 12: a paused or cancelled run starts nothing even while other runs
   execute side by side.
7. Workflow tool-gate ``ContextVar`` stays isolated between a workflow run and
   an ordinary Mission executing simultaneously.
8. ``coordinator.stop()`` cancels in-flight steps cleanly with zero leaked
   tasks or agent DB sessions.
9. Concurrent runs never share a SQLAlchemy ``Session`` for agent activation,
   tool execution, or result recording.
"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import ActorType, RunState, TaskState, TaskType
from modules.coordination.reconciler import MissionReconciler
from modules.tools.discovery.workflow_step_tools import in_a_workflow_step
from services.coordinator_service import CoordinatorService
from services.coordinator_step_runner import is_step_in_flight
from services.orchestration_state import transition_run, transition_task
from services.workflow_engine.clock import WorkflowClock
from tests.test_prd320_w1_engine import REVIEW

pytest_plugins = ("tests.helpers_prd320",)

TWO_STEP_ANSWER = '{"risk": "low", "findings": "Looks clean"}'


@pytest.fixture(autouse=True)
def _no_notifications(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub NotificationDispatcher — ``notification_preferences`` is migration-only, absent in create_all test DBs."""
    from core.services import notification_dispatcher as nd_mod
    from services.workflow_engine import notices as wf_notices

    class _NoOpDispatcher:
        def __init__(self, _db: Any, _workspace_id: Any) -> None:
            pass

        async def dispatch(self, **_kwargs: Any) -> None:
            return None

    monkeypatch.setattr(nd_mod, "NotificationDispatcher", _NoOpDispatcher)
    monkeypatch.setattr(wf_notices, "NotificationDispatcher", _NoOpDispatcher)


def _patch_agent_factory(monkeypatch: pytest.MonkeyPatch, execute_fn: Any) -> Dict[str, Any]:
    """Patch ``AgentFactory`` so agent activation uses ``execute_fn`` and tracks sessions."""
    from modules.agents.factory import agent_factory as af_mod

    state: Dict[str, Any] = {"sessions": [], "calls": []}

    class _FakeFactory:
        def __init__(self, db_session: Any) -> None:
            self.db_session = db_session
            state["sessions"].append(db_session)

        async def activate_agent(self, agent_id: int, **_kwargs: Any) -> Any:
            return SimpleNamespace(id=agent_id, tool_executor=None)

        async def execute_with_prompt(
            self,
            *,
            agent: Any,
            prompt: str,
            context: Optional[Dict[str, Any]] = None,
            **_kwargs: Any,
        ) -> Dict[str, Any]:
            state["calls"].append({"agent": agent, "context": context or {}, "prompt": prompt})
            return await execute_fn(agent=agent, prompt=prompt, context=context or {})

    monkeypatch.setattr(af_mod, "AgentFactory", _FakeFactory)
    return state


def _make_coordinator(max_concurrent_steps: Optional[int] = None) -> CoordinatorService:
    """Create a CoordinatorService with non-essential upkeep timers deferred for fast ticks."""
    svc = CoordinatorService(max_concurrent_steps=max_concurrent_steps)
    now = datetime.now(timezone.utc)
    svc._last_archive_at = now
    svc._last_field_compaction_at = now
    svc._last_orphan_sweep_at = now
    svc._get_field = MagicMock(return_value=None)
    return svc


def _create_plain_mission_with_task(world: Any, *, title: str = "Plain step") -> tuple:
    """Create an ordinary (non-workflow) RUNNING Mission with one QUEUED task."""
    with world.sessions() as db:
        mission = OrchestrationRun(
            workspace_id=world.id,
            goal="Ordinary mission",
            created_by=str(world.people["editor"]),
            config={"field_id": f"plain-field-{world.id.hex[:6]}", "skip_verification": True},
            state=RunState.PENDING.value,
            state_type="initial",
            max_concurrent=1,
        )
        db.add(mission)
        db.flush()
        for state in (RunState.PLANNING, RunState.RUNNING):
            transition_run(db, mission, state, ActorType.COORDINATOR, "test")
        task = OrchestrationTask(
            run_id=mission.id,
            title=title,
            description="Do ordinary mission work.",
            agent_role="Reviewer",
            task_type=TaskType.LLM_GENERATION.value,
            sequence_number=1,
            state=TaskState.PENDING.value,
            state_type="initial",
            input_context={"pinned_agent_id": world.reviewer},
        )
        db.add(task)
        db.flush()
        transition_task(db, task, TaskState.QUEUED, ActorType.COORDINATOR, "test")
        db.commit()
        return mission.id, task.id


def test_two_workflow_runs_execute_agent_steps_side_by_side(world, monkeypatch):
    """US-406: two runs with agent steps overlap in flight and finish together, not serially."""
    run_a = world.start(REVIEW)
    run_b = world.start(REVIEW)

    step_delay_s = 0.5
    entered: List[str] = []
    both_running = asyncio.Event()
    active_count = 0
    peak_active = 0

    async def _slow_agent(*, context: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
        nonlocal active_count, peak_active
        active_count += 1
        peak_active = max(peak_active, active_count)
        entered.append(str(context.get("run_id")))
        if len(entered) == 2:
            both_running.set()
        try:
            # Proves BOTH runs are executing at the exact same instant.
            await asyncio.wait_for(both_running.wait(), timeout=2.0)
            await asyncio.sleep(step_delay_s)
            return {"status": "success", "result": TWO_STEP_ANSWER, "execution": {"tokens_used": 10}}
        finally:
            active_count -= 1

    factory_state = _patch_agent_factory(monkeypatch, _slow_agent)

    async def _drive() -> float:
        clock = WorkflowClock(world.sessions)
        coordinator = _make_coordinator()
        try:
            await clock.tick()
            await clock.settle()

            t0 = time.perf_counter()
            summary = await coordinator.tick()
            tick_return_s = time.perf_counter() - t0
            assert summary["status"] == "success"
            assert tick_return_s < step_delay_s, (
                f"tick() blocked for {tick_return_s:.2f}s instead of launching background steps"
            )

            await coordinator.settle_steps()
            await clock.tick()
            await clock.settle()
            return time.perf_counter() - t0
        finally:
            await coordinator.stop()

    elapsed_s = asyncio.run(_drive())

    assert peak_active == 2, f"Expected 2 concurrent agent steps, observed peak={peak_active}"
    assert elapsed_s < step_delay_s * 1.9, (
        f"Two {step_delay_s}s steps took {elapsed_s:.2f}s (looks serialized)"
    )
    assert world.run(run_a).state == "finished"
    assert world.run(run_b).state == "finished"
    assert world.step(run_a, "review")["gave"] == {"risk": "low", "findings": "Looks clean"}
    assert world.step(run_b, "review")["gave"] == {"risk": "low", "findings": "Looks clean"}
    # Each concurrent agent step received its own distinct SQLAlchemy Session.
    assert len(factory_state["sessions"]) == 2
    assert factory_state["sessions"][0] is not factory_state["sessions"][1]


def test_run_started_later_does_not_queue_behind_in_flight_agent_step(world, monkeypatch):
    """Run B starting on tick 2 finishes completely while Run A's agent step is still in flight."""
    run_a = world.start(REVIEW)
    mission_a_id = str(world.run(run_a).mission_id)

    a_started = asyncio.Event()
    release_a = asyncio.Event()

    async def _agent(*, context: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
        if str(context.get("run_id")) == mission_a_id:
            a_started.set()
            await release_a.wait()
        return {"status": "success", "result": TWO_STEP_ANSWER, "execution": {"tokens_used": 5}}

    _patch_agent_factory(monkeypatch, _agent)

    async def _drive() -> Any:
        clock = WorkflowClock(world.sessions)
        coordinator = _make_coordinator()
        try:
            # Tick 1 launches Run A and returns immediately while Run A stays blocked.
            await clock.tick()
            await clock.settle()
            await coordinator.tick()
            await asyncio.wait_for(a_started.wait(), timeout=2.0)

            # Now start Run B while Run A is still in flight.
            run_b = world.start(REVIEW)
            await clock.tick()
            await clock.settle()
            await coordinator.tick()

            # Wait for Run B's task to finish while Run A is STILL blocked!
            for _ in range(50):
                if any(t.state == TaskState.VERIFIED.value for t in world.tasks(run_b)):
                    break
                await asyncio.sleep(0.05)
            await clock.tick()
            await clock.settle()
            assert world.run(run_b).state == "finished", "Run B queued behind in-flight Run A"
            assert world.run(run_a).state == "running", "Run A should still be in flight"

            release_a.set()
            await coordinator.settle_steps()
            await clock.tick()
            await clock.settle()
            return run_b
        finally:
            release_a.set()
            await coordinator.stop()

    run_b = asyncio.run(_drive())
    assert world.run(run_a).state == "finished"
    assert world.run(run_b).state == "finished"


def test_no_double_dispatch_and_no_false_stall_across_poll_ticks(world, monkeypatch):
    """Repeated coordinator ticks while a step is in flight never re-dispatch or stall it."""
    run = world.start(REVIEW)
    started = asyncio.Event()
    release = asyncio.Event()

    async def _held_agent(**_kw: Any) -> Dict[str, Any]:
        started.set()
        await release.wait()
        return {"status": "success", "result": TWO_STEP_ANSWER, "execution": {"tokens_used": 5}}

    factory_state = _patch_agent_factory(monkeypatch, _held_agent)

    async def _drive() -> None:
        clock = WorkflowClock(world.sessions)
        coordinator = _make_coordinator()
        try:
            await clock.tick()
            await clock.settle()

            await coordinator.tick()
            await asyncio.wait_for(started.wait(), timeout=2.0)

            task = world.tasks(run)[0]
            assert is_step_in_flight(task.id)

            # Backdate updated_at past the running stall threshold while actively in flight.
            with world.sessions() as db:
                row = db.get(OrchestrationTask, task.id)
                row.updated_at = datetime.now(timezone.utc) - timedelta(seconds=600)
                db.commit()

            # Four overlapping ticks must not re-dispatch OR mark the live task stalled.
            for _ in range(4):
                summary = await coordinator.tick()
                assert summary["status"] == "success"

            assert len(factory_state["calls"]) == 1
            with world.sessions() as db:
                res = await MissionReconciler.reconcile(db, db.get(OrchestrationRun, world.run(run).mission_id))
                assert res.stalls_detected == 0

            release.set()
            await coordinator.settle_steps()
            assert not is_step_in_flight(task.id)
            await clock.tick()
            await clock.settle()
        finally:
            release.set()
            await coordinator.stop()

    asyncio.run(_drive())
    assert len(factory_state["calls"]) == 1
    assert world.run(run).state == "finished"


def test_error_in_one_run_does_not_block_or_crash_other_runs(world, monkeypatch):
    """An unhandled exception in Run A never stops Run B or breaks the coordinator."""
    run_bad = world.start(REVIEW)
    run_ok = world.start(REVIEW)
    bad_mission_id = str(world.run(run_bad).mission_id)

    entered = asyncio.Event()
    calls_seen: List[str] = []

    async def _mixed_agent(*, context: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
        rid = str(context.get("run_id"))
        calls_seen.append(rid)
        if len(calls_seen) == 2:
            entered.set()
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        if rid == bad_mission_id:
            raise RuntimeError("simulated unrecoverable agent crash")
        await asyncio.sleep(0.05)
        return {"status": "success", "result": TWO_STEP_ANSWER, "execution": {"tokens_used": 8}}

    _patch_agent_factory(monkeypatch, _mixed_agent)

    async def _drive() -> None:
        clock = WorkflowClock(world.sessions)
        coordinator = _make_coordinator()
        try:
            await clock.tick()
            await clock.settle()

            # Exhaust retries on run_bad in a single failure so it transitions cleanly.
            with world.sessions() as db:
                task = world.tasks(run_bad)[0]
                row = db.get(OrchestrationTask, task.id)
                row.max_retries = 1
                db.commit()

            summary = await coordinator.tick()
            assert summary["status"] == "success"
            await coordinator.settle_steps()
            await clock.tick()
            await clock.settle()
        finally:
            await coordinator.stop()

    asyncio.run(_drive())

    assert world.run(run_ok).state == "finished"
    assert world.step(run_ok, "review")["gave"] == {"risk": "low", "findings": "Looks clean"}
    assert world.run(run_bad).state == "failed"
    assert "simulated unrecoverable agent crash" in (world.run(run_bad).outcome or "")


def test_bounded_concurrency_caps_simultaneous_steps_and_finishes_all_runs(world, monkeypatch):
    """With cap=2 and 3 ready runs, at most 2 execute at once and all 3 finish cleanly."""
    runs = [world.start(REVIEW) for _ in range(3)]

    active = 0
    peak = 0
    two_active = asyncio.Event()
    release_first_wave = asyncio.Event()

    async def _capped_agent(**_kw: Any) -> Dict[str, Any]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            two_active.set()
        try:
            if not release_first_wave.is_set():
                await release_first_wave.wait()
            return {"status": "success", "result": TWO_STEP_ANSWER, "execution": {"tokens_used": 4}}
        finally:
            active -= 1

    _patch_agent_factory(monkeypatch, _capped_agent)

    async def _drive() -> None:
        clock = WorkflowClock(world.sessions)
        coordinator = _make_coordinator(max_concurrent_steps=2)
        try:
            await clock.tick()
            await clock.settle()

            # Tick 1 launches 2 runs (cap=2); 3rd run stays QUEUED.
            await coordinator.tick()
            await asyncio.wait_for(two_active.wait(), timeout=2.0)
            assert coordinator._step_runner.in_flight_count() == 2

            # Another tick while cap is full must NOT launch the 3rd run.
            await coordinator.tick()
            assert coordinator._step_runner.in_flight_count() == 2
            assert peak == 2

            # Release first wave, drain, then tick again to launch the 3rd run.
            release_first_wave.set()
            await coordinator.settle_steps()
            assert coordinator._step_runner.in_flight_count() == 0

            await coordinator.tick()
            await coordinator.settle_steps()
            await clock.tick()
            await clock.settle()
        finally:
            release_first_wave.set()
            await coordinator.stop()

    asyncio.run(_drive())

    assert peak == 2, f"Concurrency cap violated: peak={peak}"
    for run in runs:
        assert world.run(run).state == "finished"


def test_rule_12_paused_and_stopped_runs_start_nothing_beside_active_run(world, monkeypatch):
    """Rule 12: paused/stopped runs dispatch nothing even while an active run executes."""
    run_active = world.start(REVIEW)
    run_paused = world.start(REVIEW)
    run_stopped = world.start(REVIEW)

    seen_runs: List[str] = []

    async def _agent(*, context: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
        seen_runs.append(str(context.get("run_id")))
        return {"status": "success", "result": TWO_STEP_ANSWER, "execution": {"tokens_used": 4}}

    _patch_agent_factory(monkeypatch, _agent)

    async def _drive() -> None:
        clock = WorkflowClock(world.sessions)
        coordinator = _make_coordinator()
        try:
            await clock.tick()
            await clock.settle()

            world.control("pause", run_paused)
            world.control("stop", run_stopped, "admin")

            await coordinator.tick()
            await coordinator.settle_steps()
            await clock.tick()
            await clock.settle()
        finally:
            await coordinator.stop()

    asyncio.run(_drive())

    assert seen_runs == [str(world.run(run_active).mission_id)]
    assert world.run(run_active).state == "finished"
    assert world.run(run_paused).state == "paused"
    assert world.run(run_stopped).state == "stopped"


def test_rule_12_spending_limit_starts_nothing_on_coordinator_tick(world, monkeypatch):
    """Rule 12: when a workspace is at its spending limit, coordinator tick pauses and starts no agent step."""
    from services.budgets import holds

    run = world.start(REVIEW)
    calls: List[str] = []

    async def _agent(*, context: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
        calls.append(str(context.get("run_id")))
        return {"status": "success", "result": TWO_STEP_ANSWER, "execution": {"tokens_used": 4}}

    _patch_agent_factory(monkeypatch, _agent)

    async def _drive() -> None:
        clock = WorkflowClock(world.sessions)
        coordinator = _make_coordinator()
        try:
            # Workflow engine creates the QUEUED agent task before the workspace hits its limit.
            await clock.tick()
            await clock.settle()
            assert len(world.tasks(run)) == 1

            # Now the workspace reaches its spending limit before the coordinator dispatches.
            monkeypatch.setattr(holds, "limit_reached", lambda _db, _ws: "Workspace spending limit reached")
            monkeypatch.setattr(holds, "stop_reason", lambda _db, _ws: "Workspace spending limit reached")
            await coordinator.tick()
            await coordinator.settle_steps()
        finally:
            await coordinator.stop()

    asyncio.run(_drive())

    assert calls == [], "Agent step started despite workspace spending limit"
    assert world.mission(run).state == RunState.PAUSED.value
    assert world.mission(run).stop_reason == "spending_limit"


def test_workflow_tool_gate_context_is_isolated_between_concurrent_runs(world, monkeypatch):
    """A workflow run and an ordinary Mission running side by side keep distinct tool gates."""
    wf_run = world.start(REVIEW)
    wf_mission_id = str(world.run(wf_run).mission_id)
    plain_mission_id, _plain_task_id = _create_plain_mission_with_task(world)

    both_inside = asyncio.Event()
    gate_by_mission: Dict[str, bool] = {}

    async def _check_gate(*, context: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
        rid = str(context.get("run_id"))
        gate_by_mission[rid] = in_a_workflow_step()
        if len(gate_by_mission) == 2:
            both_inside.set()
        await asyncio.wait_for(both_inside.wait(), timeout=2.0)
        # Re-read after awaiting while the other run is simultaneously inside its call.
        assert gate_by_mission[rid] is in_a_workflow_step()
        return {"status": "success", "result": TWO_STEP_ANSWER, "execution": {"tokens_used": 5}}

    _patch_agent_factory(monkeypatch, _check_gate)

    async def _drive() -> None:
        clock = WorkflowClock(world.sessions)
        coordinator = _make_coordinator()
        try:
            await clock.tick()
            await clock.settle()
            await coordinator.tick()
            await coordinator.settle_steps()
            await clock.tick()
            await clock.settle()
        finally:
            await coordinator.stop()

    asyncio.run(_drive())

    assert gate_by_mission == {wf_mission_id: True, str(plain_mission_id): False}
    assert not in_a_workflow_step()
    assert world.run(wf_run).state == "finished"


def test_stop_cancels_in_flight_steps_and_closes_agent_sessions(world, monkeypatch):
    """coordinator.stop() cancels running background steps and closes their DB sessions."""
    run_a = world.start(REVIEW)
    run_b = world.start(REVIEW)

    both_started = asyncio.Event()
    started_count = 0
    cancelled_count = 0
    closed_sessions: List[int] = []

    from services import mission_step_runs as msr

    real_save_and_close = msr.save_and_close

    def _tracked_close(session: Any) -> None:
        closed_sessions.append(id(session))
        real_save_and_close(session)

    monkeypatch.setattr(msr, "save_and_close", _tracked_close)
    from services import coordinator_step_runner as csr

    monkeypatch.setattr(csr, "save_and_close", _tracked_close)

    async def _forever_agent(**_kw: Any) -> Dict[str, Any]:
        nonlocal started_count, cancelled_count
        started_count += 1
        if started_count == 2:
            both_started.set()
        try:
            await asyncio.sleep(3600)
            return {"status": "success", "result": TWO_STEP_ANSWER}
        except asyncio.CancelledError:
            cancelled_count += 1
            raise

    factory_state = _patch_agent_factory(monkeypatch, _forever_agent)

    async def _drive() -> None:
        clock = WorkflowClock(world.sessions)
        coordinator = _make_coordinator()
        await clock.tick()
        await clock.settle()

        await coordinator.tick()
        await asyncio.wait_for(both_started.wait(), timeout=2.0)
        assert coordinator._step_runner.in_flight_count() == 2

        await coordinator.stop()
        assert coordinator._step_runner.in_flight_count() == 0
        for run in (run_a, run_b):
            for task in world.tasks(run):
                assert not is_step_in_flight(task.id)

    asyncio.run(_drive())

    assert cancelled_count == 2, f"Expected both in-flight agent calls cancelled, got {cancelled_count}"
    assert len(factory_state["sessions"]) == 2
    for sess in factory_state["sessions"]:
        assert id(sess) in closed_sessions, "Agent DB session leaked on coordinator.stop()"


def test_intra_run_parallel_burst_is_capped_by_remaining_capacity(world, monkeypatch):
    """One run with 3 parallel ready tasks under global cap=2 marks at most 2 RUNNING at once."""
    with world.sessions() as db:
        mission = OrchestrationRun(
            workspace_id=world.id,
            goal="Burst mission",
            created_by=str(world.people["editor"]),
            config={"field_id": f"burst-field-{world.id.hex[:6]}", "skip_verification": True},
            state=RunState.PENDING.value,
            state_type="initial",
            max_concurrent=3,
        )
        db.add(mission)
        db.flush()
        for state in (RunState.PLANNING, RunState.RUNNING):
            transition_run(db, mission, state, ActorType.COORDINATOR, "test")
        task_ids = []
        for idx in range(3):
            task = OrchestrationTask(
                run_id=mission.id,
                title=f"Parallel step {idx + 1}",
                description=f"Work item {idx + 1}",
                agent_role="Reviewer",
                task_type=TaskType.LLM_GENERATION.value,
                sequence_number=1,
                state=TaskState.PENDING.value,
                state_type="initial",
                input_context={"pinned_agent_id": world.reviewer},
            )
            db.add(task)
            db.flush()
            transition_task(db, task, TaskState.QUEUED, ActorType.COORDINATOR, "test")
            task_ids.append(task.id)
        db.commit()
        mission_id = mission.id

    active = 0
    peak = 0
    two_running = asyncio.Event()
    release = asyncio.Event()

    async def _agent(**_kw: Any) -> Dict[str, Any]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            two_running.set()
        try:
            if not release.is_set():
                await release.wait()
            return {"status": "success", "result": TWO_STEP_ANSWER, "execution": {"tokens_used": 4}}
        finally:
            active -= 1

    _patch_agent_factory(monkeypatch, _agent)

    async def _drive() -> None:
        coordinator = _make_coordinator(max_concurrent_steps=2)
        try:
            await coordinator.tick()
            await asyncio.wait_for(two_running.wait(), timeout=2.0)

            # Exactly 2 tasks are RUNNING; the 3rd MUST remain QUEUED (not pre-claimed).
            with world.sessions() as db:
                states = sorted(
                    t.state for t in db.query(OrchestrationTask).filter(OrchestrationTask.run_id == mission_id).all()
                )
            assert states == [TaskState.QUEUED.value, TaskState.RUNNING.value, TaskState.RUNNING.value]
            assert coordinator._step_runner.in_flight_count() == 2

            release.set()
            await coordinator.settle_steps()

            # Next tick dispatches the 3rd queued task and completes the mission.
            await coordinator.tick()
            await coordinator.settle_steps()
            assert coordinator._step_runner._run_locks == {}
        finally:
            release.set()
            await coordinator.stop()

    asyncio.run(_drive())

    assert peak == 2, f"Intra-run burst exceeded cap=2: peak={peak}"
    with world.sessions() as db:
        states = [t.state for t in db.query(OrchestrationTask).filter(OrchestrationTask.run_id == mission_id).all()]
    assert states == [TaskState.VERIFIED.value] * 3

