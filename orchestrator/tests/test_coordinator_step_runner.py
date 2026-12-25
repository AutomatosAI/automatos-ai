"""Unit tests for CoordinatorStepRunner concurrency, locking, session ownership, and tool-gate isolation."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List

from modules.tools.discovery.workflow_step_tools import a_step_of, in_a_workflow_step
from services.coordinator_step_runner import CoordinatorStepRunner, is_step_in_flight


def test_step_runner_ignores_duplicate_launch_and_closes_unused_session():
    """CoordinatorStepRunner.launch() refuses a duplicate task_id and closes its session."""
    async def _check() -> None:
        runner = CoordinatorStepRunner(max_concurrent=2)
        gate = asyncio.Event()
        closed_sessions: List[str] = []

        class _FakeSession:
            def __init__(self, tag: str) -> None:
                self.tag = tag

            def commit(self) -> None:
                pass

            def rollback(self) -> None:
                pass

            def close(self) -> None:
                closed_sessions.append(self.tag)

        async def _io(_step: Dict[str, Any]) -> Dict[str, Any]:
            await gate.wait()
            return {"status": "success"}

        async def _done(*_args: Any) -> None:
            pass

        step_a = {"task": SimpleNamespace(id="dup-task"), "session": _FakeSession("first")}
        step_dup = {"task": SimpleNamespace(id="dup-task"), "session": _FakeSession("dup")}

        assert runner.launch(
            step=step_a, run_id="r1", agent_id=1, workflow=True, links=[], run_io=_io, on_finished=_done,
        ) is True
        assert runner.launch(
            step=step_dup, run_id="r1", agent_id=1, workflow=True, links=[], run_io=_io, on_finished=_done,
        ) is False

        await asyncio.sleep(0.05)
        assert "dup" in closed_sessions

        gate.set()
        await runner.settle()
        assert runner.in_flight_count() == 0
        assert not is_step_in_flight("dup-task")

    asyncio.run(_check())


def test_cancel_all_before_launched_task_steps_closes_session_with_zero_leaks():
    """Calling cancel_all() immediately after launch() (before event loop yields) closes step['session']."""
    async def _check() -> None:
        runner = CoordinatorStepRunner(max_concurrent=2)
        events: List[str] = []

        class _FakeSession:
            def commit(self) -> None:
                events.append("commit")

            def rollback(self) -> None:
                events.append("rollback")

            def close(self) -> None:
                events.append("close")

        async def _io(_step: Dict[str, Any]) -> Dict[str, Any]:
            events.append("io_ran")
            return {"status": "success"}

        async def _done(*_args: Any) -> None:
            events.append("done_ran")

        step = {"task": SimpleNamespace(id="pre-start-task"), "session": _FakeSession()}
        assert runner.launch(
            step=step, run_id="r-pre", agent_id=1, workflow=True, links=[], run_io=_io, on_finished=_done,
        ) is True
        # Cancel immediately BEFORE yielding to the event loop so _run_step never begins.
        await runner.cancel_all()

        assert events == ["commit", "close"]
        assert runner.in_flight_count() == 0
        assert not is_step_in_flight("pre-start-task")
        assert runner._unclaimed_sessions == {}
        assert runner._run_locks == {}

    asyncio.run(_check())


def test_acquire_run_lock_serializes_waiters_without_eviction_race_or_leak():
    """Refcounted acquire_run_lock keeps waiters on the same lock and leaves _run_locks empty."""
    async def _check() -> None:
        runner = CoordinatorStepRunner(max_concurrent=2)
        order: List[str] = []
        holder_inside = asyncio.Event()
        release_holder = asyncio.Event()

        async def _first() -> None:
            async with runner.acquire_run_lock("run-1"):
                order.append("first_enter")
                holder_inside.set()
                await release_holder.wait()
                order.append("first_exit")

        async def _second() -> None:
            await holder_inside.wait()
            async with runner.acquire_run_lock("run-1"):
                order.append("second_enter")
                await asyncio.sleep(0.02)
                order.append("second_exit")

        async def _third() -> None:
            await holder_inside.wait()
            await asyncio.sleep(0.005)
            async with runner.acquire_run_lock("run-1"):
                order.append("third_enter")
                order.append("third_exit")

        t1 = asyncio.create_task(_first())
        t2 = asyncio.create_task(_second())
        t3 = asyncio.create_task(_third())
        await holder_inside.wait()
        await asyncio.sleep(0.01)
        assert runner.is_run_busy("run-1")
        assert runner._run_locks["run-1"].refs == 3
        release_holder.set()
        await asyncio.gather(t1, t2, t3)

        assert order in (
            ["first_enter", "first_exit", "second_enter", "second_exit", "third_enter", "third_exit"],
            ["first_enter", "first_exit", "third_enter", "third_exit", "second_enter", "second_exit"],
        )
        assert runner._run_locks == {}
        assert not runner.is_run_busy("run-1")

    asyncio.run(_check())


def test_workflow_tool_gate_is_off_during_on_finished():
    """a_step_of(False) holds inside on_finished even when launch() was called under a_step_of(True)."""
    async def _check() -> None:
        runner = CoordinatorStepRunner(max_concurrent=2)
        seen: Dict[str, bool] = {}

        async def _io(_step: Dict[str, Any]) -> Dict[str, Any]:
            seen["io"] = in_a_workflow_step()
            return {"status": "success"}

        async def _finished(*_args: Any) -> None:
            seen["finished"] = in_a_workflow_step()

        with a_step_of(True):
            runner.launch(
                step={"task": SimpleNamespace(id="ctx-task"), "session": None},
                run_id="r-ctx",
                agent_id=1,
                workflow=True,
                links=[],
                run_io=_io,
                on_finished=_finished,
            )
        await runner.settle()
        assert seen == {"io": True, "finished": False}
        assert runner._run_locks == {}

    asyncio.run(_check())
