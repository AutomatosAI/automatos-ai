"""A workspace command that runs out of time, or whose caller goes away, stops with everything it started.

Each command here leaves a second process that would write a file a second later. Only the
first process used to be killed, so the file appeared, and the request could wait for it.
"""
from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

WORKER_DIR = Path(__file__).resolve().parents[2] / "services" / "workspace-worker"
LIMIT = 0.3
LONG_ENOUGH = 1.3     # for a surviving process to have written its file


@pytest.fixture
def worker(monkeypatch, tmp_path):
    """The worker's modules, and a workspace whose commands run on the worker itself."""
    monkeypatch.setattr(sys, "path", [str(WORKER_DIR), *sys.path])
    monkeypatch.delenv("SANDBOX_RUNNER_URL", raising=False)
    import bounded_process
    import executor
    import sandbox_git_host
    import workspace_manager

    ws = workspace_manager.WorkspaceManager(str(uuid.uuid4()), str(tmp_path))
    ws.ensure_workspace_exists()
    return SimpleNamespace(bounded=bounded_process, executor=executor, host=sandbox_git_host, ws=ws)


@pytest.mark.asyncio
async def test_a_command_out_of_time_takes_its_children_with_it(worker):
    result = await worker.executor.WorkspaceToolExecutor(worker.ws).execute_command(
        'bash -c "sleep 1 && touch late" | cat', timeout=LIMIT)
    await asyncio.sleep(LONG_ENOUGH)

    assert result["timed_out"] is True and result["exit_code"] == -1
    assert result["stderr"] == f"Command timed out after {LIMIT}s"
    assert not (worker.ws.root / "late").exists()


@pytest.mark.asyncio
async def test_the_workers_own_git_out_of_time_takes_its_children_with_it(worker, monkeypatch):
    monkeypatch.setattr(worker.host, "hardened_git_argv",
                        lambda args, allow_local: ["sh", "-c", "(sleep 1; touch late) | cat"])

    result = await worker.host.run_host_git(worker.ws, ["fetch"], timeout=LIMIT)
    await asyncio.sleep(LONG_ENOUGH)

    assert result == {"exit_code": -1, "stdout": "", "stderr": f"git timed out after {LIMIT}s"}
    assert not (worker.ws.private_root / "late").exists()


@pytest.mark.asyncio
async def test_a_cancelled_command_takes_its_children_with_it(worker, tmp_path):
    running = asyncio.create_task(worker.bounded.run_bounded(
        "(sleep 1; touch late) | cat", cwd=str(tmp_path), env={"PATH": os.environ["PATH"]}, timeout=30))
    await asyncio.sleep(LIMIT)

    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    await asyncio.sleep(LONG_ENOUGH)

    assert not (tmp_path / "late").exists()


@pytest.mark.asyncio
async def test_a_process_that_left_the_group_cannot_hold_the_answer_back(worker, monkeypatch):
    """asyncio may report the command as ended only when that process closes the pipes."""
    killed, let_go = [], []
    monkeypatch.setattr(worker.bounded, "KILL_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(worker.bounded, "_kill_group", killed.append)
    proc = SimpleNamespace(pid=4242, wait=asyncio.Event().wait,
                           _transport=SimpleNamespace(close=lambda: let_go.append(True)))

    await asyncio.wait_for(worker.bounded._stop(proc), timeout=5)

    assert killed == [4242] and let_go == [True]


@pytest.mark.asyncio
async def test_a_command_within_its_time_answers_as_before(worker):
    run = worker.executor.WorkspaceToolExecutor(worker.ws).execute_command
    ended = await run("ls no-such-file")
    piped = await run("echo one | cat")

    assert ended["exit_code"] != 0 and "no-such-file" in ended["stderr"] and "timed_out" not in ended
    assert (piped["exit_code"], piped["stdout"], piped["truncated"]) == (0, "one\n", False)
