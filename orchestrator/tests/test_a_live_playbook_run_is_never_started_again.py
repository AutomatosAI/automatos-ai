"""A Playbook run that is still worked is never failed as stalled and started again beside itself.

The run was stamped as alive once, at the start of each step. A step longer than TASK_STALL_TIMEOUT_SECONDS (an
agent's tools, a command) looked dead: the reconciler failed the run and started it again from step 1 while the first
one went on, so every email, post and ticket of the run happened twice. A run waiting for its turn went the same way.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from api import recipe_executor as rex
from api import recipe_run_state as run_state
from config import config
from tests import test_f114_a_run_waiting_on_a_session_survives as f114

# F114's Postgres and committed workspace: the reconciler opens sessions of its own.
engine = f114.engine
workspace = f114.workspace

BEAT_SECONDS = 0.02


@pytest.fixture
def playbook(workspace, new_session):
    from core.models.core import WorkflowTemplate

    s = new_session()
    row = WorkflowTemplate(template_id=f"alive-{uuid.uuid4().hex[:8]}", name="Monday stock", description="alive",
                           workspace_id=workspace, template_definition={"steps": []}, steps=[], created_by="alive")
    s.add(row)
    s.commit()
    return NS(id=row.id, ws=workspace)


def _run(new_session, playbook, *, status="running", metadata=None):
    """A run created half an hour ago, with no sign of life since."""
    from core.models.core import RecipeExecution

    s = new_session()
    execution_id = f"exec-{uuid.uuid4().hex[:12]}"
    s.add(RecipeExecution(execution_id=execution_id, recipe_id=playbook.id, workspace_id=playbook.ws, status=status,
                          input_data={}, attempt_count=1, triggered_by="alive", execution_metadata=metadata,
                          started_at=datetime.utcnow() - timedelta(minutes=30)))
    s.commit()
    return execution_id


def _status(new_session, execution_id):
    return new_session().execute(text("SELECT status FROM recipe_executions WHERE execution_id = :e"),
                                 {"e": execution_id}).scalar()


def _retries(new_session, execution_id):
    return new_session().execute(text("SELECT count(*) FROM recipe_executions WHERE retry_of = :e"),
                                 {"e": execution_id}).scalar()


def _tick():
    from services.task_reconciler import TaskReconciler

    return TaskReconciler()._tick()


@pytest.mark.parametrize("status", ["running", "pending"])
def test_the_reconciler_leaves_a_run_whose_task_is_alive_and_takes_one_whose_task_is_gone(
        new_session, playbook, status):
    alive = _run(new_session, playbook, status=status, metadata={"kept": "as it was"})
    gone = _run(new_session, playbook, status=status)

    async def while_the_task_lives():
        async with run_state.kept_alive(alive, new_session, BEAT_SECONDS):
            await asyncio.sleep(BEAT_SECONDS * 10)  # a long step, or a wait for its turn
            await _tick()

    asyncio.run(while_the_task_lives())

    assert (_status(new_session, alive), _retries(new_session, alive)) == (status, 0)
    assert (_status(new_session, gone), _retries(new_session, gone)) == ("failed", 1)
    kept = new_session().execute(text("SELECT execution_metadata->>'kept' FROM recipe_executions "
                                      "WHERE execution_id = :e"), {"e": alive}).scalar()
    assert kept == "as it was"


def test_a_run_that_moved_on_since_it_was_found_is_not_failed_or_retried(new_session, playbook):
    from services.task_reconciler import TaskReconciler

    stamped, started = _run(new_session, playbook), _run(new_session, playbook, status="pending")
    run_state.stamp_alive(stamped, new_session)
    assert run_state.claim_run(new_session(), started) is True

    async def handled():
        s = new_session()
        for execution_id, found_as in ((stamped, "running"), (started, "pending")):
            row = NS(execution_id=execution_id, recipe_id=playbook.id, workspace_id=playbook.ws, input_data={},
                     attempt_count=1, execution_metadata={})
            await TaskReconciler()._handle_stalled(row, s, reason=found_as, timeout=120)
        s.commit()

    asyncio.run(handled())

    for execution_id in (stamped, started):
        assert (_status(new_session, execution_id), _retries(new_session, execution_id)) == ("running", 0)


def test_a_retry_is_not_stuck_before_it_is_due(new_session, playbook):
    from services.task_reconciler import TaskReconciler

    first = _run(new_session, playbook, status="failed")

    async def scheduled_then_looked_at():
        s = new_session()
        row = NS(execution_id=first, recipe_id=playbook.id, workspace_id=playbook.ws, input_data={})
        TaskReconciler()._schedule_retry(s, row, {}, next_attempt=6, max_retries=9)  # due in five minutes
        s.execute(text("UPDATE recipe_executions SET started_at = started_at - INTERVAL '200 seconds' "
                       "WHERE retry_of = :e"), {"e": first})
        s.commit()
        await _tick()

    asyncio.run(scheduled_then_looked_at())

    status = new_session().execute(text("SELECT status FROM recipe_executions WHERE retry_of = :e"),
                                   {"e": first}).scalar()
    assert status == "pending"


def test_a_run_is_stamped_while_it_waits_for_its_turn_and_works_and_not_after(monkeypatch):
    import services.playbook_run_refusal as refusal

    stamps, worked = [], []

    async def _not_refused(*args, **kwargs):
        return False

    async def _long_step(*args):
        worked.append(len(stamps))
        await asyncio.sleep(BEAT_SECONDS * 10)

    monkeypatch.setattr(refusal, "refused_before_it_runs", _not_refused)
    monkeypatch.setattr(rex, "_execute_recipe_inner", _long_step)
    monkeypatch.setattr(run_state, "stamp_alive", lambda execution_id, sessions: stamps.append(execution_id))
    monkeypatch.setattr(config, "PLAYBOOK_PROGRESS_STAMP_SECONDS", BEAT_SECONDS)

    one_workspace = str(uuid.uuid4())

    async def queued_then_run():
        turn = asyncio.Semaphore(1)
        monkeypatch.setattr(rex, "_workspace_semaphores", {one_workspace: turn})
        await turn.acquire()
        run = asyncio.create_task(rex.execute_recipe_direct("exec-alive", 1, one_workspace, {}))
        await asyncio.sleep(BEAT_SECONDS * 10)
        assert worked == [] and len(stamps) >= 2  # waiting for its turn, and saying so
        turn.release()
        await run
        await asyncio.sleep(BEAT_SECONDS)  # a stamp already on its thread lands
        done = len(stamps)
        await asyncio.sleep(BEAT_SECONDS * 5)
        return done

    done = asyncio.run(queued_then_run())

    assert done >= worked[0] + 2 and len(stamps) == done
    assert set(stamps) == {"exec-alive"}


def test_a_stamp_that_fails_never_ends_the_run_and_is_tried_again(monkeypatch):
    tried = []

    def _database_gone(execution_id, sessions):
        tried.append(execution_id)
        raise RuntimeError("the database is restarting")

    monkeypatch.setattr(run_state, "stamp_alive", _database_gone)

    async def run():
        async with run_state.kept_alive("exec-alive", None, BEAT_SECONDS):
            await asyncio.sleep(BEAT_SECONDS * 10)
        return "finished"

    assert asyncio.run(run()) == "finished"
    assert len(tried) >= 2
