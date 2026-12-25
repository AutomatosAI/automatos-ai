"""A Playbook run's row: one task runs it, and its first ending stands.

A run that was cancelled, or failed and started again, while it waited for its turn was switched back to running and
executed. A run cancelled during its last model call was written over as completed, and announced as complete.
"""
from __future__ import annotations

import asyncio
import threading
import uuid
from uuid import UUID

import pytest
from sqlalchemy import text

from api import recipe_executor as rex
from api import recipe_run_state as run_state
from core.models.core import RecipeExecution
from tests import helpers_playbook_run as hp
from tests import test_a_live_playbook_run_is_never_started_again as alive

engine = alive.engine
workspace = alive.workspace
playbook = alive.playbook


def _row(new_session, execution_id):
    return new_session().execute(
        text("SELECT status, error_message, output_data, execution_metadata FROM recipe_executions "
             "WHERE execution_id = :e"), {"e": execution_id}).first()


# ── the start ───────────────────────────────────────────────────────────────

def test_a_waiting_run_is_claimed_once_and_stamped_as_it_starts(new_session, playbook):
    waiting = alive._run(new_session, playbook, status="pending")

    assert [run_state.claim_run(new_session(), waiting) for _ in range(2)] == [True, False]

    row = _row(new_session, waiting)
    assert row.status == "running" and row.execution_metadata["last_progress_at"]


@pytest.mark.parametrize("ended", ["cancelled", "failed"])
def test_a_run_that_ended_while_it_waited_for_its_turn_never_runs(new_session, playbook, monkeypatch, ended):
    execution_id = alive._run(new_session, playbook, status=ended)
    told = []

    async def _tell(**kwargs):
        told.append(kwargs["event_type"])

    monkeypatch.setattr(rex, "SessionLocal", new_session)
    monkeypatch.setattr(rex, "_dispatch_playbook_event", _tell)

    asyncio.run(rex._execute_recipe_inner(execution_id, playbook.id, UUID(playbook.ws), {}, None))

    assert _row(new_session, execution_id).status == ended and told == []


# ── the end ─────────────────────────────────────────────────────────────────

def test_the_first_ending_stands(new_session, playbook):
    execution_id = alive._run(new_session, playbook)
    s = new_session()
    execution = s.query(RecipeExecution).filter(RecipeExecution.execution_id == execution_id).one()
    other = new_session()  # another worker's session: the person's Cancel
    other.execute(text("UPDATE recipe_executions SET status = 'cancelled', error_message = 'cancelled on the board' "
                       "WHERE execution_id = :e"), {"e": execution_id})
    other.commit()

    assert run_state.end_run(s, execution, "completed", output_data={"final_output": "Sent."}) is False
    s.commit()

    row = _row(new_session, execution_id)
    assert (row.status, row.error_message, row.output_data) == ("cancelled", "cancelled on the board", None)


def test_an_open_run_ends_with_what_it_made(new_session, playbook):
    execution_id = alive._run(new_session, playbook)
    s = new_session()
    execution = s.query(RecipeExecution).filter(RecipeExecution.execution_id == execution_id).one()

    assert run_state.end_run(s, execution, "completed", output_data={"final_output": "Sent."}) is True
    s.commit()

    assert (execution.status, execution.output_data) == ("completed", {"final_output": "Sent."})
    row = _row(new_session, execution_id)
    assert (row.status, row.output_data) == ("completed", {"final_output": "Sent."})


def test_a_failure_that_comes_after_a_cancel_changes_nothing_and_tells_nobody(new_session, playbook, monkeypatch):
    execution_id = alive._run(new_session, playbook, status="cancelled")
    told = []

    async def _tell(**kwargs):
        told.append(kwargs["event_type"])

    monkeypatch.setattr(rex, "_dispatch_playbook_event", _tell)

    asyncio.run(rex._fail_execution(new_session(), execution_id, "Step 2 failed: the model refused"))

    row = _row(new_session, execution_id)
    assert (row.status, row.error_message, told) == ("cancelled", None, [])


# ── the step loop ───────────────────────────────────────────────────────────

@pytest.fixture
def edges(monkeypatch):
    """The shared fakes of a run, with the notices and the log uploads kept."""
    seen = {"told": [], "uploaded_on": []}
    fake_edges = hp.patch_edges

    async def _tell(**kwargs):
        seen["told"].append(kwargs["event_type"])
        return frozenset()

    def _upload(workspace_id, execution_id, order, log, run=1):
        seen["uploaded_on"].append(threading.get_ident())
        return hp.LOG.format(order)

    def _patch(monkeypatch_, **kwargs):
        fake_edges(monkeypatch_, **kwargs)
        monkeypatch_.setattr(rex, "_dispatch_playbook_event", _tell)
        monkeypatch_.setattr(rex, "_upload_step_log_to_s3", _upload)

    monkeypatch.setattr(hp, "patch_edges", _patch)
    return seen


def _ends_during(order, status):
    """Somebody else ends the run while step ``order`` works."""
    def on_step(kwargs):
        if kwargs["step_order"] == order:
            kwargs["db"].query(RecipeExecution).first().status = status
    return on_step


def test_a_run_cancelled_during_its_last_step_is_not_announced_as_complete(monkeypatch, edges):
    execution, card = hp.run_playbook(monkeypatch, outcomes=[hp.done("one"), hp.done("two")], step_seconds=1,
                                      exec_config={}, on_step=_ends_during(2, "cancelled"))

    assert execution.status == "cancelled" and execution.output_data is None
    assert "playbook_complete" not in edges["told"] and card.status == "in_progress"
    assert [step["status"] for step in execution.step_results] == ["completed", "completed"]  # the work is on record
    assert [step["log_url"] for step in execution.step_results] == [hp.LOG.format(1), hp.LOG.format(2)]  # in full


def test_a_run_failed_as_stalled_does_no_more_steps(monkeypatch, edges):
    calls = []
    execution, _card = hp.run_playbook(monkeypatch, outcomes=[hp.done("one"), hp.done("two")], step_seconds=1,
                                       exec_config={}, calls=calls, on_step=_ends_during(1, "failed"))

    assert [call["step_order"] for call in calls] == [1]
    assert execution.status == "failed" and "playbook_complete" not in edges["told"]


def test_a_failed_step_is_not_tried_again_once_the_run_was_cancelled(monkeypatch, edges):
    steps = [{**hp.MONDAY_DISPATCH[0], "error_handling": "stop", "max_retries": 3}]
    calls = []
    execution, card = hp.run_playbook(monkeypatch, outcomes=[{"status": "error", "error": "the sheet would not open"}],
                                      step_seconds=1, exec_config={}, steps=steps, calls=calls,
                                      on_step=_ends_during(1, "cancelled"))

    assert len(calls) == 1 and execution.status == "cancelled" and edges["told"] == []
    (step,) = execution.step_results
    assert (step["status"], step["error"]) == ("cancelled", "Cancelled by user")
    assert card.status == "in_progress"  # whoever cancelled the run closes its card


def test_a_steps_log_is_uploaded_off_the_event_loop(monkeypatch, edges):
    execution, _card = hp.run_playbook(monkeypatch, outcomes=[hp.done("one"), hp.done("two")], step_seconds=1,
                                       exec_config={})

    assert execution.status == "completed" and edges["told"][-1] == "playbook_complete"
    assert len(edges["uploaded_on"]) == 2 and threading.get_ident() not in edges["uploaded_on"]
    assert [step["log_url"] for step in execution.step_results] == [hp.LOG.format(1), hp.LOG.format(2)]


def test_a_transaction_the_step_broke_is_ended_and_the_run_read_again(new_session, playbook):
    execution_id = alive._run(new_session, playbook)
    s = new_session()
    execution = s.query(RecipeExecution).filter(RecipeExecution.execution_id == execution_id).one()
    with pytest.raises(Exception, match="no_such_table"):
        s.execute(text("SELECT 1 FROM no_such_table"))

    assert run_state.ended_status(s, execution) is None
    assert execution.status == "running"
    assert uuid.UUID(str(execution.workspace_id)) == UUID(playbook.ws)
