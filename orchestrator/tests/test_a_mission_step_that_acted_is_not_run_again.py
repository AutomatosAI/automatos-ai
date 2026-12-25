"""A Mission step whose run failed after it had changed something fails with the reason, instead of being queued again.

A step that failed went back to the queue while it had attempts left and ran from its beginning, so the email it had
sent or the ticket it had filed went out a second time. The agent's run now says when it had acted, also when it ended
without writing an answer. A step that had changed nothing is tried again as before, and one that waits for a person's
answer stays held for it.
"""
from __future__ import annotations

from uuid import UUID

import pytest

from core.models import Agent
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import FailureReasonCode, RunState, TaskState
from modules.coordination.dispatcher import MissionDispatcher
from services.clarification_ladder import PENDING_KEY, pending_ask_id
from services.result_substance import NO_ANSWER_HEADER, as_step_failure

SENT = ("The run stopped part-way and was not started again, because that could repeat what it had already done "
        "(GMAIL_SEND_EMAIL): the model did not answer in time")
MODEL_DOWN = "Task execution failed after 1 attempt: the model did not answer in time"


@pytest.fixture
def step(db_session, seed_workspace):
    """A running Mission's step, out with its agent on the first of three attempts."""
    ws = UUID(seed_workspace())
    agent = Agent(name="Scribe", agent_type="chatbot", description="", status="active", configuration={},
                  model_config=None, workspace_id=ws, created_by="test", owner_type="workspace", owner_id=str(ws))
    run = OrchestrationRun(workspace_id=ws, goal="Order the beans", state=RunState.RUNNING.value,
                           created_by="user_test", config={})
    db_session.add_all([agent, run])
    db_session.flush()
    task = OrchestrationTask(run_id=run.id, title="Email the roaster", description="Do it.", sequence_number=1,
                             state=TaskState.RUNNING.value, state_type="active", assigned_agent_id=agent.id,
                             max_retries=3, attempt_number=0)
    db_session.add(task)
    db_session.flush()
    return task


def _failed(db, task, error, acted):
    MissionDispatcher.record_task_completion(
        db, task, {"status": "error", "error": error, "stopped_part_way": acted})
    db.flush()


def test_a_step_that_had_acted_fails_with_the_reason_and_is_not_queued_again(db_session, step):
    _failed(db_session, step, SENT, acted=True)

    assert (step.state, step.attempt_number) == (TaskState.FAILED.value, 1)
    assert step.failure_reason_code == FailureReasonCode.AGENT_ERROR.value
    assert step.failure_detail == SENT


def test_a_step_that_had_changed_nothing_is_tried_again_while_it_has_attempts(db_session, step):
    _failed(db_session, step, MODEL_DOWN, acted=False)

    assert (step.state, step.attempt_number, step.assigned_agent_id) == (TaskState.QUEUED.value, 1, None)


@pytest.mark.parametrize("acted, state", [(True, TaskState.FAILED.value), (False, TaskState.QUEUED.value)])
def test_a_step_that_wrote_no_answer_is_queued_again_only_when_it_had_changed_nothing(db_session, step, acted, state):
    said = f"{NO_ANSWER_HEADER}\n- GMAIL_SEND_EMAIL: done."
    MissionDispatcher.record_task_completion(
        db_session, step, as_step_failure({"status": "success", "result": said, "stopped_part_way": acted}))
    db_session.flush()

    assert (step.state, step.attempt_number, step.failure_detail) == (state, 1, said)


def test_a_step_that_waits_for_a_persons_answer_stays_held_for_it(db_session, step):
    step.input_context = {PENDING_KEY: {"ask_id": 99, "question": "Which roaster?"}}
    _failed(db_session, step, SENT, acted=True)

    assert step.state == TaskState.QUEUED.value and pending_ask_id(step) == 99
