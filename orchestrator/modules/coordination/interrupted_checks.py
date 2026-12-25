"""A step whose check was cut off is checked again.

A step is saved as ``verifying`` before its check, a model call that can take minutes. When the API stops in the
middle of it (a deploy, a crash), nothing ends that check, and a mission with a step in ``verifying`` never moves
again. So the reconciler also picks up steps left in ``verifying``:

* not one that waits there for the owner's own check (``owner_checks.WAITING_KEY``);
* only once it has not changed for as long as a running step may be silent, so that a check another process still
  has in hand is not paid for twice;
* at most ``COORDINATOR_MAX_TASK_RETRIES`` times in a row. After that the step fails and says why, and its mission
  ends with that reason instead of paying for a check that never finishes.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, List

from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from config import Config
from core.models.orchestration import OrchestrationTask
from core.models.orchestration_enums import ActorType, FailureReasonCode, TaskState
from modules.coordination.owner_checks import WAITING_KEY
from services.orchestration_board_bridge import sync_board_status
from services.orchestration_state import ConflictError, transition_task

logger = logging.getLogger(__name__)

# On a step's input_context: how many times in a row its check was cut off.
CUT_OFF_KEY = "checks_cut_off"
GAVE_UP = "Its check was cut off {times} times before it finished, so it was not checked again."


def steps_to_check(db: Session, run_id: Any) -> List[OrchestrationTask]:
    """The mission's finished steps that wait for a check, and those whose check was cut off, in plan order."""
    steps = (
        db.query(OrchestrationTask)
        .filter(OrchestrationTask.run_id == run_id,
                OrchestrationTask.state.in_([TaskState.COMPLETED.value, TaskState.VERIFYING.value]))
        .order_by(OrchestrationTask.sequence_number)
        .all()
    )
    return [step for step in steps if step.state == TaskState.COMPLETED.value or was_cut_off(step)]


def was_cut_off(task: Any) -> bool:
    """Whether ``task`` was left in ``verifying`` by a check that nobody is running any more."""
    if task.state != TaskState.VERIFYING.value or (task.input_context or {}).get(WAITING_KEY):
        return False
    since = task.updated_at or task.created_at
    if since is None:
        return False
    since = since if since.tzinfo else since.replace(tzinfo=timezone.utc)
    silent_for = timedelta(seconds=Config.COORDINATOR_RUNNING_STALL_THRESHOLD_SECONDS)
    return datetime.now(timezone.utc) - since > silent_for


def takes_up_again(db: Session, task: Any) -> bool:
    """Claim a step whose check was cut off, so that it is checked again now. False when the step moved on, when
    another worker claimed it first, or when it was cut off too often: then it fails here, saying so."""
    if not was_cut_off(task):
        return False
    times = int((task.input_context or {}).get(CUT_OFF_KEY) or 0) + 1
    task.input_context = {**(task.input_context or {}), CUT_OFF_KEY: times}
    try:
        if times > Config.COORDINATOR_MAX_TASK_RETRIES:
            _give_up(db, task, times)
            db.commit()
            return False
        db.flush()
    except (ConflictError, StaleDataError):
        db.rollback()
        logger.warning("Task %s changed while its cut-off check was taken up again", task.id)
        return False
    logger.warning("Task %s: its check was cut off (%d), checking it again", task.id, times)
    return True


def forget_cut_offs(task: Any) -> None:
    """A step that finished anew starts with no cut-off checks against it."""
    context = getattr(task, "input_context", None) or {}
    if CUT_OFF_KEY in context:
        task.input_context = {key: value for key, value in context.items() if key != CUT_OFF_KEY}


def _give_up(db: Session, task: Any, times: int) -> None:
    detail = GAVE_UP.format(times=times)
    task.failure_reason_code = FailureReasonCode.VERIFICATION_FAIL.value
    task.failure_detail = detail
    transition_task(db=db, task=task, new_state=TaskState.FAILED, actor_type=ActorType.COORDINATOR,
                    actor_id="reconciler", reason=detail)
    sync_board_status(db, task)
    logger.warning("Task %s failed: %s", task.id, detail)


__all__ = ["CUT_OFF_KEY", "forget_cut_offs", "steps_to_check", "takes_up_again", "was_cut_off"]
