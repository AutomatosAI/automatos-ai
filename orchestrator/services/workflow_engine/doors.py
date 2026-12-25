"""PRD-320 rule 11: only the engine moves a workflow's run. Every other way to change a Mission, or a ticket of one of its
steps, asks here first, and is refused with a sentence that says where to go. Pause and stop work as for any Mission. A resume does not: a person paused the
run to hold what comes next, so only a person lets it go on, in Workflows (``control.resume``)."""
from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional

from services.orchestration_state import ConflictError
from services.workflow_engine.marks import KEY, is_workflow_run

REFUSAL = "“{goal}” is a run of a workflow, so only its workflow moves it. Open the run in Workflows to answer, pause, resume or stop it."
ENDED = "“{goal}” is a run of a workflow, and it has ended. Start the workflow again from Workflows."
NOT_YOURS_TO_SET = "A Mission cannot be made part of a workflow. Start the workflow from Workflows."
STEP_TICKET = "orchestration_task"
GOAL_SHOWN = 80


class MovedByItsWorkflow(ConflictError, ValueError):
    """A conflict to the Missions API (409), and a ValueError to Auto's tools, which is a refusal."""

    def __init__(self, run: Any) -> None:
        self.entity_type, self.entity_id = "run", run.id
        Exception.__init__(self, refusal(run))


def refusal(run: Any) -> Optional[str]:
    """Why nobody but the engine may move this Mission. None for a Mission that is not a workflow's."""
    return REFUSAL.format(goal=(run.goal or "")[:GOAL_SHOWN]) if is_workflow_run(run) else None


def config_refusal(config: Any) -> Optional[str]:
    """Why a caller may not create a Mission with this config."""
    return NOT_YOURS_TO_SET if isinstance(config, dict) and KEY in config else None


def ticket_refusal(db: Any, ticket: Any) -> Optional[str]:
    """Why this ticket may not be changed by hand: it is a step of a workflow's run."""
    if getattr(ticket, "source_type", None) != STEP_TICKET:
        return None
    from services.run_cancel import mission_run_of

    run = mission_run_of(db, ticket)
    return refusal(run) if run is not None else None


def only_its_workflow(change: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a ``CoordinatorService`` method ``(self, db, run_id, ...)`` that changes a Mission: refused for a workflow's."""
    signature = inspect.signature(change)

    @functools.wraps(change)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        given = signature.bind(self, *args, **kwargs).arguments
        run = self._get_run(given["db"], given["run_id"])
        if is_workflow_run(run):
            raise MovedByItsWorkflow(run)
        return change(self, *args, **kwargs)
    return wrapped


def ended(run: Any) -> MovedByItsWorkflow:
    problem = MovedByItsWorkflow(run)
    problem.args = (ENDED.format(goal=(run.goal or "")[:GOAL_SHOWN]),)
    return problem


__all__ = ["MovedByItsWorkflow", "config_refusal", "ended", "only_its_workflow", "refusal",
           "ticket_refusal"]
