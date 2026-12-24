"""Every run a workspace's agents made, for the analytics tools: Playbook runs, tickets and legacy workflow runs.

A run is recorded where it happens: a Playbook run in ``recipe_executions``, a ticket an agent works (a Mission's
steps and a CLI routine's tickets among them) in ``board_tasks``, and an old workflow run in ``workflow_executions``.
The analytics tools count them together, so a workspace that works through tickets and Playbooks alone is not told
that nothing ran.

- Each run counts once. A ticket that mirrors a Playbook run (its card and its steps) or a whole Mission (its parent
  card) is left out: the run itself, or the Mission's steps, are counted.
- A ticket is a run once an agent started it, or while it is assigned and waits for its turn. One that sits in the
  inbox, or that a person closed without any run, is not.
- A ticket's status is said in the runs' words, and blocked reads as failed, as the activity feed shows it.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, NamedTuple, Optional

from sqlalchemy import and_, case, extract, func, or_, select, union_all
from sqlalchemy.orm import Session

from core.models.core import BoardTask, RecipeExecution, WorkflowExecution

PENDING, RUNNING, COMPLETED, FAILED = "pending", "running", "completed", "failed"
WAITING = (PENDING, "queued")  # not started yet
PLAYBOOK_CARD = "recipe"
MIRRORS = (PLAYBOOK_CARD, "orchestration")  # the tickets that show a run recorded elsewhere
ASSIGNED = "assigned"
TICKET_AS_RUN = {ASSIGNED: PENDING, "in_progress": RUNNING, "done": COMPLETED, "blocked": FAILED, "failed": FAILED}


class RunFigures(NamedTuple):
    """How many runs there were, how they ended, and the average seconds a completed one took (None without any)."""

    total: int
    completed: int
    failed: int
    average_seconds: Optional[float]

    @property
    def finished(self) -> int:
        """The runs that ended: work still running, or waiting for its turn or for a review, is no result yet."""
        return self.completed + self.failed

    @property
    def completion_rate(self) -> Optional[float]:
        """The percent of the finished runs that completed; None while none has finished."""
        return self.completed / self.finished * 100 if self.finished else None


def _legacy_runs(workspace_id: Any) -> Any:
    return select(
        WorkflowExecution.agent_id.label("agent_id"),
        WorkflowExecution.status.label("status"),
        WorkflowExecution.started_at.label("started_at"),
        WorkflowExecution.completed_at.label("completed_at"),
    ).where(WorkflowExecution.workspace_id == workspace_id)


def _playbook_runs(workspace_id: Any) -> Any:
    """Playbook runs, each with the agent its card on the board is assigned to."""
    card = and_(
        BoardTask.workspace_id == RecipeExecution.workspace_id,
        BoardTask.source_type == PLAYBOOK_CARD,
        BoardTask.source_id == RecipeExecution.execution_id,
    )
    return (
        select(BoardTask.assigned_agent_id, RecipeExecution.status, RecipeExecution.started_at,
               RecipeExecution.completed_at)
        .select_from(RecipeExecution)
        .outerjoin(BoardTask, card)
        .where(RecipeExecution.workspace_id == workspace_id)
    )


def _tickets(workspace_id: Any) -> Any:
    """Tickets as runs; their times carry a zone, so they are read in the other tables' clock: UTC, without one."""
    return select(
        BoardTask.assigned_agent_id,
        case(TICKET_AS_RUN, value=BoardTask.status, else_=BoardTask.status),
        func.timezone("UTC", BoardTask.started_at),
        func.timezone("UTC", BoardTask.completed_at),
    ).where(
        BoardTask.workspace_id == workspace_id,
        BoardTask.source_type.notin_(MIRRORS),
        or_(BoardTask.started_at.isnot(None), BoardTask.status == ASSIGNED),
    )


def runs_of(workspace_id: Any) -> Any:
    """The workspace's runs as one subquery: agent_id, status, started_at and completed_at (UTC, without a zone)."""
    return union_all(
        _legacy_runs(workspace_id), _playbook_runs(workspace_id), _tickets(workspace_id),
    ).subquery("workspace_runs")


def average_seconds(runs: Any) -> Any:
    """The average seconds a completed run of ``runs`` took, from its start to its end."""
    seconds = extract("epoch", runs.c.completed_at) - extract("epoch", runs.c.started_at)
    return func.avg(seconds).filter(runs.c.status == COMPLETED)


def run_figures(db: Session, workspace_id: Any, since: Optional[datetime] = None) -> RunFigures:
    """The figures of the workspace's runs, in one query: every run, or those started from ``since`` on."""
    runs = runs_of(workspace_id)
    query = db.query(
        func.count(),
        func.count().filter(runs.c.status == COMPLETED),
        func.count().filter(runs.c.status == FAILED),
        average_seconds(runs),
    ).select_from(runs)
    if since is not None:
        query = query.filter(runs.c.started_at >= since)
    total, completed, failed, seconds = query.one()
    return RunFigures(total, completed, failed, None if seconds is None else float(seconds))


__all__ = ["COMPLETED", "FAILED", "PENDING", "RUNNING", "WAITING", "RunFigures", "average_seconds", "run_figures",
           "runs_of"]
