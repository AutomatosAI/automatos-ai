"""PRD-316 §5 (D4): the person an agent's work goes back to, when nobody is in its conversation.

Nobody approves alone a medium or high-risk change they asked for. An agent often works later, on a ticket, a Mission
or a Playbook's run, so the person who asked is read from the rows that already record it, in this workspace. The
rules are those a dashboard's save is held to (``modules.tools.discovery.dashboard_run_asker``):

* **a ticket**: the person who filed it. One an agent or the platform filed is its Mission's or its Playbook run's,
  else the person whose approval let it run (Auto's own tickets carry the consent of whoever asked it in chat), else
  its parent ticket's. One a server key filed came from outside: nobody here asked for it;
* **a Mission**: the person it was made for;
* **a Playbook's run**: the person who pressed Run, or, when its schedule started it, the person who made the Playbook;
* **a schedule**: the person who set it.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.auth.server_key_gate import API_KEY_FILER
from core.models.approval_grants import KIND_APPROVAL, SUBJECT_BOARD_TASK, ApprovalGrant
from core.models.core import BoardTask, RecipeExecution, WorkflowTemplate
from core.models.orchestration import OrchestrationRun
from services.changes.people import person_behind

FILED_BY_A_PERSON, FILED_BY_A_PLAYBOOK = "user", "recipe"
STARTED_BY_ITS_SCHEDULE = "cron_scheduler"  # services.playbook_scheduler's triggered_by
ACTOR_PREFIX = "user:"  # services.board_consent's actor for a person
MAX_PARENTS = 10  # how far up a ticket's parents the person is looked for
_SCHEDULE_MAKER = text("SELECT created_by_user_id FROM agent_scheduled_tasks "
                       "WHERE id = :id AND workspace_id = CAST(:ws AS uuid)")

# What an agent may be at work on, as the server's own record of the run names it.
TICKET, MISSION, PLAYBOOK_RUN, SCHEDULE = "ticket", "mission", "playbook_run", "schedule"


def _who_let_it_run(db: Session, ticket: BoardTask) -> Optional[int]:
    granted_by = (db.query(ApprovalGrant.granted_by)
                  .filter(ApprovalGrant.workspace_id == ticket.workspace_id, ApprovalGrant.kind == KIND_APPROVAL,
                          ApprovalGrant.subject_type == SUBJECT_BOARD_TASK, ApprovalGrant.subject_id == str(ticket.id),
                          ApprovalGrant.granted_by.isnot(None), ApprovalGrant.revoked_at.is_(None))
                  .order_by(ApprovalGrant.id.desc()).limit(1).scalar())
    actor = str(granted_by or "")
    return person_behind(db, actor[len(ACTOR_PREFIX):]) if actor.startswith(ACTOR_PREFIX) else None


def _behind_one(db: Session, ticket: BoardTask) -> Optional[int]:
    """The person this ticket itself names, its parents aside."""
    if ticket.created_by_type == API_KEY_FILER:
        return None
    if ticket.created_by_type == FILED_BY_A_PERSON:
        return person_behind(db, ticket.created_by_id)
    if ticket.orchestration_run_id is not None:
        return _behind_mission(db, ticket.workspace_id, ticket.orchestration_run_id)
    if ticket.created_by_type == FILED_BY_A_PLAYBOOK:
        return _behind_playbook_run(db, ticket.workspace_id, ticket.source_id)
    return _who_let_it_run(db, ticket)


def behind_ticket(db: Session, ticket: Optional[BoardTask]) -> Optional[int]:
    """The ``users.id`` of the person who asked for the ticket's work, or None when nobody here did."""
    for _ in range(MAX_PARENTS):
        if ticket is None:
            return None
        person = _behind_one(db, ticket)
        if person is not None or ticket.parent_task_id is None:
            return person
        ticket = _ticket_in(db, ticket.workspace_id, ticket.parent_task_id)
    return None


def _ticket_in(db: Session, workspace_id: Any, ticket_id: Any) -> Optional[BoardTask]:
    return (db.query(BoardTask)
            .filter(BoardTask.id == int(ticket_id), BoardTask.workspace_id == workspace_id).first())


def _behind_ticket_named(db: Session, workspace_id: Any, ticket_id: Any) -> Optional[int]:
    return behind_ticket(db, _ticket_in(db, workspace_id, ticket_id))


def _behind_mission(db: Session, workspace_id: Any, run_id: Any) -> Optional[int]:
    made_for = (db.query(OrchestrationRun.created_by)
                .filter(OrchestrationRun.id == UUID(str(run_id)), OrchestrationRun.workspace_id == workspace_id).scalar())
    # A bare number there is an agent's id, never a person's (``mission_person.person_for_mission``).
    return None if str(made_for or "").isdigit() else person_behind(db, made_for)


def _behind_playbook_run(db: Session, workspace_id: Any, execution_id: Any) -> Optional[int]:
    row = (db.query(RecipeExecution.triggered_by, WorkflowTemplate.created_by_user_id)
           .join(WorkflowTemplate, WorkflowTemplate.id == RecipeExecution.recipe_id)
           .filter(RecipeExecution.execution_id == str(execution_id),
                   RecipeExecution.workspace_id == workspace_id).first())
    if row is None:
        return None
    if row.triggered_by == STARTED_BY_ITS_SCHEDULE:
        return row.created_by_user_id
    # Run's starter is the presser's email; every other word there (a trigger, a tool) names no person.
    return person_behind(db, row.triggered_by) if "@" in str(row.triggered_by or "") else None


def _behind_schedule(db: Session, workspace_id: Any, schedule_id: Any) -> Optional[int]:
    maker = db.execute(_SCHEDULE_MAKER, {"id": int(schedule_id), "ws": str(workspace_id)}).scalar()
    return person_behind(db, maker)


_BEHIND: Mapping[str, Callable[[Session, Any, Any], Optional[int]]] = {
    TICKET: _behind_ticket_named, PLAYBOOK_RUN: _behind_playbook_run, MISSION: _behind_mission,
    SCHEDULE: _behind_schedule,
}


def behind_work(db: Session, workspace_id: Any, work: Mapping[str, Any]) -> Optional[int]:
    """The person who asked for the work an agent is on, or None when nobody here did. A row that cannot be read
    raises, so the change is not filed: nobody is taken for "nobody asked"."""
    for kind, behind in _BEHIND.items():
        person = behind(db, workspace_id, work[kind]) if work.get(kind) else None
        if person is not None:
            return person
    return None
