"""PRD-300 §5.4 (23 Dec 2026): who the rows behind an agent's work record as asking for it.

``people_of_the_work`` reads them, as the rows name them (a ``users.id``, an email, a Clerk user ID, or a server key's
``sdk:<id>``), in the caller's workspace, never from the call:

* **a ticket** (an API run's or a Claude Code session's): the person or the key that filed it; and, when it belongs to
  one, its Mission's people and its Playbook run's people. A ticket an agent or the platform filed that belongs to
  neither names nobody known;
* **a Playbook's run**: the person who made the Playbook, and the key or the person (by email) that started the run;
* **a Mission**: the key on its record, else the person it was made for;
* **a schedule**: the person or the key that set it.

Anyone a row should name and does not (a row missing or of another workspace, an agent's id where a person's would
be) is ``makers.UNKNOWN_PERSON``. Nothing here writes.
"""
from __future__ import annotations

from typing import Any, FrozenSet, Mapping, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.auth.server_key_gate import API_KEY_FILER, KEY_RUN_METADATA
from services.dashboards.makers import UNKNOWN_PERSON

FILED_BY_A_PERSON = "user"
SCHEDULED_TASK = "scheduled_task_id"  # dashboard_run_asker.SCHEDULED_TASK
TICKET_MARKS = ("board_task_id", "session_task_id")
PLAYBOOK_RUN = "playbook_execution_id"
FIELD_CONTEXT, RUN_ID = "field_context", "run_id"
UNKNOWN = frozenset({UNKNOWN_PERSON})
_SCHEDULE_MAKER = text("SELECT created_by_user_id FROM agent_scheduled_tasks "
                       "WHERE id = :id AND workspace_id = CAST(:ws AS uuid)")


def _named(value: Any) -> FrozenSet[str]:
    """``value`` as a name, or someone unknown when it is empty."""
    name = str(value or "").strip()
    return frozenset({name}) if name else UNKNOWN


def playbook_run_of(ticket: Any) -> Optional[str]:
    """The execution id of the Playbook run a ticket belongs to: its run's own card names it bare, a step's ticket as
    ``recipe:<execution id>:<step>``. ``""`` for a Playbook's ticket that names none; None for any other ticket."""
    from services.run_cancel import PLAYBOOK_CARD, PLAYBOOK_STEP_PREFIX

    if getattr(ticket, "source_type", None) != PLAYBOOK_CARD:
        return None
    source = str(getattr(ticket, "source_id", None) or "").strip()
    if source.startswith(PLAYBOOK_STEP_PREFIX):
        rest = source[len(PLAYBOOK_STEP_PREFIX):]
        source = rest.rsplit(":", 1)[0] if ":" in rest else ""
    return source


def run_people(db: Session, workspace_id: UUID, execution_id: Any) -> FrozenSet[str]:
    """The person who made the Playbook, and who started its run: a key, or the person who pressed Run (by email).
    A run started by its schedule or a trigger names its Playbook's maker alone."""
    from core.models.core import RecipeExecution, WorkflowTemplate
    from services.watch_key_work import run_a_key_started

    run = (db.query(RecipeExecution).filter(RecipeExecution.execution_id == str(execution_id),
                                            RecipeExecution.workspace_id == workspace_id).first()
           if execution_id else None)
    playbook = None if run is None else (db.query(WorkflowTemplate.created_by_user_id).filter(
        WorkflowTemplate.id == run.recipe_id, WorkflowTemplate.workspace_id == workspace_id).first())
    if playbook is None:
        return UNKNOWN
    if run_a_key_started(run):
        starter = _named((run.execution_metadata or {}).get(KEY_RUN_METADATA))
    else:
        starter = frozenset({str(run.triggered_by)}) if "@" in str(run.triggered_by or "") else frozenset()
    return _named(playbook[0]) | starter


def mission_people(db: Session, workspace_id: UUID, run_id: Any) -> FrozenSet[str]:
    """The key on the Mission's record, else the person it was made for (a bare number there is an agent's id)."""
    from core.models.orchestration import OrchestrationRun
    from services.mission_key_record import memory_written_by

    row = (db.query(OrchestrationRun.created_by, OrchestrationRun.config)
           .filter(OrchestrationRun.id == UUID(str(run_id)), OrchestrationRun.workspace_id == workspace_id).first())
    if row is None:
        return UNKNOWN
    principal = memory_written_by(row[1])
    if principal is not None:
        return _named(principal)
    return UNKNOWN if str(row[0] or "").isdigit() else _named(row[0])


def ticket_people(db: Session, workspace_id: UUID, ticket_id: Any) -> FrozenSet[str]:
    """Who filed the ticket, with its Mission's and its Playbook run's people (module docstring)."""
    from core.models.core import BoardTask

    row = (db.query(BoardTask).filter(BoardTask.id == int(ticket_id), BoardTask.workspace_id == workspace_id)
           .first())
    if row is None:
        return UNKNOWN
    filed = row.created_by_type in (FILED_BY_A_PERSON, API_KEY_FILER)
    people = _named(row.created_by_id) if filed else frozenset()
    if row.orchestration_run_id is not None:
        people |= mission_people(db, workspace_id, row.orchestration_run_id)
    its_run = playbook_run_of(row)
    if its_run is not None:
        people |= run_people(db, workspace_id, its_run)
    return people or UNKNOWN


def schedule_people(db: Session, workspace_id: UUID, task_id: Any) -> FrozenSet[str]:
    """The person or the key that set the schedule."""
    row = db.execute(_SCHEDULE_MAKER, {"id": int(task_id), "ws": str(workspace_id)}).first()
    return _named(row[0] if row else None)


def people_of_the_work(db: Session, workspace_id: UUID, work: Mapping[str, Any]) -> FrozenSet[str]:
    """Who the rows behind ``work`` (the server's marks) record as asking for it; someone unknown when it marks none."""
    ticket = next((work[key] for key in TICKET_MARKS if work.get(key)), None)
    if ticket is not None:
        return ticket_people(db, workspace_id, ticket)
    if work.get(PLAYBOOK_RUN):
        return run_people(db, workspace_id, work[PLAYBOOK_RUN])
    if work.get(SCHEDULED_TASK):
        return schedule_people(db, workspace_id, work[SCHEDULED_TASK])
    field = work.get(FIELD_CONTEXT)
    run_id = field.get(RUN_ID) if isinstance(field, Mapping) else None
    return mission_people(db, workspace_id, run_id) if run_id else UNKNOWN


__all__ = ["mission_people", "people_of_the_work", "playbook_run_of", "run_people", "schedule_people",
           "ticket_people"]
