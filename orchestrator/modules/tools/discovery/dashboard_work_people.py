"""PRD-300 §5.4 (23 Dec 2026): who the rows behind an agent's work record as asking for it.

``people_of_the_work`` reads them, as the rows name them (a ``users.id``, an email, a Clerk user ID, or a server key's
``sdk:<id>``), in the caller's workspace, never from the call:

* **a ticket** (an API run's or a Claude Code session's): the person or the key that filed it, and the keys that
  worded it since (``key_work_marks.keys_behind_ticket``); and, when it belongs to one, its Mission's people and its
  Playbook run's people. A ticket an agent or the platform filed that neither names somebody for also names nobody
  known, whatever keys worded it since;
* **a Playbook's run**: the person who made the Playbook, the keys that made or changed it
  (``keys_behind_playbook``), and who started the run: the key, or the person its row records. A run its schedule,
  a webhook or an app's trigger started has no starter; any other run that records nobody names someone unknown;
* **a Mission**: the key that started it, else the person it was made for, and the keys that made or changed its
  plan (``mission_key_record.keys_behind_plan``);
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
PERSON_STARTER = "user:"  # handlers_social_plans._research_started_by's run of a person
STARTED_BY_A_WEBHOOK = frozenset({"webhook", "workspace_webhook"})  # api.workflow_recipes, api.webhooks
STARTED_BY_A_TRIGGER = "composio_trigger"  # api.composio
STARTED_BY_THE_WEEK = "socials_plan_research"  # services.socials_plan_research.WEEKLY_TRIGGER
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


def _unattended() -> FrozenSet[str]:
    """The ``triggered_by`` of a run nobody started by hand: its schedule's, a webhook's, an app's trigger's."""
    from modules.tools.discovery.dashboard_run_asker import STARTED_BY_ITS_SCHEDULE

    return frozenset({STARTED_BY_ITS_SCHEDULE, STARTED_BY_THE_WEEK, STARTED_BY_A_TRIGGER, *STARTED_BY_A_WEBHOOK})


def run_starter(run: Any) -> FrozenSet[str]:
    """Who started the run, as its row records them: the key, the person (an email, or ``user:<id>``), nobody for
    an unattended run (``_unattended``), and someone unknown for any other."""
    from services.watch_key_work import run_a_key_started

    if run_a_key_started(run):
        return _named((run.execution_metadata or {}).get(KEY_RUN_METADATA))
    started_by = str(run.triggered_by or "").strip()
    if "@" in started_by:
        return frozenset({started_by})
    if started_by.startswith(PERSON_STARTER):
        return _named(started_by[len(PERSON_STARTER):])
    return frozenset() if started_by in _unattended() else UNKNOWN


def run_people(db: Session, workspace_id: UUID, execution_id: Any) -> FrozenSet[str]:
    """The person who made the Playbook, the keys that made or changed it, and who started its run."""
    from core.models.core import RecipeExecution, WorkflowTemplate
    from services.key_work_marks import keys_behind_playbook

    run = (db.query(RecipeExecution).filter(RecipeExecution.execution_id == str(execution_id),
                                            RecipeExecution.workspace_id == workspace_id).first()
           if execution_id else None)
    playbook = None if run is None else (db.query(WorkflowTemplate).filter(
        WorkflowTemplate.id == run.recipe_id, WorkflowTemplate.workspace_id == workspace_id).first())
    if playbook is None:
        return UNKNOWN
    return _named(playbook.created_by_user_id) | keys_behind_playbook(playbook) | run_starter(run)


def mission_people(db: Session, workspace_id: UUID, run_id: Any) -> FrozenSet[str]:
    """The key that started the Mission, else the person it was made for (a bare number there is an agent's id), and
    the keys that made or changed its plan."""
    from core.models.orchestration import OrchestrationRun
    from services.mission_key_record import keys_behind_plan, memory_written_by

    row = (db.query(OrchestrationRun.created_by, OrchestrationRun.config)
           .filter(OrchestrationRun.id == UUID(str(run_id)), OrchestrationRun.workspace_id == workspace_id).first())
    if row is None:
        return UNKNOWN
    principal = memory_written_by(row[1])
    if principal is not None:
        return _named(principal) | keys_behind_plan(row[1])
    made_for = UNKNOWN if str(row[0] or "").isdigit() else _named(row[0])
    return made_for | keys_behind_plan(row[1])


def ticket_people(db: Session, workspace_id: UUID, ticket_id: Any) -> FrozenSet[str]:
    """Who filed the ticket, the keys that worded it, and its Mission's and its Playbook run's people (module
    docstring)."""
    from core.models.core import BoardTask
    from services.key_work_marks import keys_behind_ticket

    row = (db.query(BoardTask).filter(BoardTask.id == int(ticket_id), BoardTask.workspace_id == workspace_id)
           .first())
    if row is None:
        return UNKNOWN
    filed = row.created_by_type in (FILED_BY_A_PERSON, API_KEY_FILER)
    behind: FrozenSet[str] = frozenset()
    if row.orchestration_run_id is not None:
        behind |= mission_people(db, workspace_id, row.orchestration_run_id)
    its_run = playbook_run_of(row)
    if its_run is not None:
        behind |= run_people(db, workspace_id, its_run)
    nobody_asked = not filed and not behind - UNKNOWN  # the keys that worded it since did not file it
    filer = _named(row.created_by_id) if filed else frozenset()
    return filer | keys_behind_ticket(row) | behind | (UNKNOWN if nobody_asked else frozenset())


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


__all__ = ["mission_people", "people_of_the_work", "playbook_run_of", "run_people", "run_starter", "schedule_people",
           "ticket_people"]
