"""PRD-300 §5.4 (23 Dec 2026): the people answerable for a version an agent saves on the workspace's own work.

Where the edition asks for approval, a version an agent saved waits for a manager, and since 23 Dec 2026 not for
one of the people behind it: they asked for it, so another owner or admin decides. Those people are:

* everyone the rows behind the work name (``dashboard_run_asker.people_asked``): who filed the ticket, worded it or
  let it run, the Playbook's editors and its run's starter, the Mission's and the schedule's person, a key's maker,
  and the writers of the lessons its run was given;
* whoever said yes on the card that let this very call run: the card resumed on its click, or the cards of the
  ticket the call is made on.

The server writes what the call was made on (``work_of_the_call``) into ``MAKER_WORK`` beside ``MAKER_PARAM``, and a
card keeps it, so its resume is judged on the same work. When a row cannot be read the list names someone unknown
(``makers.UNKNOWN_PERSON``), so the version can be refused or saved again, never approved.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, FrozenSet, Mapping, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.click_resume import RESUMED_GRANT
from modules.tools.discovery.dashboard_run_asker import SCHEDULED_TASK, people_asked
from services.dashboards.answerable import answerable
from services.dashboards.makers import UNKNOWN_PERSON

logger = logging.getLogger(__name__)

MAKER_WORK = "_dashboard_maker_work"
ACTION = "action"
TICKET_MARKS = ("board_task_id", "session_task_id")
WORK_MARKS = (*TICKET_MARKS, "playbook_execution_id", SCHEDULED_TASK)
FIELD_CONTEXT, RUN_ID = "field_context", "run_id"


def work_of_the_call(action: str, caller_context: Any) -> Dict[str, Any]:
    """What the call is made on, from the server's marks alone: its run's marks, its Mission run, the card it
    resumes and the action. A resumed card's call takes the work its card kept."""
    context = caller_context if isinstance(caller_context, Mapping) else {}
    kept = context.get(MAKER_WORK)
    if isinstance(kept, Mapping):
        resumed = {RESUMED_GRANT: context[RESUMED_GRANT]} if context.get(RESUMED_GRANT) is not None else {}
        return {**{key: value for key, value in kept.items() if key != RESUMED_GRANT}, **resumed, ACTION: action}
    marks = {key: context[key] for key in (*WORK_MARKS, RESUMED_GRANT) if context.get(key) is not None}
    field = context.get(FIELD_CONTEXT)
    run_id = field.get(RUN_ID) if isinstance(field, Mapping) else None
    mission = {FIELD_CONTEXT: {RUN_ID: str(run_id)}} if run_id else {}
    return {**marks, **mission, ACTION: action}


def _granted_by(rows: Any) -> FrozenSet[str]:
    """Whoever said yes on these cards, as ``key_work_marks.actors_name`` names them."""
    from services.key_work_marks import actors_name

    return frozenset(actors_name(row[0]) for row in rows if row[0])


def _said_yes(db: Session, workspace_id: UUID, work: Mapping[str, Any]) -> FrozenSet[str]:
    """Whoever said yes on the card this call resumes, and on the ticket's cards for this action."""
    from core.models.approval_grants import SUBJECT_TOOL_CALL, ApprovalGrant

    found: FrozenSet[str] = frozenset()
    grant = work.get(RESUMED_GRANT)
    if grant is not None and str(grant).isdigit():
        found |= _granted_by(db.query(ApprovalGrant.granted_by).filter(
            ApprovalGrant.id == int(grant), ApprovalGrant.workspace_id == workspace_id).all())
    ticket = next((work[key] for key in TICKET_MARKS if work.get(key) is not None), None)
    if ticket is not None and work.get(ACTION):
        found |= _granted_by(db.query(ApprovalGrant.granted_by).filter(
            ApprovalGrant.workspace_id == workspace_id, ApprovalGrant.subject_type == SUBJECT_TOOL_CALL,
            ApprovalGrant.tool_name == str(work[ACTION]), ApprovalGrant.granted_by.isnot(None),
            ApprovalGrant.details["board_task_id"].astext == str(ticket)).all())
    return found


def accountable_for_the_work(db: Session, workspace_id: Any, work: Any) -> Tuple[str, ...]:
    """The people answerable for what an agent saves on ``work`` (module docstring): ``users.id`` texts, sorted, with
    someone unknown when the work names no row, or one that cannot be read."""
    if not isinstance(work, Mapping) or workspace_id is None:
        return (UNKNOWN_PERSON,)
    workspace = UUID(str(workspace_id))
    names, whole = people_asked(db, workspace, work)
    try:
        with db.begin_nested():  # a failed read never poisons the caller's transaction
            said_yes = _said_yes(db, workspace, work)
    except Exception:
        logger.exception("[dashboards] could not read the cards of the work an agent is on")
        said_yes, whole = frozenset(), False
    people = set(answerable(db, workspace, names | said_yes))
    return tuple(sorted(people | (set() if whole else {UNKNOWN_PERSON})))


__all__ = ["ACTION", "MAKER_WORK", "WORK_MARKS", "accountable_for_the_work", "work_of_the_call"]
