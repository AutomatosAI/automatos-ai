"""PRD-300 §5.9: whether the work an agent is on was asked for by someone who may save a dashboard.

An agent has no role of its own. On a ticket, a Mission, a Playbook's run or a schedule it does what somebody asked
for, so its save of a dashboard is stored on the call only when that somebody could have made it: a workspace owner
or admin, read fresh, or a server key that is active and holds ``dashboards:write``. Anyone else's, and work that
does not record who asked, waits for a person's yes (``dashboard_standing.live_on_the_call``), as a delete does.

Who asked is read from the row the server's mark names, in the caller's workspace, never from the call:

Since 23 Dec 2026 the words a run takes from elsewhere count as well: whoever wrote a lesson the agent's run was
given from its other cards or the Playbook's, as the record written when its prompt was built names them
(``services.lesson_record``: a ticket's, a Playbook run's, a Mission run's), and whoever worded one of a Mission's
step cards (a send-back, a re-brief). Each person must be an owner or admin, and each key one that saves. Work with
no record (a run from before, or one whose prompt wrote none) is nobody's to ask for, and a Playbook's ticket is
its run's too: the run's editors and starter, and its record.

A server key that worded the work since counts as asking too (``services.key_work_marks``, and a Mission's record of
whose its plan is): each one must hold ``dashboards:write`` as well, so no other scope ever stands in for it. Since
23 Dec 2026 so does a person who worded a ticket or changed a Playbook's words or steps: each one must be an owner or
admin now, so an edit never puts someone else's words under a manager's asking.

* **a ticket** (an API run's or a Claude Code session's): the person or the key that filed it. One an agent or the
  platform filed is its Mission's or its Playbook run's when it belongs to one; else the person whose approval of
  the ticket let it run (on a one-person install, the owner's own word in chat or their schedule);
* **a Mission**: the key on its record, or the person it was made for;
* **a Playbook's run**: the key on its record, the person who pressed Run, or, when its schedule started it, the
  person who made the Playbook; a key that made the Playbook or changed it counts too;
* **a schedule**: the person or the key that set it.

A row that is missing, in another workspace or unreadable names nobody.

``people_asked`` walks the same rows to name everyone they hold (PRD-300 §5.4, 23 Dec 2026): each person and key
the check reads is kept and passes, so every branch is read; a row that cannot be read leaves the walk incomplete.
``dashboard_answerable`` turns them into the people a version the agent saves may not be approved by.
"""
from __future__ import annotations

import logging
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Callable, FrozenSet, Iterable, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import text

from core.auth import person as people
from core.auth.scopes import DASHBOARDS_WRITE
from core.auth.server_key_gate import API_KEY_FILER, KEY_RUN_METADATA
from services.lesson_record import recorded_writers
from services.key_work_marks import (
    KEY_PREFIX, keys_behind_playbook, keys_behind_ticket, people_behind_playbook, people_behind_ticket,
)

logger = logging.getLogger(__name__)

MANAGERS = ("owner", "admin")
FILED_BY_A_PERSON, FILED_BY_A_PLAYBOOK = "user", "recipe"
STARTED_BY_ITS_SCHEDULE = "cron_scheduler"  # services.playbook_scheduler's triggered_by
ACTOR_PREFIX, LANE_PREFIX = "user:", "lane:"  # services.board_consent's two actors
SCHEDULED_TASK = "scheduled_task_id"
SERVER_KEY = "server"
_SCHEDULE_MAKER = text("SELECT created_by_user_id FROM agent_scheduled_tasks "
                       "WHERE id = :id AND workspace_id = CAST(:ws AS uuid)")

_MayAsk = Callable[[Any, UUID, Any], bool]
_Record = Callable[[Any, UUID, Any], Optional[FrozenSet[str]]]
# While ``people_asked`` walks the rows: every person and key the check read, each one passing.
_NAMED: ContextVar[Optional[List[str]]] = ContextVar("dashboard_run_asker_named", default=None)


def _kept(name: Any) -> bool:
    """Keep ``name`` while ``people_asked`` walks the rows (True), else False: the check judges it."""
    named = _NAMED.get()
    if named is None:
        return False
    named.append(str(name or "").strip())
    return True


def _person_named(db: Any, name: str) -> Optional[people.Person]:
    """The person a row names by ``users.id``, by email or by Clerk user ID; None for an empty name."""
    if name.isdigit():
        return people.by_user_pk(int(name))
    if "@" not in name:
        return people.by_clerk_id(name) if name else None
    from core.models.core import User

    row = db.query(User.id).filter(User.email == name).order_by(User.id).first()
    return people.by_user_pk(int(row[0])) if row else None


def a_manager(db: Any, workspace_id: UUID, name: Any) -> bool:
    """Whether the person ``name`` names owns this workspace or is an active owner or admin of it now."""
    if _kept(name):
        return True
    person = _person_named(db, str(name or "").strip())
    return person is not None and people.owns_or_holds_role(db, person, workspace_id, MANAGERS)


def a_key_that_saves(db: Any, workspace_id: UUID, principal: Any) -> bool:
    """Whether the server key ``principal`` (``sdk:<id>``) names is active in this workspace and holds
    ``dashboards:write`` now."""
    from core.models.sdk_api_keys import SdkApiKey
    from modules.tools.execution.key_asks import key_id_of

    if _kept(principal):
        return True
    key_id = key_id_of(principal)
    if key_id is None:
        return False
    key = db.query(SdkApiKey).filter(SdkApiKey.id == key_id, SdkApiKey.workspace_id == workspace_id).first()
    if key is None or not key.is_active or key.key_type != SERVER_KEY:
        return False
    live = key.expires_at is None or key.expires_at > datetime.now(timezone.utc)
    return live and DASHBOARDS_WRITE in (key.permissions or [])


def _all_save(db: Any, workspace_id: UUID, principals: Iterable[str]) -> bool:
    """Whether every key named may save a dashboard; True when none is named."""
    return all(a_key_that_saves(db, workspace_id, principal) for principal in principals)


def _all_managers(db: Any, workspace_id: UUID, people: Iterable[str]) -> bool:
    """Whether every person named is an owner or admin of the workspace now; True when none is named."""
    return all(a_manager(db, workspace_id, person) for person in people)


def _let_run_by_a_manager(db: Any, workspace_id: UUID, ticket_id: int) -> bool:
    """Whether the latest approval that let the ticket run was an owner's or admin's, or their standing schedule's
    on a one-person install (``services.board_consent``)."""
    from core.models.approval_grants import KIND_APPROVAL, SUBJECT_BOARD_TASK, ApprovalGrant

    row = (db.query(ApprovalGrant.granted_by)
           .filter(ApprovalGrant.workspace_id == workspace_id, ApprovalGrant.subject_type == SUBJECT_BOARD_TASK,
                   ApprovalGrant.subject_id == str(ticket_id), ApprovalGrant.kind == KIND_APPROVAL,
                   ApprovalGrant.granted_by.isnot(None), ApprovalGrant.revoked_at.is_(None))
           .order_by(ApprovalGrant.id.desc()).first())
    actor = str(row[0]) if row else ""
    return actor.startswith(LANE_PREFIX) or (
        actor.startswith(ACTOR_PREFIX) and a_manager(db, workspace_id, actor[len(ACTOR_PREFIX):]))


def _ticket(db: Any, workspace_id: UUID, ticket_id: Any) -> bool:
    from core.models.core import BoardTask

    row = db.query(BoardTask).filter(BoardTask.id == int(ticket_id), BoardTask.workspace_id == workspace_id).first()
    if row is None or not _all_save(db, workspace_id, keys_behind_ticket(row)):
        return False
    if not _all_managers(db, workspace_id, people_behind_ticket(row)):
        return False
    its_run = playbook_run_of(row)
    if not _its_run_asked(db, workspace_id, its_run):
        return False  # a Playbook's ticket: its run's editors and starter too
    if row.created_by_type == API_KEY_FILER:
        return a_key_that_saves(db, workspace_id, row.created_by_id)
    if row.created_by_type == FILED_BY_A_PERSON:
        return a_manager(db, workspace_id, row.created_by_id)
    if row.orchestration_run_id is not None:
        return _mission(db, workspace_id, row.orchestration_run_id)
    if row.created_by_type == FILED_BY_A_PLAYBOOK:
        return its_run is not None or _playbook_run(db, workspace_id, row.source_id)
    return _let_run_by_a_manager(db, workspace_id, row.id)


def playbook_run_of(ticket: Any) -> Optional[str]:
    """The execution id of the Playbook run a ticket belongs to: its run's own card names it bare, a step's ticket
    as ``recipe:<execution id>:<step>``. ``""`` for a Playbook's ticket that names none; None for any other."""
    from services.run_cancel import PLAYBOOK_CARD, PLAYBOOK_STEP_PREFIX

    if getattr(ticket, "source_type", None) != PLAYBOOK_CARD:
        return None
    source = str(getattr(ticket, "source_id", None) or "").strip()
    if source.startswith(PLAYBOOK_STEP_PREFIX):
        rest = source[len(PLAYBOOK_STEP_PREFIX):]
        source = rest.rsplit(":", 1)[0] if ":" in rest else ""
    return source


def _its_run_asked(db: Any, workspace_id: UUID, its_run: Optional[str]) -> bool:
    """Whether a ticket's Playbook run (``playbook_run_of``) was asked for by a manager: True for a ticket that is
    no Playbook's, False for one whose run is not named."""
    return its_run is None or (bool(its_run) and _playbook_run(db, workspace_id, its_run))


def _mission(db: Any, workspace_id: UUID, run_id: Any) -> bool:
    from core.models.orchestration import OrchestrationRun
    from services.mission_key_record import keys_behind_plan, memory_written_by

    row = (db.query(OrchestrationRun.created_by, OrchestrationRun.config)
           .filter(OrchestrationRun.id == UUID(str(run_id)), OrchestrationRun.workspace_id == workspace_id).first())
    if row is None or not _all_save(db, workspace_id, keys_behind_plan(row[1])):
        return False
    if not _steps_worded_by_those_who_save(db, workspace_id, run_id):
        return False
    principal = memory_written_by(row[1])
    if principal is not None:
        return a_key_that_saves(db, workspace_id, principal)
    # A bare number there is an agent's id, never a person's (``mission_person.person_for_mission``).
    return not str(row[0] or "").isdigit() and a_manager(db, workspace_id, row[0])


def _steps_worded_by_those_who_save(db: Any, workspace_id: UUID, run_id: Any) -> bool:
    """Whether everyone who worded one of the Mission's step cards (a send-back, a re-brief, an edit) is a manager,
    and every key a key that saves."""
    from core.models.core import BoardTask

    cards = (db.query(BoardTask.planning_data, BoardTask.created_by_type, BoardTask.created_by_id)
             .filter(BoardTask.workspace_id == workspace_id, BoardTask.orchestration_run_id == UUID(str(run_id)))
             .all())
    return all(_all_save(db, workspace_id, keys_behind_ticket(card))
               and _all_managers(db, workspace_id, people_behind_ticket(card)) for card in cards)


def _writers_save(db: Any, workspace_id: UUID, writers: Optional[FrozenSet[str]]) -> bool:
    """Whether a run's record names its lessons' writers (``services.lesson_record``), and each person is a manager
    and each key one that saves. False with no record."""
    if writers is None:
        return False
    keys = {name for name in writers if name.startswith(KEY_PREFIX)}
    return _all_save(db, workspace_id, keys) and _all_managers(db, workspace_id, writers - keys)


def _run_record(db: Any, workspace_id: UUID, execution_id: Any) -> Optional[FrozenSet[str]]:
    """The record of a Playbook run's lessons' writers, from its ``execution_metadata``; None without one."""
    from core.models.core import RecipeExecution

    row = (db.query(RecipeExecution.execution_metadata)
           .filter(RecipeExecution.execution_id == str(execution_id), RecipeExecution.workspace_id == workspace_id)
           .first()) if execution_id else None
    return recorded_writers(row[0]) if row else None


def _ticket_record(db: Any, workspace_id: UUID, ticket_id: Any) -> Optional[FrozenSet[str]]:
    """The record of a ticket's run's lessons' writers, with its Playbook run's for a Playbook's ticket (which must
    have one); None when either is missing."""
    from core.models.core import BoardTask

    row = (db.query(BoardTask.planning_data, BoardTask.source_type, BoardTask.source_id)
           .filter(BoardTask.id == int(ticket_id), BoardTask.workspace_id == workspace_id).first())
    writers = recorded_writers(row.planning_data) if row is not None else None
    its_run = playbook_run_of(row) if row is not None else None
    if writers is None or its_run is None:
        return writers
    from_the_run = _run_record(db, workspace_id, its_run)
    return None if from_the_run is None else writers | from_the_run


def _mission_record(db: Any, workspace_id: UUID, run_id: Any) -> Optional[FrozenSet[str]]:
    """The record of a Mission's steps' lessons' writers, from its run's ``config``; None without one."""
    from core.models.orchestration import OrchestrationRun

    row = (db.query(OrchestrationRun.config)
           .filter(OrchestrationRun.id == UUID(str(run_id)), OrchestrationRun.workspace_id == workspace_id).first())
    return recorded_writers(row[0]) if row else None


def _no_lessons(db: Any, workspace_id: UUID, row_id: Any) -> FrozenSet[str]:
    """A schedule's run is given no lessons: nobody's words to read."""
    return frozenset()


def _playbook_run(db: Any, workspace_id: UUID, execution_id: Any) -> bool:
    from core.models.core import RecipeExecution, WorkflowTemplate
    from services.watch_key_work import run_a_key_started

    run = (db.query(RecipeExecution).filter(RecipeExecution.execution_id == str(execution_id),
                                            RecipeExecution.workspace_id == workspace_id).first())
    playbook = None if run is None else (db.query(WorkflowTemplate).filter(
        WorkflowTemplate.id == run.recipe_id, WorkflowTemplate.workspace_id == workspace_id).first())
    if playbook is None or not _all_save(db, workspace_id, keys_behind_playbook(playbook)):
        return False
    if not _all_managers(db, workspace_id, people_behind_playbook(playbook)):
        return False
    if run_a_key_started(run):
        return a_key_that_saves(db, workspace_id, (run.execution_metadata or {}).get(KEY_RUN_METADATA))
    if run.triggered_by == STARTED_BY_ITS_SCHEDULE:
        return a_manager(db, workspace_id, playbook.created_by_user_id)
    # Run's starter is the presser's email; every other word there (a trigger, a tool) names no person.
    return "@" in str(run.triggered_by or "") and a_manager(db, workspace_id, run.triggered_by)


def _schedule(db: Any, workspace_id: UUID, task_id: Any) -> bool:
    from services.scheduled_task_steps import made_by_a_key

    row = db.execute(_SCHEDULE_MAKER, {"id": int(task_id), "ws": str(workspace_id)}).first()
    maker = row[0] if row else None
    return (a_key_that_saves if made_by_a_key(maker) else a_manager)(db, workspace_id, maker)


# The server's marks of a run, in the order they are read: who asked for the work each one names, and the record of
# who wrote the lessons its run was given.
_ASKERS: tuple[tuple[str, _MayAsk, _Record], ...] = (
    ("board_task_id", _ticket, _ticket_record), ("session_task_id", _ticket, _ticket_record),
    ("playbook_execution_id", _playbook_run, _run_record), (SCHEDULED_TASK, _schedule, _no_lessons),
)


def asked_by_a_manager(db: Any, workspace_id: Any, context: Mapping[str, Any]) -> bool:
    """Whether the work ``context`` marks was asked for by someone who may save a dashboard (module docstring).
    False when the mark names no row or the row cannot be read: the call then asks a person."""
    field = context.get("field_context")
    run_id = field.get("run_id") if isinstance(field, Mapping) else None
    named = next(((ask, record, context[key]) for key, ask, record in _ASKERS if context.get(key)), None)
    ask, record, row_id = named or (_mission, _mission_record, run_id)
    if not row_id:
        return False
    try:
        with db.begin_nested():  # a failed read never poisons the caller's transaction
            workspace = UUID(str(workspace_id))
            return bool(ask(db, workspace, row_id)) and _writers_save(db, workspace, record(db, workspace, row_id))
    except Exception:
        logger.exception("[dashboards] could not read who asked for the work an agent is on")
        return False


def people_asked(db: Any, workspace_id: Any, context: Mapping[str, Any]) -> Tuple[FrozenSet[str], bool]:
    """Everyone the rows behind the work ``context`` marks name (module docstring), as they name them (a person's
    ``users.id``, email or Clerk user ID; a key's ``sdk:<id>``; a record's unknown writer), and whether every row
    was read."""
    named: List[str] = []
    token = _NAMED.set(named)
    try:
        whole = asked_by_a_manager(db, workspace_id, context)
    finally:
        _NAMED.reset(token)
    return frozenset(named), whole


__all__ = ["SCHEDULED_TASK", "a_key_that_saves", "a_manager", "asked_by_a_manager", "people_asked"]
