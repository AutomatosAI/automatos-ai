"""PRD-320 US-402 and US-403: turn on what the file says starts a workflow, and off again.

The file only says what could start it. A person turns that on, and each run starts in that person's name. So it stops when they may no
longer start runs, and neither they nor whoever saved the version counts as another person in its approvals. It goes with the version that
runs: when a later one starts at another time, that is when it starts. When a later one starts in another way, it has to be turned on again."""
from __future__ import annotations

import base64
import secrets
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core import editions
from core.credentials.encryption import get_encryption_service
from core.models.core import BoardTask
from core.models.workflow_definitions import WorkflowDefinition, WorkflowStart, WorkflowVersion
from core.workspaces.audit import AuditService
from services.workflow_engine import people, store
from services.workflow_engine.format import starting, times
from services.workflow_engine.marks import KEY
from services.workflow_engine.origin import module_is_off

MAY_START, MANAGE = "playbooks:execute", "workspace:manage"
SECRET_PREFIX, SECRET_BYTES = "whsec_", 32
NOT_IN_THIS_EDITION = "This edition starts no work because something came in from outside or moved on the board. A time can start it, or a person."
NONE_RUNS = "No version of this workflow may run yet."
HAS_LEFT = "Whoever turned it on has left, or may no longer start runs. Someone else has to turn it on."
ANOTHER_WAY = "The version that runs starts in another way than what was turned on. It has to be turned on again."
Starts = Mapping[str, Any]


class CannotTurnItOn(ValueError):
    """It was not turned on. The message says why."""


class NotOn(LookupError):
    """Nothing starts this workflow by itself."""


def on(db: Session, definition_id: UUID, *, lock: bool = False) -> Optional[WorkflowStart]:
    query = db.query(WorkflowStart).filter(WorkflowStart.definition_id == definition_id, WorkflowStart.turned_off_at.is_(None))
    return (query.with_for_update().populate_existing() if lock else query).first()


def starts_of(db: Session, found: WorkflowDefinition) -> Tuple[Optional[WorkflowVersion], Starts]:
    """The version that runs, and what its file says starts it."""
    runs = store.may_run(db, found)
    return runs, store.body_of(runs)["starts"] if runs else {"by": starting.HAND}


def forbidden(sort: str) -> bool:
    return sort in starting.OUTSIDE and not editions.current().allows_autonomous_webhook_triggers


def turn_on(db: Session, workspace_id: UUID, definition_id: UUID, *, by: int) -> Tuple[WorkflowStart, Optional[str]]:
    """The row, and for a signed call its secret, which is shown this once."""
    found, now = store.definition(db, workspace_id, definition_id, lock=True), datetime.now(timezone.utc)
    if (why := why_not(db, found, by)) is not None:
        raise CannotTurnItOn(why)
    starts, before = starts_of(db, found)[1], on(db, definition_id, lock=True)
    if before is not None:
        if before.sort == starts["by"] and _still_may(db, before):
            raise CannotTurnItOn("It is on already.")
        _off(db, found, before, by, now)
    secret = _new_secret() if starts["by"] == starting.WEBHOOK else None
    made = WorkflowStart(
        workspace_id=workspace_id, definition_id=definition_id, sort=starts["by"], turned_on_by=by, turned_on_at=now, looked_at=now,
        look_again_at=None if secret else now, seen=seen(db, workspace_id, starts["column"]) if starts["by"] == starting.TICKET else {},
        secret_encrypted=get_encryption_service().encrypt(secret) if secret else None)
    db.add(made)
    db.flush()
    _audit(db, found, made, "workflow_start:turned_on", by, starts)
    return made, secret


def why_not(db: Session, found: WorkflowDefinition, person: Optional[int]) -> Optional[str]:
    """Why this person may not turn it on now, apart from its being on already."""
    runs, starts = starts_of(db, found)
    if found.archived_at is not None:
        return f"{found.title} is archived. Restore it first."
    if runs is None:
        return NONE_RUNS
    if (off := module_is_off(db, found)) is not None:
        return off
    if starts["by"] == starting.HAND:
        return "Its file says that a person starts it, so there is nothing to turn on."
    if forbidden(starts["by"]):
        return NOT_IN_THIS_EDITION
    needs = MANAGE if starts["by"] == starting.WEBHOOK else MAY_START
    if person is None or not people.People(people.members_of(db, found.workspace_id), {}).may(person, needs):
        return "Only an owner or admin can let another system start runs." if needs == MANAGE else "Only someone who may start runs can turn it on."
    return None


def turn_off(db: Session, workspace_id: UUID, definition_id: UUID, *, by: int) -> WorkflowStart:
    found = store.definition(db, workspace_id, definition_id, lock=True)
    row = on(db, definition_id, lock=True)
    if row is None:
        raise NotOn("Nothing starts it by itself, so there is nothing to turn off.")
    return _off(db, found, row, by, datetime.now(timezone.utc))


def turn_off_with(db: Session, found: WorkflowDefinition, *, by: Optional[int]) -> None:
    """When the workflow itself is archived, or its module is turned off."""
    if (row := on(db, found.id, lock=True)) is not None:
        _off(db, found, row, by, datetime.now(timezone.utc))


def _off(db: Session, found: WorkflowDefinition, row: WorkflowStart, by: Optional[int], now: datetime) -> WorkflowStart:
    row.turned_off_at, row.turned_off_by, row.look_again_at, row.secret_encrypted = now, by, None, None
    db.flush()
    _audit(db, found, row, "workflow_start:turned_off", by, None)
    return row


def _audit(db: Session, found: WorkflowDefinition, row: WorkflowStart, action: str, by: Optional[int], starts: Optional[Starts]) -> None:
    AuditService(db).add(found.workspace_id, by, action, resource_type="workflow", resource_id=found.id, resource_name=found.title,
                         details={"start": str(row.id), "sort": row.sort, "turned_on_by": row.turned_on_by, **({"starts": dict(starts)} if starts else {})})


def _still_may(db: Session, row: WorkflowStart) -> bool:
    return may_still_start(db, row.workspace_id, row.turned_on_by)


def may_still_start(db: Session, workspace_id: UUID, person: Optional[int]) -> bool:
    return person is not None and people.People(people.members_of(db, workspace_id), {}).may(person, MAY_START)


def _new_secret() -> str:
    """As the open Standard Webhooks scheme writes one, so that any library for it can sign a call."""
    return SECRET_PREFIX + base64.b64encode(secrets.token_bytes(SECRET_BYTES)).decode()


def seen(db: Session, workspace_id: UUID, column: str) -> Dict[str, Any]:
    """The tickets that are in a column now. Those that a workflow's own run put on the board are not work that came in."""
    rows = db.query(BoardTask.id, BoardTask.planning_data).filter(BoardTask.workspace_id == workspace_id, BoardTask.status == column)
    return {"column": column, "tickets": sorted(row.id for row in rows if KEY not in (row.planning_data or {}))}


# --- for the screen ----------------------------------------------------------------------------------------------------------------

def view(db: Session, found: WorkflowDefinition, viewer: Optional[int]) -> Optional[Dict[str, Any]]:
    """What starts it by itself: whether that is on, since when and through whom, and why it started nothing. None when only a person does."""
    starts, row = starts_of(db, found)[1], on(db, found.id)
    if starts["by"] == starting.HAND and row is None:
        return None
    refused, problem = why_not(db, found, viewer), what_stops_it(db, row, starts) if row else None
    return {
        "sort": starts["by"], "says": starting.in_words(starts), "on": row is not None and problem is None, "problem": problem,
        "last_problem": {"why": row.problem, "at": row.problem_at} if row and row.problem else None,
        "turned_on_by": people.name_of(db, row.turned_on_by) if row else None, "turned_on_at": row.turned_on_at if row else None,
        "next": times.following(starts["at"], starts["zone"], datetime.now(timezone.utc)).at if row and not problem and starts["by"] == starting.SCHEDULE else None,
        "address": f"/api/workflow-calls/{row.id}" if row and row.sort == starting.WEBHOOK else None,
        "can_turn_on": refused is None and (row is None or problem is not None), "why_not": refused, "can_turn_off": row is not None,
    }


def what_stops_it(db: Session, row: WorkflowStart, starts: Starts) -> Optional[str]:
    """Why one that is on starts nothing any more."""
    if row.sort != starts["by"]:
        return ANOTHER_WAY
    if forbidden(row.sort):
        return NOT_IN_THIS_EDITION
    if (off := module_is_off(db, store.definition(db, row.workspace_id, row.definition_id))) is not None:
        return off
    return None if _still_may(db, row) else HAS_LEFT
