"""PRD-320 US-307: a version that can change something outside runs only after a second person says that it may.

It is the same however the version arrived: on the picture, from Auto, as a file or from a load. Whoever wrote it cannot say so.
Whoever wrote it is the person the draft was made for, or without a draft the person who saved it, so someone who saves what
another person wrote may be the second one. Only a person who is the only one here who may change workflows says it for themselves,
and never on an organisation's own install. The record then says that they did it alone."""
from __future__ import annotations

from typing import List, Mapping, Optional

from sqlalchemy.orm import Session

from core import editions
from core.models.workflow_definitions import WorkflowDefinition, WorkflowVersion
from services.workflow_engine import people
from services.workflow_engine.format.graph import changes
from services.workflow_engine.format.spec import Body, Catalogue
from services.workflow_engine.people import Members, People

PERMISSION = "playbooks:update"
MANAGE = "workspace:manage"
LINK = "workflow"
YOU_WROTE_IT = "You wrote this version, so someone else has to say that it may run"
NOBODY_ELSE = "You wrote this version, and nobody else here may change workflows. An admin has to add someone who may"
NOT_ALLOWED = "Someone who may change workflows here has to say that it may run"


class CannotConfirm(ValueError):
    """The version was not let through. The message says why."""


def changes_outside(body: Body, checks: Catalogue) -> bool:
    return any(changes(step, checks) for step in body["steps"])


def waits(saved: WorkflowVersion, body: Body, checks: Catalogue) -> bool:
    """Whether it may not run yet. Asked of today's checks, so a check that began to change things asks for a yes too."""
    return saved.confirmed_at is None and changes_outside(body, checks)


def writer_of(saved: WorkflowVersion) -> Optional[int]:
    return saved.written_by if saved.written_by is not None else saved.saved_by


def who_may(members: Members, saved: WorkflowVersion) -> List[int]:
    """Everyone whose yes would count. The writer is among them only when they are alone."""
    here = People(members, {})
    able = sorted(person for person in members.roles if here.may(person, PERMISSION))
    others = [person for person in able if person != writer_of(saved)]
    return others or ([] if editions.current().issues_sessions else able)


def why_not(members: Members, saved: WorkflowVersion, person: Optional[int]) -> Optional[str]:
    """Why this person's yes does not count, or nothing when it does."""
    may = who_may(members, saved)
    if person in may:
        return None
    if person is None or person != writer_of(saved):
        return NOT_ALLOWED
    return YOU_WROTE_IT if may else NOBODY_ELSE


def ask(db: Session, found: WorkflowDefinition, saved: WorkflowVersion) -> None:
    """Tell those who may say yes, in the transaction that saves the version. In a workspace with admins, only them."""
    members = people.members_of(db, found.workspace_id)
    may = [person for person in who_may(members, saved) if person != writer_of(saved)]
    here = People(members, {})
    told = [person for person in may if here.may(person, MANAGE)] or may
    author = people.name_of(db, writer_of(saved))
    people.put_in_the_bell(
        db, found.workspace_id, told, event="workflow_version", link=(LINK, found.id), title=f"{found.title}: version {saved.version} waits for a yes",
        message=f"{author} wrote it. It changes something outside, so somebody else has to look at it and say that it may run.")


def record(saved: WorkflowVersion, person: int) -> Mapping[str, object]:
    """What the audit row says of a yes."""
    return {"version": saved.version, "digest": saved.digest, "written_by": writer_of(saved), "alone": person == writer_of(saved)}


__all__ = ["CannotConfirm", "LINK", "ask", "changes_outside", "record", "waits", "who_may", "why_not", "writer_of"]
