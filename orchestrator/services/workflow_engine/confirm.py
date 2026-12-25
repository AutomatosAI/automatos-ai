"""PRD-320 US-307: a version that can change something outside runs only after a second person says that it may.

It is the same however the version arrived: on the picture, from Auto, as a file or from a load. And it is the same for a version
that takes the place of one that changes something, because leaving out what made it a change is how a file asks for less.

Each part of it has to be seen by somebody who did not write that part. So a yes counts for what others wrote since the last version
that may run, and never for one's own. One yes from someone who wrote none of it is enough. When two people wrote it, a yes from each
of them is enough too. Whoever wrote it is the person the draft was made for, and without a draft the person who saved it. Only a
person who is the only one here who may change workflows says it for themselves, and never on an organisation's own install. The
record then says that they did it alone."""
from __future__ import annotations

from datetime import datetime
from typing import Collection, List, Mapping, Optional

from sqlalchemy.orm import Session

from core import editions
from core.models.workflow_definitions import WorkflowDefinition, WorkflowVersion
from services.workflow_engine import people, words
from services.workflow_engine.format.graph import changes
from services.workflow_engine.format.spec import Body, Catalogue
from services.workflow_engine.people import Members, People

PERMISSION = "playbooks:update"
MANAGE = "workspace:manage"
LINK = "workflow"
YOU_WROTE_IT = "You wrote this version, so someone else has to say that it may run"
NOBODY_ELSE = "You wrote this version, and nobody else here may change workflows. An admin has to add someone who may"
NOT_ALLOWED = "Someone who may change workflows here has to say that it may run"
YOU_SAID_IT = "You have said yes. You wrote part of it, so someone else has to say it too"


class CannotConfirm(ValueError):
    """The version was not let through. The message says why."""


def changes_outside(body: Body, checks: Catalogue) -> bool:
    return any(changes(step, checks) for step in body["steps"])


def waits(saved: WorkflowVersion, body: Body, checks: Catalogue) -> bool:
    """Whether it may not run yet. Asked of today's checks, so a check that began to change things asks for a yes too."""
    return saved.confirmed_at is None and (saved.follows_changes or changes_outside(body, checks))


def writers_of(saved: WorkflowVersion) -> List[int]:
    return saved.writers or ([saved.saved_by] if saved.saved_by is not None else [])


def said_yes(saved: WorkflowVersion) -> List[int]:
    return [one["by"] for one in saved.yeses]


def let_run_by(saved: WorkflowVersion) -> List[int]:
    """Everyone whose yes it runs on, or nobody while it may not run."""
    return [] if saved.confirmed_at is None else said_yes(saved) or [one for one in [saved.confirmed_by] if one is not None]


def say_yes(saved: WorkflowVersion, wrote: Collection[int], members: Members, person: int, now: datetime) -> None:
    """Keep this yes, and let the version run once there are enough. An earlier one counts only while whoever gave it may still give it."""
    saved.yeses = [*saved.yeses, {"by": person, "at": now.isoformat()}]
    counts = set(said_yes(saved)) & set(_able(members))
    if is_alone(members, person) or all(counts - {one} for one in wrote):
        saved.confirmed_by, saved.confirmed_at = person, now


def _able(members: Members) -> List[int]:
    here = People(members, {})
    return sorted(person for person in members.roles if here.may(person, PERMISSION))


def is_alone(members: Members, person: Optional[int]) -> bool:
    """Whether they may say it for themselves."""
    return _able(members) == [person] and not editions.current().issues_sessions


def why_not(members: Members, saved: WorkflowVersion, wrote: Collection[int], person: Optional[int]) -> Optional[str]:
    """Why this person's yes does not count, or nothing when it does. ``wrote``: who wrote any of what has not run yet."""
    able = _able(members)
    if person not in able:
        return NOT_ALLOWED
    if person in said_yes(saved):
        return YOU_SAID_IT
    if set(wrote) != {person} or is_alone(members, person):
        return None
    return YOU_WROTE_IT if len(able) > 1 else NOBODY_ELSE


def ask(db: Session, found: WorkflowDefinition, saved: WorkflowVersion, wrote: Collection[int]) -> None:
    """Tell those whose yes is enough by itself, in the transaction that saves the version. In a workspace with admins, only them. When
    everyone wrote some of it, all of them."""
    members = people.members_of(db, found.workspace_id)
    able, here = _able(members), People(members, {})
    may = [person for person in able if person not in wrote] or [person for person in able if set(wrote) != {person}]
    told = [person for person in may if here.may(person, MANAGE)] or may
    people.put_in_the_bell(
        db, found.workspace_id, told, event="workflow_version", link=(LINK, found.id), title=f"{found.title}: version {saved.version} waits for a yes",
        message=f"{names_of(db, wrote)} wrote it. It can change something outside, or takes the place of a version that can, so somebody else has "
                "to look at it and say that it may run.")


def names_of(db: Session, some: Collection[int]) -> str:
    known = people.names(db, some)
    return words.listed([known.get(one, "someone who has left") for one in some]) if some else "Someone who has left"


def record(saved: WorkflowVersion, wrote: Collection[int], person: int, members: Members) -> Mapping[str, object]:
    """What the audit row says of a yes."""
    return {"version": saved.version, "digest": saved.digest, "written_by": sorted(wrote), "alone": is_alone(members, person) and set(wrote) == {person},
            "may_run_now": saved.confirmed_at is not None}


__all__ = ["CannotConfirm", "LINK", "ask", "changes_outside", "is_alone", "let_run_by", "names_of", "record", "said_yes", "say_yes", "waits", "why_not", "writers_of"]
