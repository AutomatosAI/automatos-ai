"""Who somebody is in a workspace, and whether an approval's ``from`` means them. Roles and groups are read when asked, so someone
who was taken off the workspace or out of a group, or given a smaller role, no longer counts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Dict, Iterable, List, Mapping, NamedTuple, Optional, Set
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.auth import person_groups
from core.models.core import User
from modules.policy.roles import workspace_has_permission
from services.push.recipients import roles_by_person
from services.workflow_engine.format.spec import ROLES

ROLE, PERSON, GROUP = "role", "person", "group"


class Members(NamedTuple):
    """Everyone in a workspace today: the roles of each, and the groups that their last sign-in had them in."""

    roles: Mapping[int, Set[str]]
    groups: Mapping[int, Collection[str]]


@dataclass(frozen=True)
class People:
    """The people of one workspace, and whom each ``person:`` address means in this step."""

    members: Members
    addresses: Mapping[str, Optional[int]]

    @property
    def roles(self) -> Mapping[int, Set[str]]:
        return self.members.roles

    def fits(self, person: int, source: str) -> bool:
        """Whether ``source`` (``role:admin``, ``person:sam@example.com``, ``group:Release managers``) means this person."""
        sort, _, name = source.partition(":")
        held = self.roles.get(person)
        if not held:
            return False
        if sort == PERSON:
            return self.addresses.get(name.lower()) == person
        if sort == GROUP:
            return name in self.members.groups.get(person, ())
        return any(role in ROLES[:ROLES.index(name) + 1] for role in held)

    def fits_any(self, person: int, sources: Iterable[str]) -> bool:
        return any(self.fits(person, one) for one in sources)

    def may(self, person: int, permission: str) -> bool:
        return any(workspace_has_permission(role, permission) for role in self.roles.get(person, ()))


def members_of(db: Session, workspace_id: UUID, person: Optional[int] = None) -> Members:
    """Everyone, or only ``person``."""
    roles = roles_by_person(db, workspace_id, person)
    return Members(roles, person_groups.by_person(db, roles))


def addresses_in(sources: Collection[str]) -> List[str]:
    return sorted({one.partition(":")[2].lower() for one in sources if one.startswith(f"{PERSON}:")})


def find(db: Session, workspace_id: UUID, addresses: Collection[str]) -> Dict[str, Optional[int]]:
    """The account behind each address, or None when nobody of this workspace has it."""
    if not addresses:
        return {}
    members = roles_by_person(db, workspace_id, None)
    rows = db.query(User.id, func.lower(User.email)).filter(func.lower(User.email).in_(list(addresses))).all()
    found = {email: number for number, email in rows if number in members}
    return {one: found.get(one) for one in addresses}


def names(db: Session, people: Collection[int]) -> Dict[int, str]:
    """What to call each person on screen."""
    if not people:
        return {}
    rows = db.query(User.id, User.name, User.email).filter(User.id.in_(list(people))).all()
    return {number: str(name or email) for number, name, email in rows}


def name_of(db: Session, person: Optional[int]) -> str:
    return names(db, [person]).get(person, "someone who has left") if person is not None else "someone who has left"


def subject_of(person: int) -> str:
    """How an approval row names a person (``services.board_consent.actor_ref``)."""
    return f"user:{person}"


def person_in(subject: Any) -> Optional[int]:
    kind, _, number = str(subject or "").partition(":")
    return int(number) if kind == "user" and number.isdigit() else None
