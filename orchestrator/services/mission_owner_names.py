"""Who started each Mission, by name (PRD-315 2.5).

``orchestration_runs.created_by`` holds an identifier: a person's sign-in id or email, an agent's number, a server
key's ``sdk:<id>``, or a word for the platform's own work. ``GET /api/missions`` adds ``created_by_name`` beside it,
so a list never has to print the identifier.

- a person reads as a room's member list shows them (``services.rooms.roster``): their name, else their username.
  One who is no longer active in the workspace, or whose account is gone, is a ``FORMER_MEMBER``;
- an agent of this workspace, or a system agent, reads by its name; a number that names none is a
  ``DELETED_AGENT``;
- a server key and the platform's own work read as plain words.

The names of a whole list are read at once: one read for each different person's id, then one read each for the
people active here, their names and the agents'.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence

from sqlalchemy import or_
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core.auth.clerk_person import clerk_person_row
from core.models.core import Agent, User
from services.rooms.roster import UNNAMED_AGENT, active_people, names_of

logger = logging.getLogger(__name__)

FORMER_MEMBER = "Former member"
DELETED_AGENT = "Deleted agent"
SERVER_KEY = "Server key"
THE_PLATFORM = "Auto"
NOT_RECORDED = "Not recorded"
SERVER_KEY_PREFIX = "sdk:"
# The words ``created_by`` holds when no person and no numbered agent started the Mission.
_WORDS = {
    "agent": UNNAMED_AGENT,
    "api_key": SERVER_KEY,
    "auto": THE_PLATFORM,
    "coordinator": THE_PLATFORM,
    "system": THE_PLATFORM,
    "unknown": NOT_RECORDED,
}


def _word_for(created_by: str) -> Optional[str]:
    """The plain word for a value that names no person and no numbered agent; None for one that does."""
    if created_by.startswith(SERVER_KEY_PREFIX):
        return SERVER_KEY
    return _WORDS.get(created_by.lower())


def _agent_names(db: Session, workspace_id: Any, numbers: FrozenSet[str]) -> Dict[str, str]:
    """Each agent number's name: the workspace's own agents and the platform's system agents."""
    if not numbers:
        return {}
    rows = db.query(Agent.id, Agent.name).filter(
        Agent.id.in_([int(number) for number in numbers]),
        or_(Agent.workspace_id == workspace_id, Agent.workspace_id.is_(None))).all()
    found = {str(row.id): row.name for row in rows}
    return {number: found.get(str(int(number))) or DELETED_AGENT for number in numbers}


def _user_pks(db: Session, people: FrozenSet[str]) -> Dict[str, int]:
    """``users.id`` for each sign-in id or email that names a person; one that names nobody is left out."""
    emails = [person for person in people if "@" in person]
    by_email = ({row.email: row.id for row in db.query(User.id, User.email).filter(User.email.in_(emails)).all()}
                if emails else {})
    by_sign_in = {person: clerk_person_row(db, person) for person in people if person not in by_email}
    return {**by_email, **{person: int(row[0]) for person, row in by_sign_in.items() if row}}


def _people_names(db: Session, workspace_id: Any, people: FrozenSet[str]) -> Dict[str, str]:
    """Each person's name as the workspace shows them now, or ``FORMER_MEMBER``."""
    if not people:
        return {}
    pks = _user_pks(db, people)
    active = active_people(db, workspace_id, pks.values())
    names, _ = names_of(db, active, ())
    return {person: names.get(pks.get(person)) or FORMER_MEMBER for person in people}


def owner_names(db: Session, workspace_id: Any, created_by: Iterable[Optional[str]]) -> Dict[str, str]:
    """``{created_by: name}`` for each different value given (empty ones skipped)."""
    values = frozenset(str(value) for value in created_by if value)
    words = {value: word for value in values if (word := _word_for(value)) is not None}
    numbers = frozenset(value for value in values if value not in words and value.isdecimal())
    people = values - numbers - frozenset(words)
    return {**words, **_agent_names(db, workspace_id, numbers), **_people_names(db, workspace_id, people)}


def with_owner_names(db: Session, workspace_id: Any, missions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``missions`` (rows as ``services.mission_view`` builds them), each with its ``created_by_name``.

    Names that cannot be read leave the list whole with ``created_by_name`` None: a list of Missions is not
    refused over a name."""
    try:
        names = owner_names(db, workspace_id, [mission.get("created_by") for mission in missions])
    except SQLAlchemyError:
        logger.exception("Could not read the Mission owners' names for workspace %s", workspace_id)
        names = {}
    return [{**mission, "created_by_name": names.get(str(mission.get("created_by")))} for mission in missions]


__all__ = ["DELETED_AGENT", "FORMER_MEMBER", "owner_names", "with_owner_names"]
