"""PRD-290 US-204 — a ``maker`` field's value as a reader sees it: as stored, plus the names it points at.

A record's ``maker`` value is stored as ids (``written.maker_of``). When the routes and the record tools serve
records, ``with_names`` adds ``names: {"person": <display name or null>, "agent": <name or null>}`` to each maker
value they serve, read once for the whole page:

* a person's name is ``users.name`` (never the username, which can be an email address), and only for a person
  still active in the record's workspace (the permission gate's own rule, read for many people at once; every
  person on an edition with one person);
* an agent's name is ``agents.name``, only for an agent of the record's workspace.

Anything else stays null: the reader still has the ids. Nothing is written; the stored value is never changed.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Sequence, Tuple

from sqlalchemy.orm import Session

from core import editions
from core.auth import person as people
from core.models.core import Agent, User
from services.module_host.records.declared import RecordType
from services.module_host.records.fields import FIELD_MAKER, MAKER_AGENT, MAKER_PERSON

DATA_KEY = "data"
NAMES_KEY = "names"


def _maker_values(record_type: RecordType, answers: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Every maker value the answers serve."""
    names = [field.name for field in record_type.fields if field.type == FIELD_MAKER]
    return [answer[DATA_KEY][name] for answer in answers for name in names
            if isinstance(answer.get(DATA_KEY, {}).get(name), Mapping)]


def _ids(values: Iterable[Mapping[str, Any]], slot: str) -> List[int]:
    return sorted({value[slot] for value in values if isinstance(value.get(slot), int)})


def _active(db: Session, workspace_id: Any, user_ids: Sequence[int]) -> FrozenSet[int]:
    """Of ``user_ids``, the people active in the workspace; all of them on an edition with one person.

    On that edition the install has one person, so no other workspace's person can be named; every other
    edition asks the workspace's own membership."""
    if not user_ids or not editions.current().multi_person:
        return frozenset(user_ids)
    return people.who_may_open_workspace(db, user_ids, workspace_id)


def _names(db: Session, workspace_id: Any,
           values: Sequence[Mapping[str, Any]]) -> Tuple[Dict[int, str], Dict[int, str]]:
    """(person id to display name, agent id to name), within the workspace."""
    user_ids = sorted(_active(db, workspace_id, _ids(values, MAKER_PERSON)))
    agent_ids = _ids(values, MAKER_AGENT)
    persons = {row.id: row.name for row in db.query(User.id, User.name).filter(User.id.in_(user_ids)).all()
               if row.name} if user_ids else {}
    agents = {row.id: row.name for row in db.query(Agent.id, Agent.name)
              .filter(Agent.id.in_(agent_ids), Agent.workspace_id == workspace_id).all()
              if row.name} if agent_ids else {}
    return persons, agents


def _named(value: Any, persons: Mapping[int, str], agents: Mapping[int, str]) -> Any:
    if not isinstance(value, Mapping):
        return value
    return {**value, NAMES_KEY: {MAKER_PERSON: persons.get(value.get(MAKER_PERSON)),
                                 MAKER_AGENT: agents.get(value.get(MAKER_AGENT))}}


def with_names(db: Session, workspace_id: Any, record_type: RecordType,
               answers: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``answers`` (served records) with each maker value they serve named (module docstring). New dicts; a type
    with no maker field, or answers that serve none, read nothing."""
    values = _maker_values(record_type, answers)
    if not values:
        return list(answers)
    persons, agents = _names(db, workspace_id, values)
    makers = frozenset(field.name for field in record_type.fields if field.type == FIELD_MAKER)
    return [{**answer, DATA_KEY: {name: _named(value, persons, agents) if name in makers else value
                                  for name, value in answer[DATA_KEY].items()}}
            for answer in answers]


__all__ = ["NAMES_KEY", "with_names"]
