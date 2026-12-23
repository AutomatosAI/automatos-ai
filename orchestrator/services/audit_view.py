"""PRD-313 US-301: reading a workspace's audit log. One place says which rows a set of filters means, and how a row
is shown, for the Governance page (``api.governance``) and for what is exported.

The workspace is always the caller's own, given apart from the filters, so that no filter can reach another's rows.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Collection, Dict, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Query, Session

from core.models.core import Agent, User
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from core.workspaces.audit_actor import AGENT_ID
from core.workspaces.models import WorkspaceMember
from core.workspaces.owner import workspace_owner

# A long log is not counted to its end each time a page of it is read.
MAX_COUNTED = 10_000


@dataclass(frozen=True)
class Filters:
    action_prefix: Optional[str] = None
    actor_type: Optional[str] = None
    person: Optional[int] = None  # who did it, or for whom an agent did
    agent: Optional[int] = None  # the agent that did it
    resource_type: Optional[str] = None
    resource_id: Optional[str] = None  # what it was done to
    since: Optional[datetime] = None
    until: Optional[datetime] = None
    before: Optional[datetime] = None  # as ``until``, without the moment itself


def in_utc(given: datetime) -> datetime:
    """In UTC and with no time zone, as the column has it: the database would compare another in the time zone of its
    session. Raises ``OverflowError`` for a moment that no calendar has."""
    return given.astimezone(timezone.utc).replace(tzinfo=None) if given.tzinfo else given


def matching(db: Session, workspace_id: Any, filters: Filters) -> Query:
    """The workspace's rows that ``filters`` describe, newest first."""
    rows = db.query(AuditLog).filter(AuditLog.workspace_id == workspace_id)
    if filters.action_prefix:
        rows = rows.filter(AuditLog.action.startswith(filters.action_prefix, autoescape=True))
    for column, wanted in (
        (AuditLog.actor_type, filters.actor_type), (AuditLog.user_id, filters.person),
        (AuditLog.resource_type, filters.resource_type), (AuditLog.resource_id, filters.resource_id),
    ):
        if wanted not in (None, ""):
            rows = rows.filter(column == wanted)
    if filters.agent is not None:
        rows = rows.filter(AuditLog.details[AGENT_ID].astext == str(filters.agent))
    if filters.since is not None:
        rows = rows.filter(AuditLog.created_at >= filters.since)
    if filters.until is not None:
        rows = rows.filter(AuditLog.created_at <= filters.until)
    if filters.before is not None:
        rows = rows.filter(AuditLog.created_at < filters.before)
    return rows.order_by(AuditLog.created_at.desc(), AuditLog.id.desc())


def page(db: Session, workspace_id: Any, filters: Filters, limit: int, offset: int) -> Tuple[List[Dict[str, Any]], int]:
    """Some of the rows as they are shown, and how many there are, counted up to ``MAX_COUNTED`` + 1."""
    rows = matching(db, workspace_id, filters)
    total = rows.order_by(None).with_entities(AuditLog.id).limit(MAX_COUNTED + 1).count()
    return shown(db, workspace_id, rows.offset(offset).limit(limit).all()), total


def erased_beside(db: Session, workspace_id: Any, filters: Filters) -> int:
    """How many rows about the same kind of thing had their content erased. Which thing each was about went with it, so
    one thing's history cannot hold them, and says how many there are instead."""
    if not (filters.resource_type and filters.resource_id):
        return 0
    rows = matching(db, workspace_id, replace(filters, resource_id=None)).filter(AuditLog.content_erased.is_(True))
    return rows.order_by(None).with_entities(AuditLog.id).limit(MAX_COUNTED + 1).count()


def shown(db: Session, workspace_id: Any, rows: Sequence[AuditLog]) -> List[Dict[str, Any]]:
    """The rows with the names, as they are now, of the workspace's own people and agents in them. Somebody who is not
    one of its people, such as the operator of the install, is told apart and not named."""
    people = _people(db, workspace_id, {row.user_id for row in rows})
    agents = _agents(db, workspace_id, {_agent_of(row) for row in rows})
    return [{
        "id": row.id,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "actor_type": row.actor_type,
        "user_id": row.user_id,
        "person": people.get(row.user_id),
        "outsider": row.user_id is not None and row.user_id not in people,
        "agent": agents.get(_agent_of(row)),
        "action": row.action,
        "resource_type": row.resource_type,
        "resource_id": row.resource_id,
        "resource_name": row.resource_name,
        "details": row.details or {},
        "actor_erased": row.actor_erased,
        "content_erased": row.content_erased,
    } for row in rows]


def who(db: Session, workspace_id: Any) -> Dict[str, List[Dict[str, Any]]]:
    """The people and agents that the log can be filtered by: the members, those who left too, and the agents."""
    people = _people(db, workspace_id)
    agents = db.query(Agent.id, Agent.name).filter(Agent.workspace_id == workspace_id)
    return {"people": _by_name(people), "agents": _by_name(dict(row._tuple() for row in agents))}


def _by_name(names: Dict[int, str]) -> List[Dict[str, Any]]:
    return [{"id": each, "name": name} for each, name in sorted(names.items(), key=lambda pair: (pair[1] or "").lower())]


def _agent_of(row: AuditLog) -> Optional[int]:
    found = (row.details or {}).get(AGENT_ID)
    return int(found) if isinstance(found, int) or (isinstance(found, str) and found.isdecimal()) else None


def _people(db: Session, workspace_id: Any, ids: Optional[Collection[Optional[int]]] = None) -> Dict[int, str]:
    """The names of the workspace's owner and members, and of those who left: all, or those with one of ``ids``. The
    local edition's operator owns the workspace without being a member of it."""
    found = (db.query(User.id, User.name, User.email).join(WorkspaceMember, WorkspaceMember.user_id == User.id)
             .filter(WorkspaceMember.workspace_id == workspace_id))
    if ids is not None:
        found = found.filter(User.id.in_([each for each in ids if each is not None]))
    people = {person_id: name or email for person_id, name, email in found}
    owner = workspace_owner(db, db.get(Workspace, workspace_id))
    if owner is not None and (ids is None or owner.id in ids):
        people.setdefault(owner.id, owner.name or owner.email)
    return people


def _agents(db: Session, workspace_id: Any, ids: Iterable[Optional[int]]) -> Dict[int, str]:
    """By the workspace too: a row's details are not proof that the agent is the workspace's own."""
    wanted = [each for each in ids if each is not None]
    found = db.query(Agent.id, Agent.name).filter(Agent.id.in_(wanted), Agent.workspace_id == workspace_id) if wanted else ()
    return dict(row._tuple() for row in found)


__all__ = ["MAX_COUNTED", "Filters", "erased_beside", "in_utc", "matching", "page", "shown", "who"]
