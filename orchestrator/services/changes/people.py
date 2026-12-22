"""PRD-316: a person as another row names them, and what they are called.

A change records a person as ``users.id``. An approval card and a ticket record one by their sign-in id, which on a
local install is their email. ``person_behind`` reads any of the three, so a person who filed the ticket an agent
works on, or answered a card in the inbox, is the same person here.
"""
from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.orm import Session

from core.auth.clerk_person import clerk_person_row
from core.models.core import BoardTask, User

FILED_BY_A_PERSON = "user"


def person_behind(db: Session, said: Any) -> Optional[int]:
    """The ``users.id`` of the person ``said`` names, or None."""
    name = str(said or "").strip()
    if not name:
        return None
    if name.isdigit():
        return int(name)
    row = clerk_person_row(db, name)
    return int(row[0]) if row else db.query(User.id).filter(User.email == name).order_by(User.id).limit(1).scalar()


def filer_of(db: Session, task: BoardTask) -> Optional[int]:
    """The person who filed the ticket; None when an agent, a key or the platform did."""
    return person_behind(db, task.created_by_id) if task.created_by_type == FILED_BY_A_PERSON else None


def person_name(db: Session, user_pk: Optional[int]) -> Optional[str]:
    """What a person is called, or None when nobody is named."""
    row = db.query(User.name, User.email).filter(User.id == user_pk).first() if user_pk is not None else None
    return (row.name or row.email) if row is not None else None
