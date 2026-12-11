"""PRD-300 §5.13 (US-201): the display names a dashboard's answers carry, never a person's id.

A name is read the way a room's member list reads one (``services.rooms.roster``): ``users.name``, else
``username``, for a person still active in the workspace (``roster.active_people``; everyone on a one-person
edition). A person who is gone, or a row that names nobody, has the name None.

``people_names`` reads the names of a whole list at once (the active check and the names: two queries, never one
for each row); ``name_in`` looks one up.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional

from sqlalchemy.orm import Session

from services.rooms.roster import active_people, names_of

Names = Mapping[int, Optional[str]]
NO_AGENTS: tuple = ()


def people_names(db: Session, workspace_id: Any, user_ids: Iterable[Optional[int]]) -> Dict[int, Optional[str]]:
    """``{users.id: display name or None}`` for each id given (Nones skipped), as the workspace shows them now."""
    wanted = frozenset(int(user_id) for user_id in user_ids if user_id is not None)
    if not wanted or workspace_id is None:
        return {}
    active = active_people(db, workspace_id, wanted)
    user_names, _ = names_of(db, active, NO_AGENTS)
    return {user_id: (user_names.get(user_id) if user_id in active else None) for user_id in wanted}


def name_in(names: Names, user_id: Optional[int]) -> Optional[str]:
    """The display name of ``user_id`` in ``names``, or None when it names nobody or the person is gone."""
    return names.get(int(user_id)) if user_id is not None else None


__all__ = ["Names", "name_in", "people_names"]
