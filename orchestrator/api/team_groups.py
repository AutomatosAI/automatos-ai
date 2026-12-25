"""PRD-320 US-301: the groups that people's sign-ins had them in (``GET /api/workspaces/{id}/team/groups``).

An approval in a workflow can be for a group of the organisation's identity provider. Here an admin of the workspace sees each
group, who of the workspace is in it, and when each person's groups were last read: a change at the provider counts from their next
sign-in. It reads only. Groups are changed at the provider.

404 unless the edition issues sessions (enterprise), as the other routes of that sign-in (``api.team_waiting``)."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from api.auth_sessions import _sessions_issued
from api.team_waiting import WAITING_PERMISSION, _usable_workspace
from core.auth import person_groups
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.models.core import User
from core.models.person_groups import PersonGroups
from services.push.recipients import roles_by_person

router = APIRouter(prefix="/api/workspaces/{workspace_id}/team", tags=["team"], dependencies=[Depends(_sessions_issued)])


@router.get("/groups", dependencies=[Depends(require_workspace_permission(WAITING_PERMISSION))])
def list_groups(workspace_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """``read`` is false when the install keeps no groups. A group that does not count is from a provider used before this one."""
    workspace = _usable_workspace(db, workspace_id)
    if not person_groups.are_read():
        return {"read": False, "groups": [], "people": []}
    here = roles_by_person(db, workspace, None)
    rows = person_groups.rows_of(db, here)
    return {"read": True, "groups": _groups(rows), "people": _people(db, here, rows)}


def _groups(rows: List[PersonGroups]) -> List[Dict[str, Any]]:
    members: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    counts = {row.issuer: person_groups.counts(row) for row in rows}
    for row in rows:
        for name in row.names:
            members[(name, row.issuer)].append(row.user_id)
    return [{"name": name, "provider": issuer, "counts": counts[issuer], "people": members[(name, issuer)]}
            for name, issuer in sorted(members, key=lambda one: (not counts[one[1]], one[0].lower(), one))]


def _people(db: Session, here: Any, rows: List[PersonGroups]) -> List[Dict[str, Any]]:
    """Everyone in the workspace. ``read_at`` is empty for somebody who has not signed in since groups are kept."""
    read = {row.user_id: row for row in rows if person_groups.counts(row)}
    found = db.query(User.id, User.name, User.email).filter(User.id.in_(list(here))).order_by(User.name, User.id)
    return [{"user_id": one.id, "name": one.name, "email": one.email, "read_at": getattr(read.get(one.id), "read_at", None),
             "sent": getattr(read.get(one.id), "sent", None)} for one in found]


__all__ = ["router"]
