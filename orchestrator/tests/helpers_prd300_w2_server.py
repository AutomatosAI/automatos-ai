"""Shared helpers for the PRD-300 Wave 2 server tests (§5.13; US-201 to US-205).

* ``username_of`` reads a person's display name as the helpers make people (``users.username``: they set no
  ``name``). ``leave`` makes a person's membership of a workspace inactive (a person who is gone).
* ``stored_counts`` counts what a workspace stores of dashboards: dashboards, their versions and their feed rows
  (the audit rows are counted apart).
* ``opened_rows`` lists the workspace's "opened" rows as ``(resource_id, user_id)``.
* ``NEW_ROUTES`` are the four routes Wave 2 adds, with a body each takes (or None).
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

from sqlalchemy import text

from services.dashboards import audit
from tests import helpers_prd300_dashboards as d

ONE = d.DASHBOARDS + "/{dashboard_id}"
NEW_ROUTES: Tuple[Tuple[str, str, Optional[dict]], ...] = (
    ("POST", d.DASHBOARDS + "/draft", {"document": d.document()}),
    ("GET", d.DASHBOARDS + "/starters", None),
    ("GET", ONE + "/versions/{version_id}", None),
    ("POST", ONE + "/versions/{version_id}/restore", {"note": "Back again"}),
)


def address(path: str, dashboard_id: Any, version_id: Any) -> str:
    """``path`` with its ids filled in."""
    return path.replace("{dashboard_id}", str(dashboard_id)).replace("{version_id}", str(version_id))


def username_of(db, pk: int) -> str:
    """The display name of a person the helpers made (they give no ``name``, so it is the username)."""
    return db.execute(text("SELECT username FROM users WHERE id = :id"), {"id": pk}).scalar_one()


def leave(db, ws, pk: int) -> None:
    """The person's membership of ``ws`` made inactive, committed: a person who is gone."""
    db.execute(text("UPDATE workspace_members SET is_active = FALSE "
                    "WHERE workspace_id = CAST(:ws AS uuid) AND user_id = :pk"), {"ws": str(ws), "pk": pk})
    db.commit()


def stored_counts(db, ws) -> Tuple[int, int, int]:
    """``(dashboards, dashboard versions, feed rows)`` the workspace stores."""
    db.expire_all()
    params = {"ws": str(ws)}
    return (
        db.execute(text("SELECT count(*) FROM dashboards WHERE workspace_id = CAST(:ws AS uuid)"), params).scalar(),
        db.execute(text("SELECT count(*) FROM page_documents WHERE workspace_id = CAST(:ws AS uuid) "
                        "AND owner_kind = 'dashboard'"), params).scalar(),
        db.execute(text("SELECT count(*) FROM dashboard_feed_values WHERE workspace_id = CAST(:ws AS uuid)"),
                   params).scalar(),
    )


def opened_rows(db, ws) -> List[Tuple[str, int]]:
    """``(resource_id, user_id)`` of the workspace's "opened" rows, oldest first."""
    db.expire_all()
    rows = db.execute(text("SELECT resource_id, user_id FROM audit_logs WHERE workspace_id = CAST(:ws AS uuid) "
                           "AND action = :action ORDER BY id"), {"ws": str(ws), "action": audit.DASHBOARD_OPENED})
    return [tuple(row) for row in rows]


def actions_of(db, ws) -> List[str]:
    """The actions of the workspace's dashboard audit rows, oldest first."""
    return [row[0] for row in d.audit_rows(db, ws)]
