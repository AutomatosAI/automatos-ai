"""PRD-300 §5.4, D11: one audit row for each act on a dashboard, in the act's own transaction.

The row's resource is the dashboard (type ``dashboard``, its id, its title as the name). Its details name the
versions the act touched and their status after it, and what else changed by name, never a document: a document
can hold the feeds' definitions, and an audit row is read by people who may not open the dashboard.

The acts of this wave: made, version saved, version waiting, approved, refused, title or audience changed,
deleted. A refresh asked and a feed tried come with the runtime.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.models.module_host import PageDocument
from core.workspaces.audit import AuditLog
from services.module_host.module_pages import PageCaller

AUDIT_RESOURCE = "dashboard"
ACTOR_PERSON = "user"

DASHBOARD_MADE = "dashboard:made"
VERSION_SAVED = "dashboard:version_saved"
VERSION_WAITING = "dashboard:version_waiting"
VERSION_APPROVED = "dashboard:version_approved"
VERSION_REFUSED = "dashboard:version_refused"
DASHBOARD_CHANGED = "dashboard:changed"
DASHBOARD_DELETED = "dashboard:deleted"
DASHBOARD_ACTIONS = (DASHBOARD_MADE, VERSION_SAVED, VERSION_WAITING, VERSION_APPROVED, VERSION_REFUSED,
                     DASHBOARD_CHANGED, DASHBOARD_DELETED)


def versions_named(rows: Iterable[PageDocument]) -> Dict[str, Any]:
    """``{"versions": [{"version", "status"}]}``: the versions an act touched, each with its status after it."""
    return {"versions": [{"version": str(row.id), "status": row.status} for row in rows]}


def audit(db: Session, caller: PageCaller, dashboard: Dashboard, action: str, details: Mapping[str, Any]) -> None:
    """Add the act's audit row to the caller's transaction: who, which dashboard, what, and ``details``."""
    db.add(AuditLog(workspace_id=dashboard.workspace_id, user_id=caller.user_id, actor_type=ACTOR_PERSON,
                    action=action, resource_type=AUDIT_RESOURCE, resource_id=str(dashboard.id),
                    resource_name=dashboard.title, details=dict(details)))


__all__ = [
    "AUDIT_RESOURCE", "DASHBOARD_ACTIONS", "DASHBOARD_CHANGED", "DASHBOARD_DELETED", "DASHBOARD_MADE",
    "VERSION_APPROVED", "VERSION_REFUSED", "VERSION_SAVED", "VERSION_WAITING", "audit", "versions_named",
]
