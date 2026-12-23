"""PRD-300 §5.4 (23 Dec 2026): the dashboards an agent on the workspace's own work may read.

An agent working a ticket, a Playbook, a Mission or a schedule has a manager's standing with the dashboards services
(``makers.MakerCaller``). For what it reads, lists, opens, drafts from, refreshes and changes, that standing reaches
only:

* a dashboard whose audience is the whole workspace (``AUDIENCE_WORKSPACE``), which every member may open anyway;
* a dashboard this agent made, as the audit row of its making names it (``audit.DASHBOARD_MADE``); a version it saved
  of someone else's dashboard does not make that dashboard its own.

A dashboard shown to managers alone is read by an agent only when a manager asks Auto for it in chat, where the
caller is that manager. A person's call and a server key's are not limited here. What an agent saves still waits for
a person's yes on a card (``modules.tools.discovery.dashboard_standing``), and one of a dashboard out of its reach is
refused before any card.

Every query is filtered by the caller's workspace. Nothing here writes.
"""
from __future__ import annotations

from typing import Any, FrozenSet, Iterable, List, Optional

from sqlalchemy.orm import Session

from core.models.dashboards import AUDIENCE_WORKSPACE, Dashboard
from core.workspaces.audit import AuditLog
from services.dashboards.audit import AUDIT_RESOURCE, DASHBOARD_MADE
from services.dashboards.makers import MAKER_AGENT, MAKER_KEY_IN_DETAILS, maker_of
from services.module_host.module_pages import PageCaller

MAKER_ID = "id"


def agent_of(caller: PageCaller) -> Optional[str]:
    """The id of the agent behind ``caller``; None for a person, a server key or nobody."""
    maker = maker_of(caller)
    return maker.id if maker is not None and maker.kind == MAKER_AGENT else None


def agents_own(db: Session, workspace_id: Any, agent_id: str) -> FrozenSet[str]:
    """The ids (as text) of the workspace's dashboards the agent made."""
    rows = (db.query(AuditLog.resource_id)
            .filter(AuditLog.workspace_id == workspace_id, AuditLog.resource_type == AUDIT_RESOURCE,
                    AuditLog.actor_type == MAKER_AGENT, AuditLog.action == DASHBOARD_MADE,
                    AuditLog.details[MAKER_KEY_IN_DETAILS][MAKER_ID].astext == str(agent_id))
            .distinct().all())
    return frozenset(str(resource_id) for (resource_id,) in rows)


def within_reach(db: Session, caller: PageCaller, dashboard: Dashboard) -> bool:
    """Whether the caller may read the dashboard as far as this module goes (module docstring)."""
    agent = agent_of(caller)
    if agent is None or dashboard.audience == AUDIENCE_WORKSPACE:
        return True
    return str(dashboard.id) in agents_own(db, dashboard.workspace_id, agent)


def reached(db: Session, caller: PageCaller, dashboards: Iterable[Dashboard]) -> List[Dashboard]:
    """Those of ``dashboards`` the caller may read, in their order; one query for an agent's own."""
    listed = list(dashboards)
    agent = agent_of(caller)
    if agent is None:
        return listed
    own = agents_own(db, caller.workspace_id, agent)
    return [dashboard for dashboard in listed if dashboard.audience == AUDIENCE_WORKSPACE or str(dashboard.id) in own]


__all__ = ["agent_of", "agents_own", "reached", "within_reach"]
