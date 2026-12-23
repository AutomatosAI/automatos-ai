"""PRD-300 §5.13 (15 Dec 2026): the names of the keys and agents that made or changed a dashboard.

A person's act is read from ``users.id`` (``names``). A server key's or an agent's is read from its audit row, the
only place that names it (``makers``): nothing else in a dashboard's rows can, as neither has a ``users`` row.

``makers_of`` reads the acts of the dashboards asked about in one query, filtered by the workspace, and only when one
of them has a row that names no person (``nameless``), so a workspace whose dashboards people made pays nothing. An
audit row past the workspace's retention is gone, and its name with it: the dashboard then names nobody, and a
version of it that waits can be refused or saved again, as one with no known author always could.

Since 23 Dec 2026 a maker's audit row also names the people answerable for what it saves (``makers.ACCOUNTABLE``):
``Makers.answerable_for`` gives them for one version, empty when the row names none.

Nothing here writes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.workspaces.audit import AuditLog
from services.dashboards.audit import (
    AUDIT_RESOURCE, DASHBOARD_CHANGED, DASHBOARD_MADE, VERSION_SAVED, VERSION_WAITING,
)
from services.dashboards.makers import ACCOUNTABLE, MAKER_KEY_IN_DETAILS, MAKER_KINDS, shown_as

SAVES = (DASHBOARD_MADE, VERSION_SAVED, VERSION_WAITING)  # the acts that store a version, named last in their row
TOUCHES = (DASHBOARD_MADE, VERSION_SAVED, DASHBOARD_CHANGED)  # the acts that mark the dashboard changed


@dataclass(frozen=True)
class Makers:
    """The makers' names of one dashboard: who made it, who last changed it, and who saved each version."""

    made_by: Optional[str] = None
    changed_by: Optional[str] = None
    versions: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    answerable: Mapping[str, Tuple[str, ...]] = field(default_factory=lambda: MappingProxyType({}))

    def of_version(self, version_id: Any) -> Optional[str]:
        """The name of the maker that saved the version, or None when a person did, or nobody is recorded."""
        return self.versions.get(str(version_id))

    def answerable_for(self, version_id: Any) -> Tuple[str, ...]:
        """The people answerable for the version a maker saved (``users.id`` as text, or unknown); empty when its
        row names none, or a person saved it."""
        return self.answerable.get(str(version_id), ())


NO_MAKERS = Makers()


def nameless(dashboard: Dashboard) -> bool:
    """Whether the dashboard's own row names no person as its maker or as who last changed it."""
    return dashboard.created_by is None or dashboard.updated_by is None


def _saved_version(details: Mapping[str, Any]) -> Optional[str]:
    """The version an act stored: the last its audit row names (``versions.store_version`` answers it last)."""
    versions = details.get("versions")
    last = versions[-1] if isinstance(versions, list) and versions else None
    return str(last["version"]) if isinstance(last, Mapping) and last.get("version") else None


def _with_act(makers: Makers, action: str, details: Mapping[str, Any]) -> Makers:
    """``makers`` with one more act, later than every one before it."""
    maker = details.get(MAKER_KEY_IN_DETAILS)
    name = shown_as(maker.get("kind"), maker.get("name")) if isinstance(maker, Mapping) else None
    if name is None:
        return makers
    version = _saved_version(details) if action in SAVES else None
    return Makers(made_by=name if action == DASHBOARD_MADE else makers.made_by,
                  changed_by=name if action in TOUCHES else makers.changed_by,
                  versions={**makers.versions, version: name} if version else makers.versions,
                  answerable={**makers.answerable, version: _answerable(maker)} if version else makers.answerable)


def _answerable(maker: Mapping[str, Any]) -> Tuple[str, ...]:
    """The people an audit row's maker names as answerable for what it saved, as text."""
    named = maker.get(ACCOUNTABLE)
    return tuple(str(person) for person in named) if isinstance(named, list) else ()


def version_maker(db: Session, dashboard: Dashboard, version_id: Any) -> Optional[Tuple[str, str]]:
    """``(kind, id)`` of the key or the agent that saved one version of the dashboard, from the act's audit row; None
    when a person saved it, or nobody is recorded."""
    rows = (db.query(AuditLog.details)
            .filter(AuditLog.workspace_id == dashboard.workspace_id, AuditLog.resource_type == AUDIT_RESOURCE,
                    AuditLog.resource_id == str(dashboard.id), AuditLog.actor_type.in_(MAKER_KINDS),
                    AuditLog.action.in_(SAVES))
            .order_by(AuditLog.id).all())
    for (details,) in rows:
        maker = (details or {}).get(MAKER_KEY_IN_DETAILS)
        if isinstance(maker, Mapping) and _saved_version(details) == str(version_id):
            return str(maker.get("kind")), str(maker.get("id"))
    return None


def widens_on_approval(db: Session, dashboard: Dashboard, version_id: Any) -> Optional[str]:
    """The audience a waiting version asks to show the dashboard to once approved (``widening.WIDENS_TO`` on the act
    that saved it, 23 Dec 2026); None when it asks for none, or its row is gone."""
    from services.dashboards.widening import WIDENS_TO

    rows = (db.query(AuditLog.details)
            .filter(AuditLog.workspace_id == dashboard.workspace_id, AuditLog.resource_type == AUDIT_RESOURCE,
                    AuditLog.resource_id == str(dashboard.id), AuditLog.action == VERSION_WAITING)
            .order_by(AuditLog.id).all())
    for (details,) in rows:
        if isinstance(details, Mapping) and _saved_version(details) == str(version_id) and details.get(WIDENS_TO):
            return str(details[WIDENS_TO])
    return None


def makers_of(db: Session, workspace_id: Any, dashboard_ids: Iterable[Any]) -> Dict[str, Makers]:
    """``{dashboard id as text: Makers}`` for those of ``dashboard_ids`` a key or an agent acted on."""
    wanted = sorted({str(dashboard_id) for dashboard_id in dashboard_ids})
    if not wanted or workspace_id is None:
        return {}
    rows = (db.query(AuditLog.resource_id, AuditLog.action, AuditLog.details)
            .filter(AuditLog.workspace_id == workspace_id, AuditLog.resource_type == AUDIT_RESOURCE,
                    AuditLog.resource_id.in_(wanted), AuditLog.actor_type.in_(MAKER_KINDS),
                    AuditLog.action.in_((*SAVES, DASHBOARD_CHANGED)))
            .order_by(AuditLog.id).all())
    found: Dict[str, Makers] = {}
    for dashboard_id, action, details in rows:
        found[dashboard_id] = _with_act(found.get(dashboard_id, NO_MAKERS), action, details or {})
    return found


def makers_for(db: Session, dashboard: Dashboard, *nobodys: Any) -> Makers:
    """The makers of one dashboard, read only when its row, or one of ``nobodys`` (the ``created_by`` of versions
    about to be shown), names no person."""
    if not nameless(dashboard) and None not in nobodys:
        return NO_MAKERS
    return makers_of(db, dashboard.workspace_id, (dashboard.id,)).get(str(dashboard.id), NO_MAKERS)


__all__ = ["Makers", "NO_MAKERS", "makers_for", "makers_of", "nameless", "version_maker", "widens_on_approval"]
