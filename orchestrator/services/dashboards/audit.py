"""PRD-300 §5.4, D11: one audit row for each act on a dashboard, in the act's own transaction.

The row's resource is the dashboard (type ``dashboard``, its id, its title as the name). Its details name the
versions the act touched and their status after it, and what else changed by name, never a document: a document
can hold the feeds' definitions, and an audit row is read by people who may not open the dashboard.

The acts of this wave: made, version saved, version waiting, approved, refused, title or audience changed,
deleted, refresh asked (on the dashboard) and feed tried (on no dashboard: its details name the source, the app
and the action, never a parameter's value or the answer). ``acts_since`` counts an act's rows in the last seconds,
by the database's clock: the once-a-minute refresh and the hourly limit of trials are read from them.
``maker_acts_since`` counts those server keys and agents made, all of them or one (the trials' shares, 23 Dec
2026). ``seconds_since_last`` says how long ago the newest of them was, so a refused refresh can say when to ask again.

Wave 2 (US-204, US-205): a version saved by going back names the version it came from (``restored_from``), and a
person's read of a dashboard writes "opened" at most once a UTC day (``opened_today``, one query on the index
``ix_audit_logs_workspace_created``, bound by the dashboard and the person).

An act of a server key or an agent (15 Dec 2026, ``makers``) has no ``users`` row: its ``actor_type`` is the maker's
kind and its details name the maker, which is where the history reads who saved what (``authors``).
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, Iterable, Mapping, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.dashboards import Dashboard
from core.models.module_host import PageDocument
from core.workspaces.audit import AuditLog
from services.dashboards.makers import MAKER_KEY_IN_DETAILS, MAKER_KINDS, Maker, maker_details, maker_of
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
REFRESH_ASKED = "dashboard:refresh_asked"
FEED_TRIED = "dashboard:feed_tried"
DASHBOARD_OPENED = "dashboard:opened"
DASHBOARD_ACTIONS = (DASHBOARD_MADE, VERSION_SAVED, VERSION_WAITING, VERSION_APPROVED, VERSION_REFUSED,
                     DASHBOARD_CHANGED, DASHBOARD_DELETED, REFRESH_ASKED, FEED_TRIED, DASHBOARD_OPENED)
RESTORED_FROM = "restored_from"
UTC_ZONE = "UTC"
DAY = "day"
EPOCH = "epoch"


def versions_named(rows: Iterable[PageDocument]) -> Dict[str, Any]:
    """``{"versions": [{"version", "status"}]}``: the versions an act touched, each with its status after it."""
    return {"versions": [{"version": str(row.id), "status": row.status} for row in rows]}


def _actor(caller: PageCaller, details: Mapping[str, Any]) -> Dict[str, Any]:
    """Who acted, as the audit row's columns, and its ``details`` with the maker named when a key or an agent did."""
    maker = maker_of(caller)
    if maker is None:
        return {"user_id": caller.user_id, "actor_type": ACTOR_PERSON, "details": dict(details)}
    return {"user_id": None, "actor_type": maker.kind, "details": {**details, **maker_details(maker)}}


def audit(db: Session, caller: PageCaller, dashboard: Dashboard, action: str, details: Mapping[str, Any]) -> None:
    """Add the act's audit row to the caller's transaction: who, which dashboard, what, and ``details``. A key's or an
    agent's row is flushed: the act's own answer reads its maker's name from it, before the caller commits."""
    db.add(AuditLog(workspace_id=dashboard.workspace_id, action=action, resource_type=AUDIT_RESOURCE,
                    resource_id=str(dashboard.id), resource_name=dashboard.title, **_actor(caller, details)))
    if maker_of(caller) is not None:
        db.flush()


def audit_workspace(db: Session, caller: PageCaller, action: str, details: Mapping[str, Any]) -> None:
    """Add an act's audit row that belongs to no one dashboard (a feed tried) to the caller's transaction."""
    db.add(AuditLog(workspace_id=caller.workspace_id, action=action, resource_type=AUDIT_RESOURCE,
                    **_actor(caller, details)))


def acts_since(db: Session, workspace_id: Any, action: str, seconds: int, resource_id: Optional[str] = None) -> int:
    """How many audit rows of ``action`` the workspace has (of ``resource_id`` when given) in the last
    ``seconds``, by the database's clock."""
    rows = db.query(func.count(AuditLog.id)).filter(
        AuditLog.workspace_id == workspace_id, AuditLog.action == action,
        AuditLog.created_at >= func.now() - timedelta(seconds=seconds))
    if resource_id is not None:
        rows = rows.filter(AuditLog.resource_id == resource_id)
    return int(rows.scalar() or 0)


def maker_acts_since(db: Session, workspace_id: Any, action: str, seconds: int, maker: Optional[Maker] = None) -> int:
    """How many audit rows of ``action`` server keys and agents made in the workspace in the last ``seconds``, by
    the database's clock; with ``maker``, that key's or agent's alone (its kind, and its id in the details)."""
    rows = db.query(func.count(AuditLog.id)).filter(
        AuditLog.workspace_id == workspace_id, AuditLog.action == action, AuditLog.actor_type.in_(MAKER_KINDS),
        AuditLog.created_at >= func.now() - timedelta(seconds=seconds))
    if maker is not None:
        rows = rows.filter(AuditLog.actor_type == maker.kind,
                           AuditLog.details[MAKER_KEY_IN_DETAILS]["id"].astext == str(maker.id))
    return int(rows.scalar() or 0)


def seconds_since_last(db: Session, workspace_id: Any, action: str, resource_id: str) -> Optional[float]:
    """How many seconds ago the newest audit row of ``action`` on ``resource_id`` was written, by the database's
    clock, or None when there is none."""
    age = (db.query(func.extract(EPOCH, func.now() - func.max(AuditLog.created_at)))
           .filter(AuditLog.workspace_id == workspace_id, AuditLog.action == action,
                   AuditLog.resource_id == resource_id)
           .scalar())
    return None if age is None else max(float(age), 0.0)


def opened_today(db: Session, caller: PageCaller, dashboard: Dashboard) -> bool:
    """Whether this person's "opened" row for the dashboard is already written this UTC day. One query: the
    workspace and the time bound use ``ix_audit_logs_workspace_created``; the dashboard and the person bind it.
    The bound is this UTC day's midnight as a moment (``timestamptz``): ``created_at`` is written by ``now()`` in
    the session's time zone, so Postgres reads it in that zone and the day is the UTC day whatever the zone."""
    start_of_day = func.timezone(UTC_ZONE, func.date_trunc(DAY, func.timezone(UTC_ZONE, func.now())))
    found = (db.query(AuditLog.id)
             .filter(AuditLog.workspace_id == dashboard.workspace_id, AuditLog.created_at >= start_of_day,
                     AuditLog.action == DASHBOARD_OPENED, AuditLog.resource_id == str(dashboard.id),
                     AuditLog.user_id == caller.user_id)
             .first())
    return found is not None


__all__ = [
    "AUDIT_RESOURCE", "DASHBOARD_ACTIONS", "DASHBOARD_CHANGED", "DASHBOARD_DELETED", "DASHBOARD_MADE",
    "DASHBOARD_OPENED", "FEED_TRIED", "REFRESH_ASKED", "RESTORED_FROM", "VERSION_APPROVED", "VERSION_REFUSED",
    "VERSION_SAVED", "VERSION_WAITING", "acts_since", "audit", "audit_workspace", "maker_acts_since", "opened_today",
    "seconds_since_last", "versions_named",
]
