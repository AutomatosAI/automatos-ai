"""Which Composio apps an agent may use — one rule for what it can see and what
it can execute (F040).

An agent's app assignments decide: the ones switched on are its apps. An agent
with no assignment rows at all was never configured, and inherits every app its
workspace has connected (850+ tools; nobody assigns them one by one). An agent
whose assignments are all switched OFF was configured — to nothing — and
inherits nothing.

Before this, every site asked "does the agent have an ACTIVE assignment?" and
inherited when it did not, so switching an agent's last app off handed it every
app instead. Night 1: OPS had Gmail and Calendar switched off, and a ticket of
its sent mail through Gmail — the toggle that hid Gmail from the assistant did
not stop an agent using it. Six copies of the rule (the executor, the tool
registry, the tool router, the routing engine, the tool and hint services) now
ask this module.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from sqlalchemy import func, or_
from sqlalchemy.orm import Session


def _agent_in_workspace(db: Session, agent_id: Any, workspace_id: Any) -> bool:
    """Return True only when ``agent_id`` belongs to ``workspace_id`` (fail closed)."""
    if db is None or workspace_id is None:
        return False
    from core.models import Agent

    row = db.query(Agent.workspace_id).filter(Agent.id == agent_id).first()
    return row is not None and str(row[0]) == str(workspace_id)


def assignment_state(
    db: Session, agent_id: Any, *, workspace_id: Any = None,
) -> Tuple[Set[str], Set[str]]:
    """``(on, off)`` — the agent's EXTERNAL app names, upper-cased: the same rows
    every site lists as the agent's apps."""
    if workspace_id is not None and not _agent_in_workspace(db, agent_id, workspace_id):
        return set(), set()
    from core.models.composio_cache import AgentAppAssignment

    rows = (
        db.query(AgentAppAssignment.app_name, AgentAppAssignment.is_active)
        .filter(AgentAppAssignment.agent_id == agent_id, AgentAppAssignment.app_type == "EXTERNAL")
        .all()
    )
    on: Set[str] = set()
    off: Set[str] = set()
    for name, active in rows:
        key = str(name or "").upper().strip()
        if key:
            (on if active else off).add(key)
    return on, off - on


def inherits_workspace_apps(
    db: Session, agent_id: Any, *, workspace_id: Any = None,
) -> bool:
    """True only for an agent with no app assignments at all — switched on or off."""
    if workspace_id is not None and not _agent_in_workspace(db, agent_id, workspace_id):
        return False
    on, off = assignment_state(db, agent_id)
    return not on and not off


def app_access_mode(
    db: Session, agent_id: Any, *, workspace_id: Any = None,
) -> str:
    """PRD-318 US-302.4 (D1): ``'all'`` when the agent inherits every connected app, else ``'selected'``."""
    return "all" if inherits_workspace_apps(db, agent_id, workspace_id=workspace_id) else "selected"


def switched_off(
    db: Session, agent_id: Any, app_name: Any, *, workspace_id: Any = None,
) -> bool:
    """The operator switched this app off for this agent."""
    if workspace_id is not None and not _agent_in_workspace(db, agent_id, workspace_id):
        return False
    _, off = assignment_state(db, agent_id)
    return str(app_name or "").upper().strip() in off


def may_use_app(
    db: Session, agent_id: Any, app_name: Any, *, workspace_id: Any = None,
) -> bool:
    """Whether the agent may use this app: switched on for it, or any app for an agent with no assignment at all
    (the rule above). An app switched off, or not assigned to an agent with assignments, is not its."""
    if workspace_id is not None and not _agent_in_workspace(db, agent_id, workspace_id):
        return False
    on, off = assignment_state(db, agent_id)
    return str(app_name or "").upper().strip() in on or (not on and not off)


def _inheritable_by_app(
    db: Session,
    workspace_id: Any,
    normalized: List[str],
    *,
    alias: Optional[str],
    connection_inheritable: Optional[bool],
) -> Dict[str, bool]:
    """Resolve per-app whether ``via='all_apps'`` inheriting agents may use each app."""
    if connection_inheritable is False:
        return {app: False for app in normalized}
    if connection_inheritable is True:
        return {app: True for app in normalized}

    from core.models.composio import ComposioConnection, ComposioEntity

    rows = (
        db.query(
            ComposioConnection.app_name,
            ComposioConnection.alias,
            ComposioConnection.inheritable,
            ComposioConnection.scope_tier,
        )
        .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
        .filter(
            ComposioEntity.workspace_id == workspace_id,
            func.upper(ComposioConnection.app_name).in_(normalized),
            func.lower(ComposioConnection.status).in_(("active", "connected")),
        )
        .all()
    )
    by_app: Dict[str, List[Tuple[str, bool]]] = {}
    alias_norm = alias.strip().lower() if isinstance(alias, str) and alias.strip() else None
    for app_name, row_alias, row_inheritable, row_tier in rows:
        key = str(app_name or "").upper().strip()
        is_inh = bool(row_inheritable) and str(row_tier or "").lower() != "write_approved"
        by_app.setdefault(key, []).append((str(row_alias or "default").lower(), is_inh))

    result: Dict[str, bool] = {}
    for app in normalized:
        app_rows = by_app.get(app)
        if not app_rows:
            result[app] = False if alias_norm is not None else True
            continue
        if alias_norm is not None:
            matched = [is_inh for r_alias, is_inh in app_rows if r_alias == alias_norm]
            result[app] = all(matched) if matched else False
        else:
            result[app] = any(is_inh for _, is_inh in app_rows)
    return result


def _load_agent_assignment_maps(db: Session, agent_ids: List[int]) -> Tuple[Set[int], Dict[int, Set[str]]]:
    from core.models.composio_cache import AgentAppAssignment

    rows = (
        db.query(AgentAppAssignment.agent_id, AgentAppAssignment.app_name, AgentAppAssignment.is_active)
        .filter(AgentAppAssignment.agent_id.in_(agent_ids), AgentAppAssignment.app_type == "EXTERNAL")
        .all()
    )
    has_any_row: Set[int] = set()
    active_by_agent: Dict[int, Set[str]] = {}
    for row in rows:
        aid = int(row.agent_id)
        key = str(row.app_name or "").upper().strip()
        if not key:
            continue
        has_any_row.add(aid)
        if row.is_active:
            active_by_agent.setdefault(aid, set()).add(key)
    return has_any_row, active_by_agent


def agents_using_apps(
    db: Session,
    workspace_id: Any,
    app_names: Iterable[str],
    *,
    alias: Optional[str] = None,
    connection_inheritable: Optional[bool] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """PRD-318 US-302.1 — One function answering 'who can use this app' for each app in ``app_names``.

    Includes every active non-ephemeral workspace agent that either has the app switched on OR has no
    EXTERNAL assignment rows at all (so it inherits every connected app). IDEA-070 W2: inheriting
    agents (``via='all_apps'``) are excluded when ``connection_inheritable=False`` or for Track D
    ``inheritable=False`` aliases / apps with no inheritable active connection.
    """
    from core.agent_statuses import INACTIVE_AGENT_STATUSES
    from core.models import Agent

    normalized = sorted({str(a or "").upper().strip() for a in app_names if str(a or "").strip()})
    if not normalized or workspace_id is None:
        return {}

    excluded_statuses = sorted(set(INACTIVE_AGENT_STATUSES) | {"deleted"})
    in_use_agents = (
        db.query(Agent.id, Agent.name)
        .filter(
            Agent.workspace_id == workspace_id,
            Agent.agent_type != "ephemeral",
            or_(Agent.status.is_(None), func.lower(func.trim(Agent.status)).notin_(excluded_statuses)),
        )
        .all()
    )
    if not in_use_agents:
        return {app: [] for app in normalized}

    allow_inherit = _inheritable_by_app(
        db, workspace_id, normalized, alias=alias, connection_inheritable=connection_inheritable,
    )
    has_any_row, active_by_agent = _load_agent_assignment_maps(db, [int(a.id) for a in in_use_agents])
    sorted_agents = sorted(in_use_agents, key=lambda a: ((a.name or "").lower(), int(a.id)))
    out: Dict[str, List[Dict[str, Any]]] = {app: [] for app in normalized}
    for agent in sorted_agents:
        aid = int(agent.id)
        inherits = aid not in has_any_row
        active = active_by_agent.get(aid, set())
        for app in normalized:
            if app in active:
                out[app].append({"id": aid, "name": agent.name, "via": "assigned"})
            elif inherits and allow_inherit[app]:
                out[app].append({"id": aid, "name": agent.name, "via": "all_apps"})
    return out
