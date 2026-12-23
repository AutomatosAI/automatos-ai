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

from typing import Any, Dict, Iterable, List, Set, Tuple

from sqlalchemy import func, or_
from sqlalchemy.orm import Session


def assignment_state(db: Session, agent_id: Any) -> Tuple[Set[str], Set[str]]:
    """``(on, off)`` — the agent's EXTERNAL app names, upper-cased: the same rows
    every site lists as the agent's apps."""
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


def inherits_workspace_apps(db: Session, agent_id: Any) -> bool:
    """True only for an agent with no app assignments at all — switched on or off."""
    on, off = assignment_state(db, agent_id)
    return not on and not off


def app_access_mode(db: Session, agent_id: Any) -> str:
    """PRD-318 US-302.4 (D1): ``'all'`` when the agent inherits every connected app, else ``'selected'``."""
    return "all" if inherits_workspace_apps(db, agent_id) else "selected"


def switched_off(db: Session, agent_id: Any, app_name: Any) -> bool:
    """The operator switched this app off for this agent."""
    _, off = assignment_state(db, agent_id)
    return str(app_name or "").upper().strip() in off


def may_use_app(db: Session, agent_id: Any, app_name: Any) -> bool:
    """Whether the agent may use this app: switched on for it, or any app for an agent with no assignment at all
    (the rule above). An app switched off, or not assigned to an agent with assignments, is not its."""
    on, off = assignment_state(db, agent_id)
    return str(app_name or "").upper().strip() in on or (not on and not off)


def agents_using_apps(
    db: Session,
    workspace_id: Any,
    app_names: Iterable[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """PRD-318 US-302.1 — One function answering 'who can use this app' for each app in ``app_names``.

    Includes every active non-ephemeral workspace agent that either has the app switched on OR has no
    EXTERNAL assignment rows at all (so it inherits every connected app). Agents whose assignments are
    all switched off, or that have other apps ticked without this one, are excluded.
    """
    from core.agent_statuses import INACTIVE_AGENT_STATUSES
    from core.models import Agent
    from core.models.composio_cache import AgentAppAssignment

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

    agent_ids = [int(a.id) for a in in_use_agents]
    assignment_rows = (
        db.query(AgentAppAssignment.agent_id, AgentAppAssignment.app_name, AgentAppAssignment.is_active)
        .filter(AgentAppAssignment.agent_id.in_(agent_ids), AgentAppAssignment.app_type == "EXTERNAL")
        .all()
    )
    has_any_row: Set[int] = set()
    active_by_agent: Dict[int, Set[str]] = {}
    for row in assignment_rows:
        aid = int(row.agent_id)
        key = str(row.app_name or "").upper().strip()
        if not key:
            continue
        has_any_row.add(aid)
        if row.is_active:
            active_by_agent.setdefault(aid, set()).add(key)

    sorted_agents = sorted(in_use_agents, key=lambda a: ((a.name or "").lower(), int(a.id)))
    out: Dict[str, List[Dict[str, Any]]] = {app: [] for app in normalized}
    for agent in sorted_agents:
        aid = int(agent.id)
        inherits = aid not in has_any_row
        active = active_by_agent.get(aid, set())
        for app in normalized:
            if inherits or app in active:
                out[app].append({"id": aid, "name": agent.name, "via": "all_apps" if inherits else "assigned"})
    return out
