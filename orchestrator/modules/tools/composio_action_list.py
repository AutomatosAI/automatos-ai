"""The action names ``composio_execute`` is described with.

The tool runs any action of the apps the agent may use, by name, so its description lists some of
each app's actions. The list is read per app: an app with hundreds of actions takes no room from
the ones after it. Actions the workspace has switched off are never listed.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set

from sqlalchemy import func

logger = logging.getLogger(__name__)

ACTIONS_PER_APP = 10
DESCRIPTION_CHARS = 80


def with_available_actions(
    schema: Dict[str, Any], session: Any, agent_id: int, workspace_id: Optional[Any], trace_id: str,
) -> Dict[str, Any]:
    """``schema`` with the agent's available actions in its description. ``schema`` itself when the
    agent has no app, none of its apps has a stored action, or the list cannot be read (logged)."""
    try:
        app_names = _app_names(session, agent_id, workspace_id, trace_id)
        lines_by_app = _lines_by_app(session, workspace_id, app_names) if app_names else {}
    except Exception:
        logger.exception("[tool-trace %s] The actions of composio_execute could not be listed", trace_id)
        return schema
    if not lines_by_app:
        return schema
    listed: List[str] = []
    for app in sorted(lines_by_app):
        listed.append(f"\n{app} actions:")
        listed.extend(lines_by_app[app])
    logger.info(
        "[tool-trace %s] Enriched composio_execute with %d actions from %d apps",
        trace_id, sum(len(lines) for lines in lines_by_app.values()), len(lines_by_app),
    )
    description = schema["description"] + "\n\nAvailable actions (use exact action_name):" + "\n".join(listed)
    return {**schema, "description": description}


def _app_names(session: Any, agent_id: int, workspace_id: Optional[Any], trace_id: str) -> List[str]:
    """The agent's own apps, or every app its workspace has connected when it was never given any."""
    from core.composio.agent_apps import inherits_workspace_apps
    from core.models.composio_cache import AgentAppAssignment

    assignments = (
        session.query(AgentAppAssignment)
        .filter(
            AgentAppAssignment.agent_id == agent_id,
            AgentAppAssignment.is_active.is_(True),
            AgentAppAssignment.app_type == "EXTERNAL",
        )
        .all()
    )
    own = [row.app_name for row in assignments if row.app_name]
    # An agent whose apps are all switched off inherits nothing.
    if own or not workspace_id or not inherits_workspace_apps(session, agent_id):
        return own
    inherited = _connected_apps(session, workspace_id)
    if inherited:
        logger.info("[tool-trace %s] Agent %s inheriting %d workspace apps", trace_id, agent_id, len(inherited))
    return inherited


def _connected_apps(session: Any, workspace_id: Any) -> List[str]:
    from core.composio.entity_manager import EntityManager

    manager = EntityManager(session)
    entity = manager.get_entity_by_workspace(workspace_id)
    if not entity:
        return []
    return [
        (connection.get("app_name") or "").upper()
        for connection in manager.get_entity_connections(str(entity["id"]))
        if connection.get("status") == "active"
    ]


def _lines_by_app(session: Any, workspace_id: Optional[Any], app_names: List[str]) -> Dict[str, List[str]]:
    """The first ``ACTIONS_PER_APP`` actions of each app that are switched on, as description lines."""
    from core.composio.workspace_action_switches import disabled_actions_by_app, is_action_disabled

    switched_off: Dict[str, Set[str]] = (
        disabled_actions_by_app(session, workspace_id, app_names) if workspace_id else {}
    )
    # Read as many more per app as names are switched off, so that enough are left.
    spare = max((len(names) for names in switched_off.values()), default=0)
    lines: Dict[str, List[str]] = {}
    for app, action, description in _first_actions(session, app_names, ACTIONS_PER_APP + spare):
        app_upper = str(app or "").upper()
        if is_action_disabled(switched_off.get(app_upper, set()), app_upper, action):
            continue
        shown = lines.setdefault(app, [])
        if len(shown) < ACTIONS_PER_APP:
            shown.append(f"  - {action}: {(description or '')[:DESCRIPTION_CHARS]}")
    return lines


def _first_actions(session: Any, app_names: List[str], per_app: int) -> List[Any]:
    """``(app_name, action_name, description)`` of each app's first ``per_app`` actions, by display name."""
    from core.models.composio_cache import ComposioActionCache as Action

    place = func.row_number().over(
        partition_by=Action.app_name, order_by=(Action.display_name, Action.action_name),
    ).label("place")
    ranked = (
        session.query(Action.app_name, Action.action_name, Action.description, place)
        .filter(Action.app_name.in_(app_names))
        .subquery()
    )
    return (
        session.query(ranked.c.app_name, ranked.c.action_name, ranked.c.description)
        .filter(ranked.c.place <= per_app)
        .order_by(ranked.c.app_name, ranked.c.place)
        .all()
    )
