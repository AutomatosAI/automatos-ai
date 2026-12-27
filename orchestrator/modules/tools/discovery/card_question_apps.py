"""PRD-286 Wave 4 (US-401): what the approval card says for disconnecting an app.

``platform_disconnect_app`` waits for the person's click on its card (``owner_only``). The card
names the app and the agents of this workspace that have it assigned: they keep it and cannot
use it until it is connected again (``core.composio.workspace_apps.agents_by_app``, the agents
in use, read in the caller's workspace only).
"""
from __future__ import annotations

from typing import Any, Dict, List

from modules.tools.discovery.card_question_text import value_line

APP_LINE = "app: {app}, disconnected for the whole workspace"
ALIAS_LINE = "app: {app} (alias '{alias}'), disconnected for this workspace"
AGENTS_LINE = "agents that keep it assigned and cannot use it until it is connected again: {names}"
NO_AGENTS_LINE = "no agent has it assigned"


def disconnect_lines(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> List[str]:
    """The app (or named alias) the click disconnects, and every agent that can use it."""
    from core.composio.workspace_apps import agents_who_can_use_apps
    from modules.tools.discovery.handlers_connections import catalogue_name

    app = catalogue_name(db, str(params.get("app_name") or "").strip().upper())  # as the click will disconnect it
    if not app:
        return []
    alias = str(params.get("alias") or "").strip().lower() or None
    header = ALIAS_LINE.format(app=app, alias=alias) if alias else APP_LINE.format(app=app)
    names = [str(agent["name"]) for agent in agents_who_can_use_apps(db, workspace_id, [app]).get(app, [])]
    agents = AGENTS_LINE.format(names=", ".join(names)) if names else NO_AGENTS_LINE
    return [value_line(header), value_line(agents)]


__all__ = ["disconnect_lines"]
