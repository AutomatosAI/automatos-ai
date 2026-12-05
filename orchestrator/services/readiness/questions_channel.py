"""PRD-293 US-212 — where Auto's questions go, and whether they would reach a connected channel.

Auto asks the people it works for through ``platform_notify_owner``
(``modules/tools/discovery/handlers_notifications.py``): a decision it needs, an approval, an urgent
escalation. The handler picks the channel in this order: the channel chosen for Auto's questions
(``settings.orchestrator.preferred_channel``, Settings' "Preferred Channel for Approvals"), else the
workspace's ``default_notification_channel``, else in the app. ``send_workspace_notification``
(``core/services/notification_service.py``) then sends to that platform, and the channel sender
(``channels/sender.py``) sends through the workspace's connection for it.

:func:`question_platform` follows the same steps, so the answer is the platform the send would use, or
None when the question stays in the app. :func:`reaches` is true when a driver serves that platform
and the sender has a route for it (a ``channel_connections`` row, or the older integrations settings),
and the row it would send through is connected (``status`` ``active``).
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from channels.drivers import UnknownPlatform, get_driver
from channels.sender import _route_for
from core.services.notification_service import _IN_PROCESS_CHANNELS

IN_APP = "in_app"
# Names notify_owner sends as no channel at all; the send then uses its own fallback platform.
NO_CHANNEL_NAMES = ("orchestrator", "direct")
FALLBACK_PLATFORM = "telegram"
# The name that stands for the workspace's default notification channel.
DEFAULT_ALIAS = "default"
CONNECTED = "active"

_SETTINGS = text("SELECT settings FROM workspaces WHERE id = CAST(:ws AS uuid)")
# The row the sender sends through: the first for the platform (channels/sender.py _load_connection).
_SENDING_ROW_STATUS = text(
    "SELECT status FROM channel_connections WHERE workspace_id = CAST(:ws AS uuid) AND platform = :platform "
    "ORDER BY created_at ASC LIMIT 1"
)


def workspace_settings(db: Session, workspace_id: UUID) -> Mapping[str, Any]:
    """The workspace's settings, or {} when it has none."""
    row = db.execute(_SETTINGS, {"ws": str(workspace_id)}).fetchone()
    settings = row.settings if row is not None else None
    if isinstance(settings, str):
        settings = json.loads(settings)
    return settings if isinstance(settings, Mapping) else {}


def _named(value: Any) -> str:
    return str(value).strip().lower() if value else ""


def question_platform(settings: Mapping[str, Any]) -> Optional[str]:
    """The platform a question from Auto is sent to, as notify_owner and the send choose it; None when
    it stays in the app."""
    orchestrator = settings.get("orchestrator")
    preferred = orchestrator.get("preferred_channel") if isinstance(orchestrator, Mapping) else None
    default_channel = settings.get("default_notification_channel")
    chosen = preferred or default_channel or IN_APP
    sent = None if chosen in NO_CHANNEL_NAMES else chosen
    platform = str(sent or FALLBACK_PLATFORM).strip().lower()
    if platform == DEFAULT_ALIAS:
        platform = _named(default_channel) or FALLBACK_PLATFORM
    return None if not platform or platform in _IN_PROCESS_CHANNELS else platform


def reaches(db: Session, workspace_id: UUID, platform: str) -> bool:
    """A send to ``platform`` would go through a connected channel of the workspace."""
    try:
        get_driver(platform)
    except UnknownPlatform:
        return False
    if _route_for(db, str(workspace_id), platform, None) is None:
        return False
    row = db.execute(_SENDING_ROW_STATUS, {"ws": str(workspace_id), "platform": platform}).fetchone()
    return row is None or row.status == CONNECTED  # no row: the sender uses the older integrations settings
