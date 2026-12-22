"""Connecting and disconnecting the shared Slack app, audited (PRD-314 §4.5, §5).

An audit record names who, the channel, the Slack workspace and, for a disconnect, whether Slack confirmed
the token was revoked; never the token. Each record joins the caller's transaction (``AuditService.add``), so
the change it records is committed with it or not at all.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from sqlalchemy.orm import Session

from channels.slack_app.tokens import waits_for_add_to_slack
from core.workspaces.audit import AuditService

CONNECTED = "channels:slack_connected"
DISCONNECTED = "channels:slack_disconnected"
REMOVED_IN_SLACK = "channels:slack_removed_in_slack"
RESOURCE = "channel"
ACTOR_PERSON = "user"
ACTOR_SYSTEM = "system"

REMOVE_IN_SLACK = (
    "Slack is disconnected here, but Slack did not confirm it. To finish, open your Slack workspace's "
    "Manage apps page, choose Automatos and press Remove App."
)


def disconnect_notice(config: Mapping[str, Any], *, revoked: bool) -> Optional[str]:
    """What the person still has to do in Slack; None when Slack confirmed, or had removed the app already."""
    return None if revoked or waits_for_add_to_slack(config) else REMOVE_IN_SLACK


def _record(db: Session, workspace_id: Any, user_pk: Optional[int], action: str, channel_id: Any,
            details: Mapping[str, Any]) -> None:
    AuditService(db).add(
        str(workspace_id), user_pk, action, resource_type=RESOURCE,
        resource_id=str(channel_id), details=dict(details),
        actor_type=ACTOR_PERSON if user_pk is not None else ACTOR_SYSTEM,
    )


def record_connect(db: Session, workspace_id: Any, user_pk: Optional[int], channel_id: Any, *, team_id: str,
                   reconnected: bool) -> None:
    """One record of a connect or a reconnect."""
    _record(db, workspace_id, user_pk, CONNECTED, channel_id, {"slack_team_id": team_id, "reconnected": reconnected})


def record_disconnect(db: Session, workspace_id: Any, user_pk: Optional[int], channel_id: Any, *,
                      revoked: bool) -> None:
    """One record of a disconnect made in Automatos."""
    _record(db, workspace_id, user_pk, DISCONNECTED, channel_id, {"revoked_at_slack": revoked})


def record_removed_in_slack(db: Session, workspace_id: Any, channel_id: Any, *, team_id: str, event: str) -> None:
    """One record of the app being removed, or its token revoked, in Slack: no Automatos person is behind it."""
    _record(db, workspace_id, None, REMOVED_IN_SLACK, channel_id, {"slack_team_id": team_id, "event": event})


__all__ = ["REMOVE_IN_SLACK", "disconnect_notice", "record_connect", "record_disconnect", "record_removed_in_slack"]
