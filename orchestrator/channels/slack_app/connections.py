"""The channel rows the shared Slack app answers for (PRD-314 §4.4, §4.5).

A row holds its Slack team in ``slack_team_id``, unique across every workspace
(``uq_channel_connections_slack_team``). A row made with a pasted token leaves it empty and is never touched
here. When Slack says the app was removed, the row stays (its default agent and trust setting are the
workspace's) but gives up its token and its team, so the team can be connected again, here or elsewhere.

``connection_for_team`` is the one query with no workspace in it: it runs only after Slack's signature on
the event passed, and answers which workspace the event is for.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from channels.slack_app.audit import record_connect
from channels.slack_app.oauth import SlackInstall
from channels.slack_app.tokens import (
    DEFAULT_TARGET_KEY,
    EDITABLE_KEYS,
    ENCRYPTED_TOKEN_KEY,
    has_token,
    is_shared_app,
    sealed_config,
)
from core.models.channels import ChannelConnection
from core.models.secret_set import secret_set_values

SLACK = "slack"
ACTIVE = "active"
INACTIVE = "inactive"
WEBHOOK_MODE = "webhook"
# metadata: when the token was issued to this row (epoch seconds). Only a connect or a reconnect writes it:
# ``last_verified`` moves on a Test too, and ``set_at`` on a change of the default channel.
INSTALLED_AT_KEY = "installed_at"
# Held until the transaction ends: one workspace's saves take turns, a save that makes a new row included.
_SAVE_TURN = text("SELECT pg_advisory_xact_lock(hashtext('slack:connect:' || :ws))")
TEAM_TAKEN = (
    "This Slack workspace is already connected to another Automatos workspace. Disconnect it there, or remove "
    "Automatos in Slack, then try again."
)


class SlackTeamTaken(ValueError):
    """The Slack team is connected to another Automatos workspace. The message does not name it."""

    def __init__(self) -> None:
        super().__init__(TEAM_TAKEN)


@dataclass(frozen=True)
class SavedConnection:
    """What the callback answers and the audit records."""

    channel_id: str
    team_id: str
    team_name: str
    reconnected: bool


def _mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _team_of(row: ChannelConnection) -> Optional[str]:
    """The team the row answers for, or last answered for."""
    return row.slack_team_id or _mapping(row.metadata_).get("team_id")


def _shared_rows(db: Session, workspace_id: Any) -> List[ChannelConnection]:
    """The workspace's shared-app rows as they are now, locked until the commit."""
    rows = (
        db.query(ChannelConnection)
        .filter(ChannelConnection.workspace_id == workspace_id, ChannelConnection.platform == SLACK)
        .order_by(ChannelConnection.created_at.asc())
        .populate_existing()
        .with_for_update()
        .all()
    )
    return [row for row in rows if is_shared_app(row.config)]


def _row_to_update(rows: List[ChannelConnection], team_id: str) -> Optional[ChannelConnection]:
    """The workspace's row for this team, else one Slack disconnected, else None (a new row)."""
    same_team = [row for row in rows if _team_of(row) == team_id]
    disconnected = [row for row in rows if not has_token(row.config)]
    held = [row for row in same_team if row.slack_team_id == team_id]
    return next(iter(held + same_team + disconnected), None)


def save_connection(db: Session, workspace_id: Any, install: SlackInstall, set_by: Optional[int]) -> SavedConnection:
    """Saves ``install`` as the workspace's connection to its Slack team, with its audit record, and commits
    both. The same team again
    updates its row and keeps its default agent, trust setting and default channel; a row used for another
    team keeps only its default agent, so the new team starts at the strict trust setting. Automatos's own
    messages go to the person who installed it until an admin sets a default channel; nobody who writes to
    the bot changes that. Raises
    ``SlackTeamTaken`` when another workspace holds the team, with nothing saved. Saves of one workspace
    take turns, so two installs finishing at once never pick the same row."""
    db.execute(_SAVE_TURN, {"ws": str(workspace_id)})
    found = _row_to_update(_shared_rows(db, workspace_id), install.team_id)
    row = found if found is not None else ChannelConnection(id=uuid4(), workspace_id=workspace_id, platform=SLACK)
    same_team = found is not None and _team_of(found) == install.team_id
    kept_config = {k: v for k, v in _mapping(row.config).items() if k in EDITABLE_KEYS} if same_team else {}
    kept_metadata = _mapping(row.metadata_) if same_team else {}

    now = datetime.now(timezone.utc)
    row.slack_team_id = install.team_id
    row.config = {**kept_config, **sealed_config(install.token)}
    row.metadata_ = {**kept_metadata, "team_id": install.team_id, "team": install.team_name,
                     "app_id": install.app_id, "user_id": install.bot_user_id, INSTALLED_AT_KEY: int(now.timestamp()),
                     DEFAULT_TARGET_KEY: install.installer_id or kept_metadata.get(DEFAULT_TARGET_KEY)}
    row.status, row.mode, row.webhook_url = ACTIVE, WEBHOOK_MODE, None
    row.last_error, row.last_verified = None, now
    stamp = secret_set_values(set_by)
    row.set_at, row.set_by = stamp["set_at"], stamp["set_by"]
    if found is None:
        db.add(row)
    saved = SavedConnection(str(row.id), install.team_id, install.team_name, reconnected=found is not None)
    try:
        db.flush()  # the unique team index refuses here, before anything else is written
    except IntegrityError:
        db.rollback()
        raise SlackTeamTaken() from None
    record_connect(db, workspace_id, set_by, saved.channel_id, team_id=saved.team_id, reconnected=saved.reconnected)
    db.commit()
    return saved


def connection_for_team(db: Session, team_id: str) -> Optional[ChannelConnection]:
    """The connection that answers for this Slack team, in whichever workspace. Only for an event whose
    signature passed."""
    return db.query(ChannelConnection).filter(ChannelConnection.slack_team_id == team_id).first()


def lock_for_removal(db: Session, row: ChannelConnection, team_id: str) -> Optional[ChannelConnection]:
    """The row as it is now, locked until the commit, so a reconnect finishing at the same moment is seen
    whole; None when it is gone or no longer answers for ``team_id``."""
    return (
        db.query(ChannelConnection)
        .filter(ChannelConnection.id == row.id, ChannelConnection.slack_team_id == team_id)
        .populate_existing()
        .with_for_update()
        .first()
    )


def connection_in_workspace(db: Session, workspace_id: Any, channel_id: Any) -> Optional[ChannelConnection]:
    """One shared-app connection of this workspace; None when it is gone or is not one."""
    row = db.query(ChannelConnection).filter(
        ChannelConnection.id == UUID(str(channel_id)), ChannelConnection.workspace_id == workspace_id,
        ChannelConnection.platform == SLACK,
    ).first()
    return row if row is not None and is_shared_app(row.config) else None


def working_connection(db: Session, workspace_id: Any, channel_id: Any, team_id: str) -> Optional[ChannelConnection]:
    """The connection work queued for ``team_id`` goes through: still there, not switched off, and still that
    team's. A row can be used for another Slack team while the work waits."""
    row = connection_in_workspace(db, workspace_id, channel_id)
    if row is None or row.status == INACTIVE or not team_id or row.slack_team_id != team_id:
        return None
    return row


def release(row: ChannelConnection) -> None:
    """Slack says the app is gone: the row gives up its token and its team and shows as disconnected. Its
    settings stay for a reconnect. Does not commit."""
    row.config = {k: v for k, v in _mapping(row.config).items() if k != ENCRYPTED_TOKEN_KEY}
    row.slack_team_id = None
    row.status = INACTIVE
    row.last_error = None


__all__ = [
    "SLACK", "INACTIVE", "INSTALLED_AT_KEY", "SavedConnection", "SlackTeamTaken", "TEAM_TAKEN", "connection_for_team",
    "connection_in_workspace", "lock_for_removal", "release", "save_connection",
    "working_connection",
]
