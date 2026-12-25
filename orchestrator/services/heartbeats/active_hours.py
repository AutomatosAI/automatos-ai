"""The hours an agent's heartbeat runs in, for the calendar.

A heartbeat fires on its interval and runs only inside its active hours:
``HeartbeatService._is_within_active_hours`` decides that at each fire. The calendar shows
those hours ahead of time, so the same values are picked here the same way: with
``inherit_active_hours`` the workspace's (``settings.orchestrator.heartbeat``) come first,
then the heartbeat's own, then the defaults.
"""
from __future__ import annotations

from functools import cached_property
from typing import Any, Dict, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.workspaces import Workspace

DEFAULT_START, DEFAULT_END, DEFAULT_ZONE = "08:00", "20:00", "UTC"


class ActiveHours:
    """The active hours of one workspace's heartbeats, whose settings are read once, when first inherited."""

    def __init__(self, db: Session, workspace_id: UUID) -> None:
        self._db = db
        self._workspace_id = workspace_id

    @cached_property
    def _workspace_heartbeat(self) -> Dict[str, Any]:
        from services.heartbeats.orchestrator_schedule import saved_block

        row = self._db.query(Workspace.settings).filter(Workspace.id == self._workspace_id).first()
        return saved_block(row.settings) if row is not None else {}

    def of(self, heartbeat: Dict[str, Any]) -> Tuple[Dict[str, str], str]:
        """``({"start": "08:00", "end": "20:00"}, timezone)`` of an agent's heartbeat block."""
        inherited = self._workspace_heartbeat if heartbeat.get("inherit_active_hours") else {}

        def value(key: str, default: str) -> str:
            return inherited.get(key) or heartbeat.get(key) or default

        hours = {"start": value("active_hours_start", DEFAULT_START), "end": value("active_hours_end", DEFAULT_END)}
        return hours, value("timezone", DEFAULT_ZONE)
