"""The Command Center calendar as one person reads it (PRD-289 §5.11).

``ActivityService.get_schedule`` lists the workspace's scheduled work. A room's scheduled task is on it only
for a member of its room (``services.rooms.later_work``), so the calendar route asks for it as the caller:
``ScheduleForReader`` is ``ActivityService`` with that one source, the scheduled tasks, read for ``reader_id``.
Every other source, and every caller without a person, is ``ActivityService`` as it is.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from services.activity_scheduled_task_items import scheduled_task_items
from services.activity_service import ActivityService


class ScheduleForReader(ActivityService):
    """``ActivityService`` whose scheduled tasks are those person ``reader_id`` may see."""

    def __init__(self, db: Session, workspace_id: UUID, reader_id: Optional[int]):
        super().__init__(db, workspace_id)
        self._reader_id = reader_id

    def _scheduled_task_items(self, now: datetime, horizon: datetime) -> List[Dict[str, Any]]:
        return scheduled_task_items(self.db, self.workspace_id, now, horizon, reader_id=self._reader_id)


__all__ = ["ScheduleForReader"]
