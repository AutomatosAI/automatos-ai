"""PRD-299 wave 4: ``platform_update_scheduled_task_status``, a scheduled task paused or resumed.

The same service call ``PATCH /api/v1/scheduled-tasks/{task_id}/status`` and the pause and resume routes make
for a task that is no room's (``ScheduledTaskService.update_task_status``). ``cancelled`` is refused here, naming
``platform_cancel_scheduled_task``, which keeps its confirmation. A room's task and a person's follow-up answer
as a task that is not there (``room_schedules.NOT_FOUND``; the service's UPDATE skips a follow-up). A room's turn
never reaches it (``room_reads`` refuses the action there). Every caller is held to the state rule: a pause
needs an active task and a resume a paused one, so a task a person cancelled is never turned back on here
(``state_refusal``; the REST routes keep their own behaviour). On a person's chat turn a resume waits for
their click, as ``platform_schedule_task`` does, and a pause does not (``owner_only.RESUMES``). A server key's
call is held to its rule first (``scheduled_task_status_key_writes``).
"""
from __future__ import annotations

from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.scheduled_task_status_key_writes import (
    STATUS, TASK_ID, a_keys_status_set, state_refusal, status_refusal,
)


@a_keys_status_set  # PRD-299 wave 4: a server key's call meets its rule first
async def update_scheduled_task_status(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Pause a scheduled task (``paused``) or resume a paused one (``active``): ``{success, task_id, status}``."""
    from modules.tools.discovery.room_schedules import not_found
    from services.rooms.ids import task_number
    from services.rooms.later_work_changes import a_rooms_task
    from services.scheduled_task_service import ScheduledTaskService

    status, raw = params.get(STATUS), params.get(TASK_ID)
    said = status_refusal(status)
    if said:
        return {"success": False, "error": said}
    number = task_number(raw)
    if number is None or await run_in_threadpool(a_rooms_task, db, workspace_id, number):
        return not_found(raw)
    refused = await run_in_threadpool(state_refusal, db, workspace_id, number, status)
    if refused:
        return refused
    return await ScheduledTaskService(db, workspace_id).update_task_status(number, status)


__all__ = ["update_scheduled_task_status"]
