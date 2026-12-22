"""PRD-299 wave 4 (part missions-a): each new action's handler, wrapped as it runs, for the executor's table.

``platform_executor.PLATFORM_HANDLERS`` takes these in. Each handler carries its own wrappers (a server key's rule,
a Mission's card number), so the entries are the handlers as their modules define them.
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_mission_reads import (
    get_archived_mission, get_mission_stats, list_archived_missions, list_mission_events,
)
from modules.tools.discovery.handlers_mission_writes import delete_mission, import_mission_plan
from modules.tools.discovery.handlers_scheduled_task_status import update_scheduled_task_status

HANDLERS: Dict[str, Callable] = {
    "platform_update_scheduled_task_status": update_scheduled_task_status,
    "platform_delete_mission": delete_mission,
    "platform_import_mission_plan": import_mission_plan,
    "platform_list_archived_missions": list_archived_missions,
    "platform_get_archived_mission": get_archived_mission,
    "platform_get_mission_stats": get_mission_stats,
    "platform_list_mission_events": list_mission_events,
}

__all__ = ["HANDLERS"]
