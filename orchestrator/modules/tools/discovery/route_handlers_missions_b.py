"""PRD-299 wave 4 (missions-b): the handlers of this part's new actions, each wrapped as it must run.

The platform executor's handler table takes these entries. Each handler carries its own wrappers: a server key's
view or rule (``heartbeat_results_key_view``, ``mission_playbook_key_writes``, ``key_ticket_deletes``) and, for
the board's Delete, the ticket by its number (``services.ticket_refs.by_ticket_number``).
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_board_task_delete import delete_task
from modules.tools.discovery.handlers_heartbeat_results import list_heartbeat_results
from modules.tools.discovery.handlers_mission_playbook import save_mission_as_playbook
from modules.tools.discovery.handlers_report_stats import get_report_stats

HANDLERS: Dict[str, Callable] = {
    "platform_list_heartbeat_results": list_heartbeat_results,
    "platform_save_mission_as_playbook": save_mission_as_playbook,
    "platform_get_report_stats": get_report_stats,
    "platform_delete_task": delete_task,
}

__all__ = ["HANDLERS"]
