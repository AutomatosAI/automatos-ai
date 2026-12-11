"""PRD-299 wave 4 (missions-b): this part's actions are registered as designed, and its handler table names a
handler for each of them and nothing else.

The registrations are read from a registry of the test's own (``_actions``, without the lazy load of every other
action), so the check is about this part's definitions alone.
"""
from __future__ import annotations

from modules.tools.discovery.action_registry import ActionRegistry
from modules.tools.discovery.actions_board_task_delete import register_board_task_delete_actions
from modules.tools.discovery.actions_heartbeat_results import register_heartbeat_results_actions
from modules.tools.discovery.actions_mission_playbook import register_mission_playbook_actions
from modules.tools.discovery.actions_report_stats import register_report_stats_actions
from modules.tools.discovery.route_handlers_missions_b import HANDLERS

# name: (category, permission_level, requires_confirmation, required parameters)
DESIGNED = {
    "platform_list_heartbeat_results": ("agents", "read", False, []),
    "platform_save_mission_as_playbook": ("playbooks", "write", False, ["mission_id", "name"]),
    "platform_get_report_stats": ("reports", "read", False, []),
    "platform_delete_task": ("tasks", "destructive", True, ["task_id"]),
}


def _registered():
    registry = ActionRegistry()
    for register in (register_heartbeat_results_actions, register_mission_playbook_actions,
                     register_report_stats_actions, register_board_task_delete_actions):
        register(registry)
    return registry._actions


def test_each_action_is_registered_as_designed():
    registered = _registered()
    assert set(registered) == set(DESIGNED)
    for name, (category, level, asks, required) in DESIGNED.items():
        action = registered[name]
        assert (action.category, action.permission_level, action.requires_confirmation) == (category, level, asks)
        assert action.parameters["required"] == required, name


def test_the_handler_table_names_each_action_and_nothing_else():
    assert set(HANDLERS) == set(DESIGNED)
    assert all(callable(handler) for handler in HANDLERS.values())


def test_platform_get_latest_report_takes_a_report_id():
    from modules.tools.discovery.actions_reports import register_report_actions

    registry = ActionRegistry()
    register_report_actions(registry)
    action = registry._actions["platform_get_latest_report"]
    assert "report_id" in action.parameters["properties"] and action.parameters["required"] == []
    assert "report_id" in action.description
