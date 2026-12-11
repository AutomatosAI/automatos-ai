"""PRD-299 wave 4 (agents, second part): the handler of each new action, for the executor's table.

Each handler is given as it runs: the key reads and the key's rule are inside the handlers themselves
(``heartbeat_key_view``, ``mission_history_key_view``, ``agent_usage_key_view``, ``heartbeat_key_writes``,
``skill_uninstall_key_writes``).
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_agent_history import (
    get_agent_mission_history, get_agent_org_chart, get_agent_usage,
)
from modules.tools.discovery.handlers_heartbeats import (
    get_agent_heartbeat_history, list_agent_heartbeats, run_agent_heartbeat,
)
from modules.tools.discovery.handlers_routing_rules import list_routing_rules
from modules.tools.discovery.handlers_skill_uninstall import uninstall_skill
from modules.tools.discovery.handlers_teams import list_teams

HANDLERS: Dict[str, Callable] = {
    "platform_get_agent_org_chart": get_agent_org_chart,
    "platform_get_agent_mission_history": get_agent_mission_history,
    "platform_get_agent_usage": get_agent_usage,
    "platform_list_teams": list_teams,
    "platform_get_agent_heartbeat_history": get_agent_heartbeat_history,
    "platform_list_agent_heartbeats": list_agent_heartbeats,
    "platform_run_agent_heartbeat": run_agent_heartbeat,
    "platform_uninstall_skill": uninstall_skill,
    "platform_list_routing_rules": list_routing_rules,
}

__all__ = ["HANDLERS"]
