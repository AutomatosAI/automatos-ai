"""PRD-299 Wave 4 (section 5.7): the actions written so that every route has an action or a reason.

Each is defined in its own domain file; this module registers them all, and
``platform_actions.register_all_actions`` calls it once. They are Auto's and every agent's as well as a
server key's (``core.security.server_key_route_actions``).
"""
from __future__ import annotations

from modules.tools.discovery.action_registry import ActionRegistry
from modules.tools.discovery.actions_agent_config import register_agent_config_actions
from modules.tools.discovery.actions_agent_history import register_agent_history_actions
from modules.tools.discovery.actions_blog_status import register_blog_status_actions
from modules.tools.discovery.actions_board_task_delete import register_board_task_delete_actions
from modules.tools.discovery.actions_codegraph_delete import register_codegraph_delete_actions
from modules.tools.discovery.actions_deliverable_writes import register_deliverable_write_actions
from modules.tools.discovery.actions_document_generate import register_document_generate_actions
from modules.tools.discovery.actions_document_reprocess_all import register_document_reprocess_all_actions
from modules.tools.discovery.actions_end_users import register_end_user_actions
from modules.tools.discovery.actions_graph_search import register_graph_search_actions
from modules.tools.discovery.actions_graph_writes import register_graph_writes_actions
from modules.tools.discovery.actions_heartbeat_results import register_heartbeat_results_actions
from modules.tools.discovery.actions_heartbeats import register_heartbeat_actions
from modules.tools.discovery.actions_intake_profile import register_intake_profile_actions
from modules.tools.discovery.actions_llm_spend import register_llm_forecast_actions
from modules.tools.discovery.actions_llm_spend import register_llm_spend_actions
from modules.tools.discovery.actions_marketplace_catalogue import register_marketplace_catalogue_actions
from modules.tools.discovery.actions_marketplace_items import register_marketplace_items_actions
from modules.tools.discovery.actions_memory_profiles import register_memory_profile_actions
from modules.tools.discovery.actions_mission_playbook import register_mission_playbook_actions
from modules.tools.discovery.actions_mission_reads import register_mission_read_actions
from modules.tools.discovery.actions_mission_writes import register_mission_write_actions
from modules.tools.discovery.actions_module_reads import register_module_read_actions
from modules.tools.discovery.actions_personas import register_personas_actions
from modules.tools.discovery.actions_playbook_marketplace import register_playbook_marketplace_actions
from modules.tools.discovery.actions_playbook_reads import register_playbook_reads_actions
from modules.tools.discovery.actions_playbook_run_control import register_playbook_run_control_actions
from modules.tools.discovery.actions_rag_feedback import register_rag_feedback_actions
from modules.tools.discovery.actions_readiness import register_readiness_actions
from modules.tools.discovery.actions_report_stats import register_report_stats_actions
from modules.tools.discovery.actions_routing_rules import register_routing_rule_reads
from modules.tools.discovery.actions_scheduled_task_status import register_scheduled_task_status_actions
from modules.tools.discovery.actions_sites import register_sites_actions
from modules.tools.discovery.actions_skill_reads import register_skill_read_actions
from modules.tools.discovery.actions_skill_uninstall import register_skill_uninstall_actions
from modules.tools.discovery.actions_social_campaigns import register_social_campaign_actions
from modules.tools.discovery.actions_social_plans import register_social_plan_actions
from modules.tools.discovery.actions_social_post_tools import register_social_post_tool_actions
from modules.tools.discovery.actions_teams import register_teams_actions
from modules.tools.discovery.actions_template_deletes import register_template_delete_actions
from modules.tools.discovery.actions_theme_settings import register_theme_settings_actions
from modules.tools.discovery.actions_widget_marketplace import register_widget_marketplace_actions


def _register_first_half(registry: ActionRegistry) -> None:
    register_personas_actions(registry)
    register_agent_config_actions(registry)
    register_agent_history_actions(registry)
    register_teams_actions(registry)
    register_routing_rule_reads(registry)
    register_heartbeat_actions(registry)
    register_skill_uninstall_actions(registry)
    register_codegraph_delete_actions(registry)
    register_graph_search_actions(registry)
    register_graph_writes_actions(registry)
    register_deliverable_write_actions(registry)
    register_template_delete_actions(registry)
    register_document_reprocess_all_actions(registry)
    register_document_generate_actions(registry)
    register_marketplace_items_actions(registry)
    register_marketplace_catalogue_actions(registry)
    register_widget_marketplace_actions(registry)
    register_skill_read_actions(registry)
    register_module_read_actions(registry)
    register_end_user_actions(registry)
    register_memory_profile_actions(registry)


def _register_second_half(registry: ActionRegistry) -> None:
    register_scheduled_task_status_actions(registry)
    register_mission_write_actions(registry)
    register_mission_read_actions(registry)
    register_heartbeat_results_actions(registry)
    register_mission_playbook_actions(registry)
    register_report_stats_actions(registry)
    register_board_task_delete_actions(registry)
    register_playbook_reads_actions(registry)
    register_playbook_run_control_actions(registry)
    register_playbook_marketplace_actions(registry)
    register_llm_spend_actions(registry)
    register_llm_forecast_actions(registry)
    register_rag_feedback_actions(registry)
    register_sites_actions(registry)
    register_readiness_actions(registry)
    register_theme_settings_actions(registry)
    register_intake_profile_actions(registry)
    register_blog_status_actions(registry)
    register_social_plan_actions(registry)
    register_social_campaign_actions(registry)
    register_social_post_tool_actions(registry)


def register_route_actions(registry: ActionRegistry) -> None:
    """Register every wave 4 action."""
    _register_first_half(registry)
    _register_second_half(registry)


__all__ = ["register_route_actions"]
