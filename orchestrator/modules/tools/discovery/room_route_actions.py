"""PRD-299 Wave 4: the actions written so every route has one, each in its class for a room's turn.

``modules.tools.discovery.room_reads`` classifies every platform action for a room's turn (PRD-289 section
5.6): allowed, allowed with its reads narrowed, or refused with its class's sentence. Wave 4's actions are
classified here, one class each, and ``room_reads`` takes each set into the class it names; the rule for
each class is written there, beside the class. ``ROUTE_READ_IN_A_LATER_RUN`` joins the reads a room's later
run may call: reads of the workspace's own rows that ask no outside service and wait for nothing.

Pure data: this file imports nothing from the app.
"""
from __future__ import annotations

from typing import FrozenSet

# joins room_reads.ALLOWED_IN_A_ROOM
ROUTE_ALLOWED: FrozenSet[str] = frozenset({
    "platform_analyze_playbook_execution", "platform_browse_marketplace_items",
    "platform_browse_marketplace_playbooks", "platform_browse_widget_marketplace",
    "platform_codegraph_delete_project", "platform_delete_deliverable", "platform_delete_social_post",
    "platform_read_dashboard_history",
    "platform_generate_document", "platform_get_agent_heartbeat_history", "platform_get_agent_mission_history",
    "platform_get_agent_org_chart", "platform_get_agent_usage", "platform_get_cost_projections",
    "platform_get_cost_recommendations", "platform_get_llm_summary", "platform_get_marketplace_item",
    "platform_get_marketplace_plugin", "platform_get_marketplace_widget", "platform_get_model_comparison",
    "platform_get_module", "platform_get_persona", "platform_get_playbook_stats",
    "platform_get_rag_feedback_stats", "platform_get_readiness", "platform_get_report_stats",
    "platform_get_site", "platform_get_skill", "platform_get_social_campaign",
    "platform_get_social_plan_insights", "platform_get_theme_settings", "platform_list_agent_heartbeats",
    "platform_list_heartbeat_results", "platform_list_marketplace_categories",
    "platform_list_marketplace_packages", "platform_list_marketplace_updates", "platform_list_memory_profiles",
    "platform_list_modules", "platform_list_personas", "platform_list_routing_rules", "platform_list_sites",
    "platform_list_social_campaigns", "platform_list_social_music", "platform_list_social_plans",
    "platform_list_social_voice_examples", "platform_list_teams", "platform_list_workspace_widgets",
    "platform_recommend_skills", "platform_remove_deliverable_from_knowledge", "platform_set_blog_post_status",
    "platform_set_social_post_campaign",
})

# joins room_reads.NARROWED_IN_A_ROOM
ROUTE_NARROWED: FrozenSet[str] = frozenset({
    "platform_graph_search_nodes", "platform_label_graph_community", "platform_search_social_sources",
})

# joins room_reads.STARTED_FROM_A_LIVE_TURN
ROUTE_LIVE_TURN_ONLY: FrozenSet[str] = frozenset()

# joins room_reads.KEPT_OUT_OF_A_ROOM
ROUTE_KEPT_OUT: FrozenSet[str] = frozenset({
    "platform_delete_end_user_memory", "platform_erase_end_user", "platform_record_end_user_consent",
    "platform_store_end_user_memory",
})

# joins room_reads.READS_ACROSS_THE_ROOM
ROUTE_READS_ACROSS: FrozenSet[str] = frozenset({
    "platform_browse_end_user_memories", "platform_get_archived_mission", "platform_get_mission_stats",
    "platform_list_archived_missions", "platform_list_mission_events", "platform_reprocess_all_documents",
    "platform_resume_end_user",
})

# joins room_reads.STARTS_WORK_ELSEWHERE
ROUTE_STARTS_ELSEWHERE: FrozenSet[str] = frozenset({
    "platform_build_knowledge_graph", "platform_create_social_plan", "platform_import_mission_plan",
    "platform_plan_intake_build", "platform_rerun_playbook_execution", "platform_run_agent_heartbeat",
    "platform_run_social_plan_research", "platform_scrape_intake_pages", "platform_set_social_plan_status",
})

# joins room_reads.KEPT_FOR_LATER_RUNS
ROUTE_KEPT_FOR_LATER: FrozenSet[str] = frozenset({
    "platform_cancel_playbook_execution", "platform_create_persona", "platform_create_site",
    "platform_create_social_campaign", "platform_delete_dashboard", "platform_delete_knowledge_graph",
    "platform_delete_mission", "platform_refresh_dashboard", "platform_restore_dashboard_version",
    "platform_update_dashboard",
    "platform_delete_persona", "platform_delete_social_plan", "platform_delete_social_topic",
    "platform_delete_task", "platform_import_knowledge_graph",
    "platform_install_marketplace_playbook", "platform_move_social_plan_slot",
    "platform_save_mission_as_playbook", "platform_set_agent_model_config", "platform_set_agent_persona",
    "platform_set_agent_plugins", "platform_set_social_post_photo", "platform_submit_marketplace_agent",
    "platform_submit_marketplace_playbook", "platform_uninstall_skill", "platform_update_intake_profile",
    "platform_update_persona", "platform_update_scheduled_task_status", "platform_update_site",
    "platform_update_social_campaign", "platform_update_social_plan", "platform_update_social_topic",
})

# joins room_reads.RUNS_ON_THE_WORKSPACE
ROUTE_ON_THE_WORKSPACE: FrozenSet[str] = frozenset({
    "platform_add_deliverable_to_knowledge",
})

# joins room_reads.READ_IN_A_LATER_RUN
ROUTE_READ_IN_A_LATER_RUN: FrozenSet[str] = frozenset({
    "platform_get_agent_heartbeat_history", "platform_get_agent_mission_history",
    "platform_get_agent_org_chart", "platform_get_agent_usage", "platform_get_cost_projections",
    "platform_get_cost_recommendations", "platform_get_llm_summary", "platform_get_model_comparison",
    "platform_get_playbook_stats", "platform_get_rag_feedback_stats", "platform_get_site", "platform_get_skill",
    "platform_get_social_campaign", "platform_get_theme_settings", "platform_graph_search_nodes",
    "platform_list_agent_heartbeats", "platform_list_memory_profiles", "platform_list_routing_rules",
    "platform_list_sites", "platform_list_social_campaigns", "platform_list_social_plans",
    "platform_list_social_voice_examples", "platform_list_teams", "platform_list_workspace_widgets",
    "platform_search_social_sources",
})

__all__ = [
    "ROUTE_ALLOWED", "ROUTE_KEPT_FOR_LATER", "ROUTE_KEPT_OUT", "ROUTE_LIVE_TURN_ONLY", "ROUTE_NARROWED",
    "ROUTE_ON_THE_WORKSPACE", "ROUTE_READS_ACROSS", "ROUTE_READ_IN_A_LATER_RUN", "ROUTE_STARTS_ELSEWHERE",
]
