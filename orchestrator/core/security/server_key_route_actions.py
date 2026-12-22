"""PRD-299 Wave 4 (section 5.7): the actions written so that every route has an action or a reason.

Wave 4 closed the route list: each backend route that had neither an offered action nor a reason got an
action here, or a reason in ``contracts/mcp-route-parity.json``. This file holds those actions for a server
key, as ``core.security.server_key_actions`` holds the earlier ones, and that file takes them in:

- ``ROUTE_SCOPE_OF``: the scope that allows each (D7: the action's own category, ``:read`` for a read and
  ``:write`` for anything else). Every one is offered under that scope;
- ``ROUTE_WAITS_FOR_A_PERSON``: those that wait for a person on a key's turn though the registry asks no
  confirmation of an agent (section 5.5: what installs, deletes, publishes, spends or sets work running);
- ``ROUTE_WAITS_WHEN_ITS_CALL_SAYS``: those that wait only for what a person must see first, judged per call
  by the category's own module (``modules/tools/execution/key_waits.py``);
- ``LIVE_ON_A_KEYS_CALL``: those that ask a person in a chat and run on a key's call all the same. A closed list,
  each the owner's own decision (PRD-300, 15 Dec 2026: a key's save of a dashboard is shown at once).

Pure data and one pure function: this file imports nothing from the app.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Dict, FrozenSet, Mapping, Tuple

ROUTE_SCOPE_OF: Mapping[str, str] = MappingProxyType({
    # agent_reports:read
    "platform_get_report_stats": "agent_reports:read",
    # agents:read
    "platform_get_agent_heartbeat_history": "agents:read",
    "platform_get_agent_org_chart": "agents:read",
    "platform_get_persona": "agents:read",
    "platform_list_agent_heartbeats": "agents:read",
    "platform_list_heartbeat_results": "agents:read",
    "platform_list_personas": "agents:read",
    # agents:write
    "platform_create_persona": "agents:write",
    "platform_delete_persona": "agents:write",
    "platform_run_agent_heartbeat": "agents:write",
    "platform_set_agent_model_config": "agents:write",
    "platform_set_agent_persona": "agents:write",
    "platform_set_agent_plugins": "agents:write",
    "platform_update_persona": "agents:write",
    # analytics:read
    "platform_get_agent_usage": "analytics:read",
    "platform_get_cost_projections": "analytics:read",
    "platform_get_cost_recommendations": "analytics:read",
    "platform_get_llm_summary": "analytics:read",
    "platform_get_model_comparison": "analytics:read",
    "platform_get_rag_feedback_stats": "analytics:read",
    # blog:write
    "platform_set_blog_post_status": "blog:write",
    # codegraph:write
    "platform_codegraph_delete_project": "codegraph:write",
    # dashboards:read (PRD-300, 15 Dec 2026)
    "platform_list_dashboard_sources": "dashboards:read",
    "platform_read_dashboard": "dashboards:read",
    "platform_read_dashboard_history": "dashboards:read",
    # dashboards:write
    "platform_change_dashboard": "dashboards:write",
    "platform_compose_dashboard": "dashboards:write",
    "platform_delete_dashboard": "dashboards:write",
    "platform_draft_dashboard": "dashboards:write",
    "platform_refresh_dashboard": "dashboards:write",
    "platform_restore_dashboard_version": "dashboards:write",
    "platform_save_dashboard": "dashboards:write",
    "platform_try_dashboard_feed": "dashboards:write",
    "platform_update_dashboard": "dashboards:write",
    # deliverables:write
    "platform_delete_deliverable": "deliverables:write",
    # documents:write
    "platform_add_deliverable_to_knowledge": "documents:write",
    "platform_generate_document": "documents:write",
    "platform_remove_deliverable_from_knowledge": "documents:write",
    "platform_reprocess_all_documents": "documents:write",
    # graph:read
    "platform_graph_search_nodes": "graph:read",
    # graph:write
    "platform_build_knowledge_graph": "graph:write",
    "platform_delete_knowledge_graph": "graph:write",
    "platform_import_knowledge_graph": "graph:write",
    "platform_label_graph_community": "graph:write",
    # marketplace:read
    "platform_browse_marketplace_items": "marketplace:read",
    "platform_browse_marketplace_playbooks": "marketplace:read",
    "platform_browse_widget_marketplace": "marketplace:read",
    "platform_get_marketplace_item": "marketplace:read",
    "platform_get_marketplace_plugin": "marketplace:read",
    "platform_get_marketplace_widget": "marketplace:read",
    "platform_list_marketplace_categories": "marketplace:read",
    "platform_list_marketplace_packages": "marketplace:read",
    "platform_list_marketplace_updates": "marketplace:read",
    # marketplace:write
    "platform_install_marketplace_playbook": "marketplace:write",
    "platform_submit_marketplace_agent": "marketplace:write",
    "platform_submit_marketplace_playbook": "marketplace:write",
    "platform_uninstall_skill": "marketplace:write",
    # memory:read
    "platform_browse_end_user_memories": "memory:read",
    "platform_list_memory_profiles": "memory:read",
    "platform_resume_end_user": "memory:read",
    # memory:write
    "platform_delete_end_user_memory": "memory:write",
    "platform_erase_end_user": "memory:write",
    "platform_record_end_user_consent": "memory:write",
    "platform_store_end_user_memory": "memory:write",
    # missions:read
    "platform_get_agent_mission_history": "missions:read",
    "platform_get_archived_mission": "missions:read",
    "platform_get_mission_stats": "missions:read",
    "platform_list_archived_missions": "missions:read",
    "platform_list_mission_events": "missions:read",
    # missions:write
    "platform_delete_mission": "missions:write",
    "platform_import_mission_plan": "missions:write",
    # modules:read
    "platform_get_module": "modules:read",
    "platform_list_modules": "modules:read",
    # onboarding:write
    "platform_plan_intake_build": "onboarding:write",
    "platform_scrape_intake_pages": "onboarding:write",
    "platform_update_intake_profile": "onboarding:write",
    # playbooks:read
    "platform_get_playbook_stats": "playbooks:read",
    # playbooks:write
    "platform_analyze_playbook_execution": "playbooks:write",
    "platform_cancel_playbook_execution": "playbooks:write",
    "platform_rerun_playbook_execution": "playbooks:write",
    "platform_save_mission_as_playbook": "playbooks:write",
    # routing:read
    "platform_list_routing_rules": "routing:read",
    # scheduling:write
    "platform_update_scheduled_task_status": "scheduling:write",
    # settings:read
    "platform_get_theme_settings": "settings:read",
    # skills:read
    "platform_get_skill": "skills:read",
    "platform_recommend_skills": "skills:read",
    # socials:read
    "platform_get_social_campaign": "socials:read",
    "platform_get_social_plan_insights": "socials:read",
    "platform_list_social_campaigns": "socials:read",
    "platform_list_social_music": "socials:read",
    "platform_list_social_plans": "socials:read",
    "platform_list_social_voice_examples": "socials:read",
    "platform_search_social_sources": "socials:read",
    # socials:write
    "platform_create_social_campaign": "socials:write",
    "platform_create_social_plan": "socials:write",
    "platform_delete_social_plan": "socials:write",
    "platform_delete_social_post": "socials:write",
    "platform_delete_social_topic": "socials:write",
    "platform_move_social_plan_slot": "socials:write",
    "platform_run_social_plan_research": "socials:write",
    "platform_set_social_plan_status": "socials:write",
    "platform_set_social_post_campaign": "socials:write",
    "platform_set_social_post_photo": "socials:write",
    "platform_update_social_campaign": "socials:write",
    "platform_update_social_plan": "socials:write",
    "platform_update_social_topic": "socials:write",
    # tasks:write
    "platform_delete_task": "tasks:write",
    # team:read
    "platform_list_teams": "team:read",
    # widgets:read
    "platform_get_site": "widgets:read",
    "platform_list_sites": "widgets:read",
    # widgets:write
    "platform_create_site": "widgets:write",
    "platform_update_site": "widgets:write",
    # workspace:read
    "platform_get_readiness": "workspace:read",
    "platform_list_workspace_widgets": "workspace:read",
})

ROUTE_WAITS_FOR_A_PERSON: FrozenSet[str] = frozenset({
    "platform_build_knowledge_graph", "platform_create_social_plan", "platform_install_marketplace_playbook",
    "platform_run_agent_heartbeat", "platform_run_social_plan_research", "platform_scrape_intake_pages",
})

ROUTE_WAITS_WHEN_ITS_CALL_SAYS: FrozenSet[str] = frozenset({
    "platform_create_site", "platform_generate_document", "platform_set_agent_plugins",
    "platform_set_blog_post_status", "platform_set_social_plan_status", "platform_update_scheduled_task_status",
    "platform_update_site", "platform_update_social_plan",
})

LIVE_ON_A_KEYS_CALL: FrozenSet[str] = frozenset({
    "platform_restore_dashboard_version", "platform_save_dashboard", "platform_update_dashboard",
})


def with_route_actions(offered_by_scope: Mapping[str, Tuple[str, ...]]) -> Dict[str, Tuple[str, ...]]:
    """Each scope's offered tuple with wave 4's actions of that scope added, sorted by name. A scope that
    only wave 4 opens is added with its own tuple."""
    merged = {scope: list(names) for scope, names in offered_by_scope.items()}
    for name, scope in ROUTE_SCOPE_OF.items():
        merged.setdefault(scope, []).append(name)
    return {scope: tuple(sorted(names)) for scope, names in merged.items()}


__all__ = ["LIVE_ON_A_KEYS_CALL", "ROUTE_SCOPE_OF", "ROUTE_WAITS_FOR_A_PERSON", "ROUTE_WAITS_WHEN_ITS_CALL_SAYS",
           "with_route_actions"]
