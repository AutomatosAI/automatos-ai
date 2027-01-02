"""
Platform Action Definitions (PRD-64)
=====================================

Curated set of platform actions that Auto can execute.
These are the operations Auto can perform on the Automatos platform itself.

ActionDefinitions are split into domain-specific files.
This module re-exports register_all_actions() as the single entry point.
"""

from .action_registry import ActionRegistry

from .actions_agents import register_agents_actions
from .actions_playbooks import register_playbooks_actions
from .actions_playbook_runs import register_playbook_run_actions  # F242: create/update/execute take wait_for_me
from .actions_analytics import register_analytics_actions
from .actions_documents import register_documents_actions
from .actions_brand_kit_update import (  # night 9b, PRD-255: left actions_documents.py
    register_brand_kit_get_action,
    register_brand_kit_update_action,
)
from .actions_brand_proposals import register_brand_proposal_actions  # PRD-255 US-014: the designer's card
from .actions_workspace import register_workspace_actions_defs
from .actions_memory_store import register_store_memory_action
from .actions_memory_browse import register_memory_browse_actions  # P256-FIX-N14-4: rules listed, deletable
from .actions_monitoring import register_monitoring_actions
from .actions_diagnostics import register_diagnostics_actions  # 9 Oct: errors grouped by cause
from .actions_search import register_search_actions
from .actions_tools_llms import register_tools_llms_actions
from .actions_connections import register_connection_actions  # PRD-286 Wave 4: connect and disconnect an app
from .actions_model_keys import register_model_key_actions  # PRD-287 US-501: the key card
from .actions_setup_cards import register_setup_card_actions  # IDEA-068: guided setup card
from .actions_marketplace import register_marketplace_actions
from .actions_skills import register_skills_actions
from .actions_assignments import register_assignments_actions
from .actions_board_tasks import register_board_task_actions
from .actions_scheduling import register_scheduling_actions
from .actions_reports import register_report_actions
from .actions_field import register_field_actions
from .actions_room_field import register_room_field_actions  # PRD-289 W3 US-302: a room's summary
from .actions_blog import register_blog_actions
from .actions_missions import register_mission_actions
from .actions_mission_create import register_mission_create_action  # F242: check_each_step
from .actions_analytics_enhanced import register_analytics_enhanced_actions
from .actions_mission_resume import register_mission_resume_action  # F247: Resume retries a failed mission
from .actions_governance import register_governance_actions
from .actions_asks import register_asks_actions  # PRD-225: platform_ask_human
from .actions_clarify import register_clarify_actions  # PRD-229: ask_orchestrator
from .actions_harness import register_harness_actions
from .actions_graph import register_graph_actions
from .actions_codegraph import register_codegraph_actions  # PRD-165 S4
from .actions_shopify import register_shopify_actions  # PRD-183 S3 (F088)
from .actions_auto_reporting import register_auto_reporting_actions
from .actions_notifications import register_notifications_actions
from .actions_routing import register_routing_actions  # PRD-142 Wave 4 (W4-S6)
from .actions_channels import register_channels_actions  # PRD-143 S10
from .actions_widgets import register_widgets_actions  # PRD-143 S10
from .actions_members import register_members_actions  # PRD-143 S11
from .actions_api_keys import register_api_keys_actions  # PRD-143 S11
from .actions_power import register_power_actions  # PRD-142 Wave 4 (W4-S5)
from .actions_autonomy import register_autonomy_actions
from .actions_module_pages import register_module_page_actions  # PRD-288 Wave 3: Auto reads and changes a module's page
from .actions_module_records import register_module_record_actions  # PRD-290 US-104: records an agent can use
from .actions_dashboard_manage import register_every_dashboard_action  # PRD-300: making a dashboard, and the rest
from .actions_deliverables import register_deliverables_actions
from .actions_trajectories import register_trajectories_actions  # PRD-328 US-303  # PRD-164 S3
from .actions_watches import register_watch_actions  # PRD-204 S9
from .actions_workflows import register_workflow_actions  # PRD-320 US-109: reads only
from .actions_pr_reviews import register_pr_review_actions  # PRD-323 W2: read-only PR review actions
from .actions_pdlc_specs import register_pdlc_spec_actions  # PRD-325 W1: read-only Living Spec & Context Packet actions
from .actions_pdlc_compound import register_pdlc_compound_actions  # PRD-325 W3: read-only Compound Learning actions
from .actions_pdlc_concierge import register_pdlc_concierge_actions  # PRD-326 W1: Auto PDLC Concierge & Composio sync
from .actions_zero_to_site import register_zero_to_site_actions  # PRD-322 US-304: Zero-to-Site PDLC
from .actions_fleet import register_fleet_actions  # PRD-228: platform_fleet_status
from .actions_capabilities import register_capabilities_actions  # tool-surface PR-B
from .actions_onboarding import register_onboarding_actions  # PRD-222 W1S3
from .actions_intake import register_intake_actions  # PRD-222 W1S8
from .actions_packages import register_package_actions  # PRD-230 US-006
from .actions_web import register_web_actions  # PRD-240: platform_web_fetch + platform_web_search
from .actions_socials import register_socials_actions  # PRD-251 US-116: Socials drafts (never approve/publish)
from .actions_my_actions import register_my_actions_action  # P256-FIX-N14-3 (F417): what Auto did
from .actions_proactive import register_proactive_actions  # PRD-268 US-C03b: a check-in's one write
from .actions_brief import register_brief_actions  # PRD-268 US-C19d: the person's brief, in any chat
from .actions_follow_ups import register_follow_up_actions  # PRD-268 US-C11c: Auto's follow-ups, chat only
from .actions_replies import register_replies_actions  # PRD-268 US-C12a: reply chips, chat only
from .actions_changes import register_change_actions  # PRD-316: a change a person signs
from .actions_interview import register_interview_actions  # PRD-306: several decisions at once, as a card
from .actions_room_asks import register_room_ask_actions  # PRD-289 Wave 2: agents ask agents, in a room
from .actions_rooms import register_room_actions  # PRD-312 US-312-02: open a room from /chat
from .actions_for_routes import register_route_actions  # PRD-299 Wave 4: so every route has an action or a reason


def _register_documents_actions(registry: ActionRegistry) -> None:
    """The documents actions, and the brand kit's tools (night 9b and PRD-255: they left
    actions_documents.py, whose register function is past the length rule)."""
    register_documents_actions(registry)
    register_brand_kit_get_action(registry)
    register_brand_kit_update_action(registry)
    register_brand_proposal_actions(registry)


def _register_memory_actions(registry: ActionRegistry) -> None:
    """Storing, browsing and deleting a memory, and Auto's record of what it did across chats
    (P256-FIX-N14-3, F417)."""
    register_store_memory_action(registry)
    register_memory_browse_actions(registry)
    register_my_actions_action(registry)


def _register_observability_actions(registry: ActionRegistry) -> None:
    """The monitoring actions, and the workspace's errors grouped by cause (9 Oct)."""
    register_monitoring_actions(registry)
    register_diagnostics_actions(registry)


def _register_tools_and_apps_actions(registry: ActionRegistry) -> None:
    """The tools and models listings, connecting or disconnecting an app (PRD-286 Wave 4), and the key
    card (PRD-287 US-501)."""
    register_tools_llms_actions(registry)
    register_connection_actions(registry)
    register_model_key_actions(registry)
    register_setup_card_actions(registry)


def _register_marketplace_actions(registry: ActionRegistry) -> None:
    """The marketplace actions. A model is not installed: a callable model is ready to choose (PRD-287)."""
    register_marketplace_actions(registry)


def _register_asking_actions(registry: ActionRegistry) -> None:
    """A run reaching a person: asking the owner (PRD-225), asking Auto mid-run (PRD-229), a
    check-in's suggestion (PRD-268 US-C03b), the person's brief (PRD-268 US-C19d), Auto's
    follow-ups (PRD-268 US-C11c), the answers Auto offers as taps (PRD-268 US-C12a), several
    decisions asked as a card (PRD-306), and an agent asking another agent of its room (PRD-289 Wave 2)."""
    register_asks_actions(registry)
    register_clarify_actions(registry)
    register_proactive_actions(registry)
    register_brief_actions(registry)
    register_follow_up_actions(registry)
    register_replies_actions(registry)
    register_interview_actions(registry)
    register_room_ask_actions(registry)
    register_room_actions(registry)
    register_change_actions(registry)  # PRD-316: asks for a change a person signs


def _register_field_actions(registry: ActionRegistry) -> None:
    """The shared field's tools, and a room's summary kept in the room's own field (PRD-289 W3, US-302)."""
    register_field_actions(registry)
    register_room_field_actions(registry)


def _register_mission_actions(registry: ActionRegistry) -> None:
    """The Mission actions, creating one (F242: check_each_step; it left actions_missions.py), and the workflows,
    whose runs are Missions (PRD-320 US-109: reads only)."""
    register_mission_actions(registry)
    register_mission_create_action(registry)
    register_workflow_actions(registry)
    register_pr_review_actions(registry)
    register_pdlc_spec_actions(registry)
    register_pdlc_compound_actions(registry)
    register_pdlc_concierge_actions(registry)
    register_zero_to_site_actions(registry)


def _register_module_actions(registry: ActionRegistry) -> None:
    """A module's tools: read a page and save a workspace's version (PRD-288 D43); list, read (and wait for), make
    and change its records as the person who asked (PRD-290 US-104)."""
    register_module_page_actions(registry)
    register_module_record_actions(registry)


def _register_workspace_and_sandbox_actions(registry: ActionRegistry) -> None:
    """Workspace tools (file I/O, grep, exec, git) and PRD-296 coding sandboxes."""
    from .workspace_actions import register_workspace_actions
    from modules.tools.sandbox_tools import register_sandbox_actions

    register_workspace_actions(registry)
    register_sandbox_actions(registry)


def register_all_actions(registry: ActionRegistry) -> None:
    """Register all platform actions with the registry."""
    register_agents_actions(registry)
    register_playbooks_actions(registry)
    register_playbook_run_actions(registry)
    register_analytics_actions(registry)
    _register_documents_actions(registry)
    register_workspace_actions_defs(registry)
    _register_memory_actions(registry)
    _register_observability_actions(registry)
    register_search_actions(registry)
    _register_tools_and_apps_actions(registry)
    _register_marketplace_actions(registry)
    register_skills_actions(registry)
    register_assignments_actions(registry)
    register_board_task_actions(registry)
    register_scheduling_actions(registry)
    register_report_actions(registry)
    _register_field_actions(registry)
    register_blog_actions(registry)
    _register_mission_actions(registry)
    register_analytics_enhanced_actions(registry)
    register_mission_resume_action(registry)  # F247: left actions_missions.py
    register_governance_actions(registry)
    _register_asking_actions(registry)  # PRD-225/229: ask_human, ask_orchestrator; PRD-268: suggest_next_step
    register_harness_actions(registry)
    register_graph_actions(registry)
    register_codegraph_actions(registry)  # PRD-165 S4: codegraph as an agent capability
    register_shopify_actions(registry)  # PRD-183 S3 (F088): Shopify sync + freshness tools
    register_auto_reporting_actions(registry)
    register_notifications_actions(registry)
    register_routing_actions(registry)  # PRD-142 Wave 4 (W4-S6): routing-rule tool
    register_channels_actions(registry)  # PRD-143 S10: channel connect/configure surface
    register_widgets_actions(registry)  # PRD-143 S10: widget-config surface
    register_members_actions(registry)  # PRD-143 S11: member administration surface
    register_api_keys_actions(registry)  # PRD-143 S11: SDK API-key administration surface
    register_power_actions(registry)  # PRD-142 Wave 4 (W4-S5): power-mode tool
    register_autonomy_actions(registry)
    _register_module_actions(registry)  # PRD-288 W3 pages (D43), PRD-290 US-104 records
    register_every_dashboard_action(registry)  # PRD-300 US-113: offered only while DASHBOARDS_ENABLED is on
    register_deliverables_actions(registry)
    register_trajectories_actions(registry)  # PRD-328 US-303: ATIF v2.0 trajectory tools  # PRD-164 S3: deliverable list/get tools
    register_watch_actions(registry)  # PRD-204 S9: watch create/list/get/cancel
    register_fleet_actions(registry)  # PRD-228: platform_fleet_status (live floor read)
    register_capabilities_actions(registry)  # PR-B: platform_find_tools discovery seam
    register_onboarding_actions(registry)  # PRD-222 W1S3: platform_update_onboarding
    register_intake_actions(registry)  # PRD-222 W1S8: platform_scan_business_site + status
    register_package_actions(registry)  # PRD-230 US-006: package search/install tools
    register_web_actions(registry)  # PRD-240: every agent can read and search the web
    register_socials_actions(registry)  # PRD-251 US-116: agents draft Socials posts; people approve

    _register_workspace_and_sandbox_actions(registry)
    register_route_actions(registry)  # PRD-299 Wave 4: the actions written so every route has one
