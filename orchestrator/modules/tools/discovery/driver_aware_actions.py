"""The actions whose handlers are told who the call is made for (F133 / F148).

For each action here ``PlatformActionExecutor`` strips any ``_driving_user_id`` and ``_driving_super_admin`` the
caller sent, then sets both from the server-built context (``core.security.driving_user``): the person a
chat's turn is made for, nobody on a turn that has no person. A handler that records or checks that person
reads those two values and nothing a model can write.

The list lived in ``platform_executor.py``, which is past the file-size limit and may not grow; that module
still names it ``_DRIVER_AWARE_ACTIONS``.
"""
from __future__ import annotations

from typing import Tuple

DRIVER_AWARE_ACTIONS: Tuple[str, ...] = (
    "platform_create_playbook", "platform_resume_context",   # FX-015: on local the person is the viewer
    "platform_invite_member", "platform_remove_member", "platform_show_key_card", "platform_show_setup_card",   # PRD-287 US-501 / IDEA-068: cards only for who may save credentials; PRD-299: who a removal is made for
    "platform_set_member_role", "platform_store_memory",   # FX-013: a memory a person said is platform_verified
    "platform_my_actions", "platform_browse_memories", "platform_delete_memory", "platform_search_chat_history",  # N14-3/4, N15-4: the asker's chats, clicks, rules
    "platform_get_task", "platform_search_memory", "platform_get_memory_stats",   # N17-6 (F445): the card's send-backs, on the owner's own turn only; PRD-206 Q7: a private memory too
    "platform_read_module_page", "platform_change_module_page",   # PRD-288 W3 (D43): the page service judges the person
    "platform_list_dashboard_sources", "platform_try_dashboard_feed",   # PRD-300 US-113: the dashboards service
    "platform_read_dashboard", "platform_save_dashboard",               # judges the person, as the page service does
    "platform_draft_dashboard", "platform_compose_dashboard",           # US-206 & PRD-311 W4: draft checked for person
    "platform_change_dashboard",                                        # 13 Dec: a change, checked as a draft is
    "platform_show_dashboard_tile",                                     # 13 Dec: a tile in the chat, as a draft is
    "platform_update_dashboard", "platform_delete_dashboard",           # 15 Dec: the rest of what the routes do,
    "platform_read_dashboard_history", "platform_refresh_dashboard", "platform_restore_dashboard_version",  # as it
    "platform_list_module_records", "platform_get_module_record",   # PRD-290 US-104: records as the person who asked
    "platform_create_module_record", "platform_change_module_record", "platform_update_system_setting",  # PRD-293 US-109: who set it
    "platform_get_activity_feed",   # PRD-291 D27: the feed's chats are the asker's own and the visitor conversations
    "platform_acknowledge_report",  # who acknowledged a report
    "platform_connect_channel", "platform_configure_channel",   # PRD-293 US-210: who set a channel's credentials
    # PRD-299 Wave 4: an end user's memory in a person's chat is that person's to read, store or delete
    "platform_browse_end_user_memories", "platform_resume_end_user", "platform_store_end_user_memory",
    "platform_record_end_user_consent", "platform_delete_end_user_memory", "platform_erase_end_user",
    "platform_list_modules", "platform_get_module",   # a module's row as the person's role sees it
    "platform_list_datasources",                      # PRD-311 W2: role & agent-scoped telemetry datasources
    "platform_save_mission_as_playbook",              # the Playbook's creator
    "platform_delete_social_post",                    # held to the person's documents:delete, as the route is
    "platform_set_agent_persona",                     # Auto's own row only for a person
    "platform_submit_marketplace_agent",              # a trusted person's submission is published at once
    "platform_ask_interview",                         # PRD-306: an interview needs a person to answer it
    "platform_propose_change",                        # PRD-316: who asked for a change, so they cannot approve it
    "platform_update_widget_config",                  # REST asks workspace:manage of the person who asked
    "platform_board_snapshot", "platform_board_summary",   # PRD-320: what a workflow asks is listed for whom it asks
    "platform_draft_workflow",                        # PRD-320: a draft is made for a person who may change workflows
    "platform_list_workflow_deliveries",              # PRD-324: requires workspace:manage driving admin
    "platform_create_room",                           # PRD-312 US-312-02: driving human opens & owns the room
    "platform_check_site_setup",                      # PRD-322 US-304: gates inline setup cards to workspace admins
    "platform_bootstrap_site_pdlc",                   # PRD-322 US-304: admin-gated repo & PdlcApp bootstrap
    "platform_pdlc_list_apps",                        # PRD-326 W1: workspace playbooks:read person check
    "platform_pdlc_get_app",                          # PRD-326 W1: workspace playbooks:read person check
    "platform_pdlc_compile_spec",                     # PRD-326 W1: playbooks:create + PRD-306 message access check
    "platform_pdlc_start_change",                     # PRD-326 W1: playbooks:create + signed-in person starts run
    "platform_pdlc_home",                             # the front page: playbooks:read, in the words for this person
    "platform_pdlc_list_changes",                     # PRD-326 W1: workspace playbooks:read person check
    "platform_sync_composio_connections",             # PRD-326 W1: admin-only Composio dashboard sync
    "platform_pdlc_compose_blueprint",                # PRD-326 W2A: playbooks:create + human-confirmed blueprint compose
    "platform_pdlc_get_blueprint",                    # PRD-326 W2A: playbooks:read blueprint lookup
    "platform_pdlc_list_clusters",                    # PRD-326 W2B: playbooks:read Cluster Agent list
    "platform_pdlc_list_deploy_targets",              # PRD-327 W1: playbooks:read unified deploy targets list
)

__all__ = ["DRIVER_AWARE_ACTIONS"]
