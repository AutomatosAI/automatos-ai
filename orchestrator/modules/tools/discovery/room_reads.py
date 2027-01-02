"""PRD-289 Wave 1 (§5.6, US-106): a platform call made in a room's turn reads as the room and acts for the asker.

An agent answers a mention in front of everyone in the room. Its turn is marked (``core.security.room_turn``),
and the platform executor reads the mark, never a parameter the model can write:

* **Allowed by list** (``kept_to_the_room`` on ``PlatformActionExecutor.execute``). Every platform action is
  classified here (``ROOM_CLASSES``): allowed, allowed with its reads narrowed to the room, or refused, each
  refused class with its own sentence. In a room's turn an action runs only when it is classified as allowed;
  any other, an action added later and not yet classified included, is refused before any gate or card
  (``NOT_CLEARED``). Most actions are decided by name alone; an action that can store instructions or a timer
  for a later run, or change a setting later runs read, is refused whole. ``platform_create_task`` and
  ``platform_update_task`` run in a live room turn (judged on the asker's workspace permissions,
  ``ROOM_WORKSPACE_PERMISSIONS``) under ``room_ticket_rule``: a ticket is filed unassigned and records the room
  as its source, a turn files a bounded number, an edit never assigns or moves a ticket, and a room changes
  the content of a ticket it filed, while that waits unassigned in the Inbox; any other such call is refused with
  ``NOT_STARTED_HERE`` (``room_task_work_refusal``). Allowed: reads that are the room's or the workspace's own and keyed on
  no person or team, and one-off writes done now that the asker asked for. Refused: the calls that write
  memory (what is said in a room stays in the room) and one person's own things; reads that can cross the
  room's rule (the workspace's chats, memory with no viewer); work that would run later, or as another
  agent's run, outside this turn (``NOT_STARTED_HERE``: until room-born work runs under the room's rule, it
  is started in a person's own chat); what changes what later work does; the workspace's files and commands.
  The params are decoded once, before the check, and the decoded value is run; params that are not an
  object are refused.
* **The workspace's files and commands** (``kept_off_the_workspace``, ``runs_off_the_room``): no workspace
  tool, file tool, command, request or SSH command runs in a room (the workspace's volume holds a copy of
  every uploaded spreadsheet, whatever its team or person limit). Below the tools, the volume's client
  (``core.workspace_client.kept_from_a_room``) refuses every read, write and command in a room, whoever calls
  it, and an app action whose params name a workspace file is refused (``core.composio.room_files``).
* **The room's own field** (``KEPT_IN_THE_ROOMS_FIELD``, Wave 3): the field tools read and write the field of
  the room the mark names, and no other (``handlers_room_field``).
* **Read as no one** (``read_as_the_room`` in ``_server_params``): a call that reads more for the person
  driving the turn than for anyone else (a card's send-backs, ``platform_get_task``; the chat history,
  ``platform_search_chat_history``, which reads the room itself by the mark) is handed no person; in a room's
  later run, no call is handed one.
* **Work set from the room's live turn** (``STARTED_FROM_A_LIVE_TURN``): a scheduled task, or a report-only Watch
  on a board ticket, set or cancelled for the room runs in the live turn, as the room allows (``room_schedules``,
  ``room_watches``), and is refused in a later run, which starts no more work. So is an agent's ask of another
  agent of the room, and its answer (PRD-289 Wave 2, ``handlers_room_asks``).
* **A turn an end user asked for reads and reports too** (PRD-303 D4, ``READS_ONLY_FOR_AN_END_USER``): no message in a
  room causes an action in the workspace, so it runs only what a later run may, whatever the agent was granted.
* **A later run reads and reports** (``LATER_READS_ONLY``): in a room's later run an allowed action runs only when
  it is on ``READ_IN_A_LATER_RUN``, by the action's name: reads of the workspace's own rows and stores that ask no
  service outside the install but the model provider and wait for nothing. Every other action, a registry read
  not listed (a fetch, a web search, a wait, an operations read) and an action added later included, is refused
  with one sentence, and no admin, owner or super-admin judgement admits anyone (``asker_is_an_admin``).
* **A memory search** sees no private memory and no stored chat transcript (``seen_in_a_room``): a room turn has
  no viewer, so a private row is visible to no one in it, and another conversation's record is not read in
  front of the room (``modules.memory.injection_filter.filter_injectable_memories``, as the prompt's recall).
* **Actions follow the asker.** Every other call keeps the person the turn was run for, the asker, as its
  driving user with their super-admin flag: the admin gates judge the asker, never the room's creator or
  another member (``asker_is_an_admin``: the full-autonomy dial makes no one an admin in a room, and in a later
  run no one is one). No one's
  instruction is a confirmation's approval in a room, and the dial skips no card there
  (``no_instruction_is_approval``, ``the_dial_skips_no_card``).
* **The owner's words are the asker's.** The rules that judge a call by what the person it is made for said in
  the chat (``handlers_board_task_review.owner_words``: the owner's review, the calls that follow the owner's
  words) read the asker's own messages in the room, never another member's (``the_askers_words``).
"""
from __future__ import annotations

import functools
import json
import logging
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Tuple

from modules.tools.discovery import room_route_actions as wave4
from modules.tools.discovery.room_schedules import kept_to_this_rooms_work
from modules.tools.discovery.room_ticket_rule import ticket_call_refused

from core.security.room_turn import (
    asked_by_an_end_user, current_room_turn, in_a_room_turn, nobodys_authority,
)

logger = logging.getLogger(__name__)

# ── Every platform action, classified for a room's turn ───────────────────────────────────────────────────────
# Each key of ``platform_executor.PLATFORM_HANDLERS`` is in exactly one of the sets below
# (tests/test_prd289_w1_room_action_classes.py checks it). In a room's turn an action runs only when it is in
# ALLOWED_IN_A_ROOM or NARROWED_IN_A_ROOM; any other, a new action included, is refused before anything runs
# (``NOT_CLEARED`` for one no set names). On any other turn these sets change nothing.

# Allowed: a workspace read no person or team keeps, or a write the asker asked for whose effect is an
# ordinary workspace change, judged by the gates on the asker (a document, a notification, a draft). A read of a
# file on the workspace's volume (a report's or a deliverable's content) comes back without it in a room
# (``core.workspace_client.kept_from_a_room``).
ALLOWED_IN_A_ROOM = frozenset({
    # reads: agents, playbooks, templates, the brand kit, Socials
    "platform_list_agents", "platform_recommend_agent", "platform_get_agent", "platform_get_agent_heartbeat",
    "platform_list_playbooks", "platform_get_playbook", "platform_get_playbook_execution", "platform_list_templates",
    "platform_get_template_schema", "platform_get_brand_kit", "platform_get_social_post",
    "platform_list_social_posts", "platform_get_social_plan", "platform_get_social_plan_slots",
    "platform_get_social_history",
    # the agents of this room another agent may ask (PRD-289 Wave 2: the room's roster only)
    "platform_find_agent",
    # usage, cost, analytics and the floor: workspace aggregates
    "platform_get_llm_usage", "platform_get_cost_breakdown", "platform_get_workspace_info",
    "platform_workspace_stats", "platform_fleet_status", "platform_get_success_rate", "platform_get_completion_time",
    "platform_get_error_rates", "platform_get_queue_depth", "platform_get_efficiency_score",
    "platform_get_cost_per_execution", "platform_get_peak_hours", "platform_get_bottlenecks",
    "platform_get_predictive_alerts", "platform_get_agent_ranking", "platform_get_sla_compliance",
    "platform_harness_status", "platform_harness_history",
    "platform_trajectories_list", "platform_trajectory_inspect", "platform_trajectory_diagnose",
    # the platform's own operations (super-admin only, judged on the asker; platform_get_alerts is workspace admin_only)
    "platform_get_logs", "platform_list_services", "platform_query_loki_logs", "platform_query_prometheus",
    "platform_get_alerts", "platform_get_system_health",
    # the catalog of tools, models, data sources, apps, skills and plugins; a skill loaded into this turn
    "platform_find_tools", "platform_list_tools", "platform_list_llms", "platform_list_datasources",
    "platform_list_connected_apps", "platform_browse_marketplace_agents", "platform_browse_marketplace_plugins",
    "platform_browse_marketplace_skills", "platform_list_workspace_plugins", "platform_list_workspace_skills",
    "platform_search_packages", "platform_get_skill_content", "platform_load_skill",
    # settings: reads; members: one-off changes the gates judge on the asker
    "platform_get_autonomy_level", "platform_get_power_mode", "platform_list_channels", "platform_get_widget_config",
    "platform_read_module_page",
    # dashboards (PRD-300 US-113): the sources and the dashboards the asker may open, and a trial whose answer is
    # outlines only, each judged on the asker by the dashboards service
    "platform_list_dashboard_sources", "platform_read_dashboard", "platform_try_dashboard_feed",
    # a module's records as the asker may use them (PRD-290 US-104): reads, and one-off writes the asker asked
    # for, each judged on the asker by the records' own access; a later run reads none and writes none
    "platform_list_module_records", "platform_get_module_record", "platform_create_module_record",
    "platform_change_module_record",
    "platform_list_members", "platform_invite_member", "platform_set_member_role", "platform_remove_member",
    "platform_list_system_settings", "platform_list_api_keys",
    "platform_get_auto_reporting_prefs",
    # one-off writes done now: a document, a notification, reply chips, a blog post (published now: with the
    # volume closed its words are kept on the post's row, which the post reads), its cover (kept in the image store)
    "platform_upload_document", "platform_delete_document", "platform_send_notification",
    "platform_offer_replies", "platform_ask_interview", "platform_publish_blog_post",
    "platform_generate_cover_image", "platform_list_blog_posts", "platform_get_blog_post",
    "platform_link_report_to_task",
    # the web, connected data, intake status
    "platform_web_fetch", "platform_web_search", "platform_query_data", "platform_get_intake_status",
    # reports and deliverables (a file's content comes back without it: the volume is not read in a room)
    "platform_get_latest_report", "platform_browse_reports", "platform_list_deliverables", "platform_get_deliverable",
    # the board, schedules, Missions and Watches: reads, plus filing an unassigned ticket and editing one under
    # ``room_ticket_rule``, judged on the asker's workspace permissions (``ROOM_WORKSPACE_PERMISSIONS``,
    # ``room_task_work_refusal``; refused in a later run)
    "platform_list_tasks", "platform_board_snapshot", "platform_board_summary", "platform_wait_for_task",
    "platform_create_task", "platform_update_task",
    # a change asked for on a ticket (PRD-316): it waits there for a signature no room and no tool can give
    "platform_propose_change",
    "platform_list_scheduled_tasks", "platform_get_schedule", "platform_list_missions", "platform_list_watches",
    "platform_list_workflows", "platform_read_workflow", "platform_try_workflow",  # PRD-320: reads of what a workflow does
    "platform_list_pr_reviews", "platform_validate_pr_review_config",  # PRD-323 W2: read-only PR review helpers
    "platform_get_pr_review_attestation",  # PRD-323 W3: read-only Evidence Plane attestation lookup
    "platform_get_living_spec", "platform_preview_context_packet",  # PRD-325 W1: read-only spec & packet helpers
    "platform_get_verification_scorecard",  # PRD-325 W2: read-only VerificationScorecard lookup
    "platform_list_compound_learnings", "platform_get_compound_learning",  # PRD-325 W3: read-only Compound Learning lookups
    "platform_pdlc_list_apps", "platform_pdlc_get_app", "platform_pdlc_list_changes", "platform_pdlc_home",  # PRD-326 W1: read-only PDLC Concierge lookups
    "platform_pdlc_get_blueprint",  # PRD-326 W2A: read-only Automation Blueprint lookup
    "platform_pdlc_list_clusters",  # PRD-326 W2B: read-only outbound Cluster Agent list
    "platform_pdlc_list_deploy_targets",  # PRD-327 W1: read-only unified deploy targets list
    "platform_get_watch",
    # governance reads
    "platform_list_blueprints", "platform_get_blueprint", "platform_validate_agent", "platform_check_budget",
    # Shopify and CodeGraph: reads, and syncs and indexes run inside the call
    "platform_shopify_sync_catalog", "platform_shopify_sync_status", "platform_codegraph_list_projects",
    "platform_codegraph_search", "platform_codegraph_get_symbol", "platform_codegraph_call_graph",
    "platform_codegraph_dependencies", "platform_codegraph_architecture", "platform_codegraph_index",
    "platform_codegraph_reindex",
})
# Allowed with their reads narrowed to the room: the documents (``modules.rag.retrieval_filters``), the
# Knowledge Graph (``modules.knowledge.room_graph``), the memory search (``seen_in_a_room``) and the reads
# handed no person (``READ_AS_NO_ONE``).
READ_AS_NO_ONE = frozenset({"platform_get_task", "platform_search_chat_history"})
# PRD-289 W3: the field tools work on the room's own field and no other: the room is the mark's, never a param
# (``handlers_room_field``). A write into it is room content kept in the room's own store, so it is allowed in
# a room even though a room's turn writes no memory. A room's summary (US-302) is kept there too, and is refused
# on any other turn by its handler.
KEPT_IN_THE_ROOMS_FIELD = frozenset({"platform_field_query", "platform_field_inject", "platform_field_stability",
                                     "platform_room_summary"})
NARROWED_IN_A_ROOM = READ_AS_NO_ONE | KEPT_IN_THE_ROOMS_FIELD | frozenset({
    "platform_list_documents", "platform_read_document", "platform_grep_documents", "platform_search_documents",
    "platform_search_memory", "platform_query_graph", "platform_graph_neighbors", "platform_graph_impact",
    "platform_graph_stats", "platform_graph_path",
})
# Refused: memory writes (what is said in a room stays in the room), and one person's own things, which no one
# in the room is the person they belong to.
KEPT_OUT_OF_A_ROOM = frozenset({
    "platform_store_memory", "platform_delete_memory", "platform_checkpoint_thread",
    "platform_browse_memories", "platform_resume_context", "platform_my_actions", "platform_get_brief",
    "platform_schedule_follow_up", "platform_list_follow_ups", "platform_cancel_follow_up",
    "platform_suggest_next_step",
})
# Allowed in a room's live turn, refused in its later run: work set from the room that runs later under the
# room's rule and posts back into it (``core.security.room_turn``'s ``later``), and its cancelling. What such a call
# may set, and which of it a room may cancel, the server decides from the mark (``room_schedules``). A later run
# sets and cancels none: no chains.
STARTED_FROM_A_LIVE_TURN = frozenset({"platform_schedule_task", "platform_cancel_scheduled_task",
                                      # a report-only Watch on a board ticket (``room_watches``)
                                      "platform_create_watch", "platform_cancel_watch",
                                      # an agent asking another agent of the room, and answering it (PRD-289
                                      # Wave 2, ``handlers_room_asks``): from the live turn only, never a later run
                                      "platform_ask_agent", "platform_reply_to_ask"})
# Refused: the graph's communities (their titles and summaries describe documents a room may not read).
NOT_READ_IN_A_ROOM = frozenset({"platform_graph_communities"})
# Refused: reads whose answer can cross the room's rule: the workspace's chats (the activity feed; a Mission's
# stored chat excerpts), every memory with no viewer (the memory stats, the orchestrator's answer), the
# workspace's errors, and a re-processed document, made again with no team or person limit.
READS_ACROSS_THE_ROOM = frozenset({
    "platform_get_activity_feed", "platform_get_mission", "platform_get_memory_stats", "platform_ask_orchestrator",
    "platform_get_workspace_errors", "platform_reprocess_document",
})
# Refused: work that runs later, or as another agent's run or a job, outside this turn and the room's rule.
STARTS_WORK_ELSEWHERE = frozenset({
    "platform_create_mission", "platform_execute_playbook",
    "platform_schedule_playbook",
    # a ticket assigned to or moved for an agent starts that agent's run (the same params on
    # platform_create_task / platform_update_task are refused by room_task_work_refusal, room_ticket_rule)
    "platform_assign_task", "platform_update_task_status", "platform_notify_owner",
    # a Mission's plan approved, resumed, re-planned or sent back runs its agents
    "platform_approve_mission", "platform_resume_mission", "platform_replan_mission", "platform_update_mission_plan",
    "platform_reject_mission",
    # an agent's heartbeat, a HARNESS run or change, a blog post (which starts a Mission), a brand proposal card
    "platform_configure_agent_heartbeat", "platform_harness_trigger", "platform_harness_apply",
    "platform_create_blog_post", "platform_propose_brand_kit",
    # a channel's adapter, a site scan, a package or marketplace agent (which may carry a timer or heartbeat)
    "platform_connect_channel", "platform_start_channel", "platform_scan_business_site", "platform_install_package",
    "platform_install_marketplace_agent",
    # a Playbook's edit (it can set its timer), a Socials post's render or approval, a question whose answer
    # re-opens a ticket, a project's push-driven reindex, or spawning a new room from inside a room
    "platform_update_playbook", "platform_create_social_post", "platform_update_social_post",
    "platform_submit_social_post", "platform_ask_human", "platform_codegraph_set_auto_reindex",
    "platform_create_room",
})
# Refused: what changes what later work does on its own: instructions kept where a later run follows them (an
# agent's, a skill, a Playbook and its steps, a template, the brand kit, the Socials topics, onboarding,
# blueprints, routing rules, a channel's set-up, the public widget), and the settings, assignments and installs
# later runs read.
KEPT_FOR_LATER_RUNS = frozenset({
    "platform_create_agent", "platform_update_agent", "platform_add_playbook_step", "platform_update_playbook_step",
    "platform_create_workspace_skill", "platform_update_skill", "platform_update_brand_kit",
    "platform_save_approved_brand_kit", "platform_add_social_topics", "platform_update_onboarding",
    "platform_create_blueprint", "platform_update_blueprint", "platform_create_routing_rule",
    "platform_configure_channel", "platform_update_widget_config",
    "platform_change_module_page",
    # a dashboard made or changed: its tool feeds run on a timer later (PRD-300 US-113); its draft, refused as
    # the save is (US-206), and a change handed over as a draft, refused as the draft is (13 Dec); a tile drawn in
    # the reply, refused as the draft is: a room's members would see a manager's figures (13 Dec)
    "platform_save_dashboard", "platform_draft_dashboard", "platform_compose_dashboard", "platform_change_dashboard",
    "platform_show_dashboard_tile",
    # PRD-320: a draft and the form that starts a run are cards for one person, in that person's own chat
    "platform_draft_workflow", "platform_offer_workflow_start",
    # PRD-324: admin-only webhook delivery log stays out of shared rooms
    "platform_list_workflow_deliveries",
    # Playbooks and templates made or removed; apps, skills, plugins, models and an agent's tools; the
    # autonomy dial, power mode, channels, workspace, system and reporting settings; a Mission stopped
    "platform_create_playbook", "platform_delete_playbook", "platform_delete_playbook_step",
    "platform_create_template", "platform_update_template", "platform_connect_app", "platform_disconnect_app",
    "platform_install_plugin", "platform_install_skill", "platform_uninstall_plugin",
    "platform_delete_workspace_skill", "platform_set_skill_script_execution", "platform_assign_tool_to_agent",
    "platform_assign_skill_to_agent", "platform_assign_plugin_to_agent", "platform_unassign_skill_from_agent",
    "platform_unassign_tool_from_agent", "platform_set_autonomy_level", "platform_set_power_mode",
    "platform_stop_channel", "platform_update_workspace_settings", "platform_update_system_setting",
    "platform_update_auto_reporting_prefs", "platform_pause_mission",
    "platform_cancel_mission",
    # an agent deleted (its heartbeat and runs with it), a key revoked (the runs it drives), the key card (a
    # model key it saves moves later runs; one person's to add, never in front of the room)
    "platform_delete_agent", "platform_revoke_api_key", "platform_show_key_card", "platform_show_setup_card",
    # PRD-322 US-304: Zero-to-Site onboarding cards & repo bootstrap belong to one person's own chat.
    "platform_check_site_setup", "platform_bootstrap_site_pdlc",
    # PRD-326 W1/W2A: PDLC Concierge write actions & admin Composio sync stay out of shared rooms.
    "platform_pdlc_compile_spec", "platform_pdlc_start_change", "platform_sync_composio_connections",
    "platform_pdlc_compose_blueprint",
})
# Refused: the workspace's files and commands (its volume holds a copy of every uploaded spreadsheet, whoever may
# read it): a skill script, a preview drawn into the session's folder, a report written there or filed from there,
# a blog post's edit (its words are its file on the volume: in a room the file is not written and the post keeps
# its old text).
# The workspace tools themselves are refused where every route to them meets (``kept_off_the_workspace``), and
# the volume's client refuses every call in a room (``core.workspace_client.kept_from_a_room``).
RUNS_ON_THE_WORKSPACE = frozenset({"platform_run_skill_script", "platform_render_preview", "platform_submit_report",
                                   "platform_acknowledge_report", "platform_update_blog_post"})
PERSON_PARAMS = ("_driving_user_id", "_driving_super_admin", "_user_id")
NOT_IN_A_ROOM = ("That can't be done in a room: a room keeps no memory, and one person's own memories, rules, "
                 "brief, follow-ups and recent work are not read in front of everyone. Nothing ran. Ask in a "
                 "personal chat instead.")
NOT_IN_A_ROOM_REASON = "it is not done in a room, so nothing ran"
NOT_READ_HERE = ("The Knowledge Graph's communities are not read in a room: their summaries describe documents "
                 "the room may not read. Nothing ran. Use the graph's search, neighbours or paths instead.")
NOT_STARTED_HERE = "That cannot be started from a room yet. Ask me in your own chat."
NOT_READ_ACROSS = ("That is not read in a room: it can show what the room may not read (a person's or a team's "
                   "things, or the workspace's other chats). Nothing ran. Ask me in your own chat.")
NOT_KEPT_FOR_LATER = ("That cannot be changed from a room yet: it would change what later work does on its own. "
                      "Nothing ran. Ask me in your own chat.")
NOT_ON_THE_WORKSPACE = ("The workspace's files and commands are not used in a room: the workspace holds copies of "
                        "files the room may not read. Nothing ran. Ask me in your own chat.")
NOT_FROM_A_LATER_RUN = ("Work that runs later from a room cannot set or cancel more work. Nothing ran. Ask me in "
                        "the room.")
NOT_CLEARED = "That has not been cleared for use in a room yet. Nothing ran. Ask me in your own chat."
# PRD-303: a turn a product's end user asked for sets no work that runs later, asks no other agent and starts no
# Watch: each runs for a person of the workspace, and none is there.
NOT_FOR_AN_END_USER = "That needs a person of this workspace, and none asked here. Nothing ran."
# A room's later run reads what the room may read and posts its one reply: any action not on
# ``READ_IN_A_LATER_RUN`` is refused with this sentence.
LATER_READS_ONLY = "A schedule can read and report. It cannot change anything. Ask me in the room."
# PRD-303 D4: no message in a room causes an action in the workspace. A turn a product's end user asked for runs
# only what a later run may (``READ_IN_A_LATER_RUN``), and any other action is refused with this sentence.
READS_ONLY_FOR_AN_END_USER = ("A member of the app asked here, so I can read and report but not change anything. "
                              "Nothing ran.")
READ_LEVEL = "read"  # an ActionDefinition's permission_level for a read
# The only actions a room's later run calls. Each is a read by its registry and allowed in a room, and its handler
# reads this workspace's own rows and stores (database, vector store, graphs), asks no service outside the install
# but the model provider (a search's embedding), waits for nothing, and is no operations or system surface. Nobody
# watches a later run: a registry read that sends words the model chose to an outside service (a fetch, a web
# search, a package or marketplace search, a connected database), waits, or reads the platform's operations is
# not listed, and an action added later is refused until it is listed. The room's live turn calls them as before.
READ_IN_A_LATER_RUN = frozenset({
    # the board
    "platform_board_snapshot", "platform_board_summary", "platform_get_task", "platform_list_tasks",
    "platform_get_intake_status", "platform_get_queue_depth",
    # agents
    "platform_get_agent", "platform_list_agents", "platform_get_agent_heartbeat", "platform_get_agent_ranking",
    "platform_recommend_agent", "platform_fleet_status",
    # documents and the Knowledge Graph
    "platform_list_documents", "platform_read_document", "platform_search_documents", "platform_grep_documents",
    "platform_query_graph", "platform_graph_impact", "platform_graph_neighbors", "platform_graph_path",
    "platform_graph_stats",
    # the code graph
    "platform_codegraph_architecture", "platform_codegraph_call_graph", "platform_codegraph_dependencies",
    "platform_codegraph_get_symbol", "platform_codegraph_list_projects", "platform_codegraph_search",
    # reports and Deliverables
    "platform_browse_reports", "platform_get_latest_report", "platform_get_deliverable", "platform_list_deliverables",
    # analytics: the workspace's aggregates
    "platform_get_bottlenecks", "platform_get_completion_time", "platform_get_cost_breakdown",
    "platform_get_cost_per_execution", "platform_get_efficiency_score", "platform_get_error_rates",
    "platform_get_llm_usage", "platform_get_peak_hours", "platform_get_predictive_alerts",
    "platform_get_sla_compliance", "platform_get_success_rate", "platform_check_budget", "platform_workspace_stats",
    # Playbooks, Missions, templates and blueprints
    "platform_get_playbook", "platform_get_playbook_execution", "platform_list_playbooks", "platform_list_missions",
    "platform_get_template_schema", "platform_list_templates", "platform_get_blueprint", "platform_list_blueprints",
    # schedules and Watches
    "platform_get_schedule", "platform_list_scheduled_tasks", "platform_get_watch", "platform_list_watches",
    # the room's chat, memory and the Mission field
    "platform_search_chat_history", "platform_search_memory", "platform_field_stability",
    # content: the blog, the brand kit, Socials
    "platform_get_blog_post", "platform_list_blog_posts", "platform_get_brand_kit", "platform_get_social_history",
    "platform_get_social_plan", "platform_get_social_plan_slots", "platform_get_social_post",
    "platform_list_social_posts",
    # tools and skills
    "platform_find_tools", "platform_list_tools", "platform_load_skill", "platform_get_skill_content",
    "platform_list_workspace_skills",
    # the workspace
    "platform_get_workspace_info", "platform_list_members", "platform_list_channels", "platform_list_connected_apps",
    "platform_list_datasources", "platform_list_llms", "platform_list_workspace_plugins",
    "platform_get_autonomy_level", "platform_get_power_mode",
    "platform_get_auto_reporting_prefs", "platform_get_widget_config",
})
NOT_READABLE = ("That call's details could not be read as named values, so it is not run in a room. Nothing ran. "
                "Send them as an object.")

# PRD-299 Wave 4: the actions written so every route has one join the class each is given in
# room_route_actions.py; the rule of each class is the one written beside it above.
ALLOWED_IN_A_ROOM |= wave4.ROUTE_ALLOWED
NARROWED_IN_A_ROOM |= wave4.ROUTE_NARROWED
STARTED_FROM_A_LIVE_TURN |= wave4.ROUTE_LIVE_TURN_ONLY
KEPT_OUT_OF_A_ROOM |= wave4.ROUTE_KEPT_OUT
READS_ACROSS_THE_ROOM |= wave4.ROUTE_READS_ACROSS
STARTS_WORK_ELSEWHERE |= wave4.ROUTE_STARTS_ELSEWHERE
KEPT_FOR_LATER_RUNS |= wave4.ROUTE_KEPT_FOR_LATER
RUNS_ON_THE_WORKSPACE |= wave4.ROUTE_ON_THE_WORKSPACE
READ_IN_A_LATER_RUN |= wave4.ROUTE_READ_IN_A_LATER_RUN

# Each class by name, the allowed ones first (the classification test reads it).
ROOM_CLASSES = {
    "allowed": ALLOWED_IN_A_ROOM, "allowed, reads narrowed": NARROWED_IN_A_ROOM,
    "allowed in the live turn, refused in a later run": STARTED_FROM_A_LIVE_TURN,
    "refused: writes memory or one person's own things": KEPT_OUT_OF_A_ROOM,
    "refused: reads what is not the room's (graph communities)": NOT_READ_IN_A_ROOM,
    "refused: reads what is not the room's": READS_ACROSS_THE_ROOM,
    "refused: starts work elsewhere": STARTS_WORK_ELSEWHERE,
    "refused: changes what later work does (stored instructions, settings)": KEPT_FOR_LATER_RUNS,
    "refused: files and commands": RUNS_ON_THE_WORKSPACE,
}
# Each refused class's sentence (an action no class names: NOT_CLEARED).
_SAID = ((KEPT_OUT_OF_A_ROOM, NOT_IN_A_ROOM), (NOT_READ_IN_A_ROOM, NOT_READ_HERE),
         (READS_ACROSS_THE_ROOM, NOT_READ_ACROSS), (STARTS_WORK_ELSEWHERE, NOT_STARTED_HERE),
         (KEPT_FOR_LATER_RUNS, NOT_KEPT_FOR_LATER), (RUNS_ON_THE_WORKSPACE, NOT_ON_THE_WORKSPACE),
         (STARTED_FROM_A_LIVE_TURN, NOT_FROM_A_LATER_RUN))

Execute = Callable[..., Awaitable[Dict[str, Any]]]


def allowed_in_a_room(action_name: str) -> bool:
    """Whether ``action_name`` is classified as allowed in a room's turn (with or without narrowed reads); one
    started from a live turn only in the live turn, never in a later run. Built-in module tools (PRD-297 §5.4)
    are taken by their registration rather than listed by name here."""
    if action_name in STARTED_FROM_A_LIVE_TURN:
        return not nobodys_authority()  # not in a later run, nor in a turn an end user asked for (PRD-303)
    if action_name in ALLOWED_IN_A_ROOM or action_name in NARROWED_IN_A_ROOM:
        return True
    from services.module_host.built_in.tools import built_in_tool_for

    return built_in_tool_for(action_name) is not None


def refused_in_a_room(action_name: str) -> bool:
    """Whether ``action_name`` is refused on the turn running now (a room's): any action not classified as
    allowed. Decided by the action's name alone, never by its params: an action that can, with any params, store
    instructions or a timer for a later run, or start work outside this turn, is refused whole."""
    if not in_a_room_turn():
        return False
    return not allowed_in_a_room(action_name)


def read_by_its_registry(action_name: str) -> bool:
    """Whether the action registry marks ``action_name`` a read (its ``permission_level``), by its name alone. An
    action with no definition, or whose definition cannot be read, is not a read. Every member of
    ``READ_IN_A_LATER_RUN`` is one (the later-run tests check it)."""
    try:
        from modules.tools.discovery import get_action_registry

        definition = get_action_registry().get(action_name)
    except Exception:  # noqa: BLE001 -- fails closed: not a read
        logger.exception("[rooms] could not read the definition of %s; not a read", action_name)
        return False
    return definition is not None and getattr(definition, "permission_level", None) == READ_LEVEL


def writes_in_a_later_run(action_name: str) -> bool:
    """Whether this is a room turn that runs reads only, and ``action_name`` is not permitted there: refused with
    ``reads_only_said``. A turn runs reads only when it runs with nobody's authority (``nobodys_authority``): a
    room's later run, a product's agent post, and a turn a product's end user asked for (PRD-303 D4). Platform
    actions must be on ``READ_IN_A_LATER_RUN``; built-in module tools (PRD-297 §5.4) run there only when their
    declared permission is ``read``. On any other turn, False."""
    if not nobodys_authority():
        return False
    from services.module_host.built_in.tools import built_in_tool_for

    built_in = built_in_tool_for(action_name)
    if built_in is not None:
        return built_in.permission != READ_LEVEL
    return action_name not in READ_IN_A_LATER_RUN


def reads_only_said() -> str:
    """The sentence an action refused on a turn that runs reads only answers with: an end user's turn's own, or a
    later run's (``LATER_READS_ONLY``)."""
    return READS_ONLY_FOR_AN_END_USER if asked_by_an_end_user() else LATER_READS_ONLY


def _said_for(action_name: str) -> str:
    """The sentence a refused call answers with."""
    if action_name in STARTED_FROM_A_LIVE_TURN and asked_by_an_end_user():
        return NOT_FOR_AN_END_USER
    return next((said for names, said in _SAID if action_name in names), NOT_CLEARED)


def decoded_in_a_room(params: Any) -> Any:
    """``params`` as the platform executor will run them: in a room's turn, a JSON string is decoded once, here
    (``PlatformActionExecutor.execute`` decodes one the same way), so the room's checks and the handler see one
    value; a string that is not JSON is left as it is (and refused). On any other turn, unchanged."""
    if not (in_a_room_turn() and isinstance(params, str)):
        return params
    try:
        return json.loads(params)
    except (json.JSONDecodeError, TypeError):
        return params


def kept_off_the_workspace(tool_name: str) -> Optional[Dict[str, Any]]:
    """In a room's turn, the refusal a workspace file or command tool answers with, before anything runs
    (``tool_name``: the workspace tool, or the file or command tool that reaches it); None on any other turn.
    Called where every route to the workspace's volume meets: ``exec_workspace.execute_gated_workspace_action``
    (every ``workspace_*`` tool, by its own name or through ``platform_execute``, and the file tools of
    ``exec_file_ops``) and, through ``runs_off_the_room``, ``exec_shell``'s commands, requests and SSH
    (``execute_command``, ``http_request``, ``ssh_execute``)."""
    if not in_a_room_turn():
        return None
    from modules.tools.execution.owner_reasons import refused

    return {**refused(NOT_ON_THE_WORKSPACE, NOT_IN_A_ROOM_REASON), "tool": tool_name}


def runs_off_the_room(run: Execute) -> Execute:
    """Wrap a command or request tool's executor (``run(executor, tool_name, parameters, ...)``): in a room's
    turn it answers ``kept_off_the_workspace``'s refusal and nothing runs; on any other turn it runs as before."""
    @functools.wraps(run)
    async def wrapped(executor: Any, tool_name: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        in_a_room = kept_off_the_workspace(tool_name)
        if in_a_room is not None:
            return in_a_room
        return await run(executor, tool_name, *args, **kwargs)
    return wrapped


async def room_task_work_refusal(executor: Any, action_name: str, params: Any) -> Optional[Dict[str, Any]]:
    """In a room's turn, the refusal for a task call ``room_ticket_rule`` refuses: one that assigns or moves a
    ticket, or changes the content of a ticket the room did not file or that no longer waits unassigned in the
    Inbox. None otherwise."""
    if not in_a_room_turn() or not isinstance(params, dict):
        return None
    if not await ticket_call_refused(executor, action_name, params):
        return None
    from modules.tools.execution.owner_reasons import refused

    return refused(NOT_STARTED_HERE, NOT_IN_A_ROOM_REASON)


def kept_to_the_room(execute: Execute) -> Execute:
    """Wrap ``PlatformActionExecutor.execute``: in a room's turn, the params are decoded once
    (``decoded_in_a_room``) and that same value is both judged and passed on; a call ``room_refusal`` refuses is
    refused before anything else runs, and so is a cancel of later work that is not this room's
    (``room_schedules.kept_to_this_rooms_work``: never named on a card) or a task call ``room_ticket_rule``
    refuses (``room_task_work_refusal``)."""
    @functools.wraps(execute)
    async def wrapped(self: Any, action_name: str, params: Any, caller_context: Any = None) -> Dict[str, Any]:
        params = decoded_in_a_room(params)
        refusal = (
            room_refusal(action_name, params)
            or await kept_to_this_rooms_work(self, action_name, params)
            or await room_task_work_refusal(self, action_name, params)
        )
        if refusal is not None:
            return refusal
        return await execute(self, action_name, params, caller_context)
    return wrapped


def room_refusal(action_name: str, params: Any) -> Optional[Dict[str, Any]]:
    """In a room's turn, the refusal a platform call answers with before anything runs: ``params`` that are not
    an object (``NOT_READABLE``), an action ``refused_in_a_room``, or on a turn that runs reads only (a later run,
    an end user's turn) one not on ``READ_IN_A_LATER_RUN`` (``reads_only_said``); None when it runs, and on any
    other turn."""
    if not in_a_room_turn():
        return None
    from modules.tools.execution.owner_reasons import refused

    if not isinstance(params, dict):
        return refused(NOT_READABLE, NOT_IN_A_ROOM_REASON)
    if refused_in_a_room(action_name):
        return refused(_said_for(action_name), NOT_IN_A_ROOM_REASON)
    if writes_in_a_later_run(action_name):
        return refused(reads_only_said(), NOT_IN_A_ROOM_REASON)
    return None


def no_instruction_is_approval() -> bool:
    """In a room's turn no one's instruction is a confirmation's approval (``human_directed`` is false): the card
    is raised, and answered by its asker (``services.rooms.approvals``)."""
    return in_a_room_turn()


def the_dial_skips_no_card() -> bool:
    """In a room's turn the full-autonomy dial skips no confirmation card."""
    return in_a_room_turn()


def asker_is_an_admin(db: Any, workspace_id: Any, caller_context: Any) -> bool:
    """In a room's turn, whether the asker (the mark's, never a parameter) is an active owner or admin of the
    workspace, or a super admin (the server-built caller context's ``system_role``, built for the asker). The
    full-autonomy dial makes no one an admin in a room. False on any other turn, and in a room's later run: nobody
    is there, so no one's authority is lent to it."""
    turn = current_room_turn()
    if turn is None or nobodys_authority() or not turn.asker_id:  # PRD-303: an end user is no one's admin
        return False
    from core.security.driving_user import driver_is_workspace_admin

    built = caller_context if isinstance(caller_context, dict) else {}
    return driver_is_workspace_admin(db, workspace_id, {"driving_user_id": turn.asker_id,
                                                        "system_role": built.get("system_role")})


# Workspace permissions required in a room's live turn, matching the HTTP board routes
# (``api/board_tasks.py``: POST requires ``missions:create``, PATCH requires ``missions:update``).
# Judged on the mark's asker (never a model parameter) and never bypassed by full autonomy.
ROOM_WORKSPACE_PERMISSIONS: Dict[str, str] = {
    "platform_create_task": "missions:create",
    "platform_update_task": "missions:update",
    "platform_propose_change": "missions:create",  # PRD-316: as POST /api/v1/changes
}


def asker_has_workspace_permission(
    db: Any, workspace_id: Any, permission: str, caller_context: Any,
) -> bool:
    """In a room's live turn, whether the mark's asker holds ``permission`` in ``workspace_id``
    (``modules.policy.roles.workspace_has_permission``). Fails closed on missing asker, missing db,
    later runs, or lookup errors; the full-autonomy dial never satisfies it."""
    turn = current_room_turn()
    if turn is None or nobodys_authority() or not turn.asker_id or workspace_id is None:
        return False
    from core.security.driving_user import SUPER_ADMIN
    from modules.policy.roles import WorkspaceRole, workspace_has_permission

    built = caller_context if isinstance(caller_context, dict) else {}
    if built.get("system_role") == SUPER_ADMIN:
        return workspace_has_permission(WorkspaceRole.OWNER.value, permission)
    if db is None:
        return False
    from modules.tools.discovery.handlers_module_pages import role_of_user

    try:
        with db.begin_nested():
            role = role_of_user(db, workspace_id, turn.asker_id, False)
    except Exception:  # noqa: BLE001 — an unreadable membership grants no permission
        logger.warning(
            "[rooms] workspace-permission lookup failed for user %s in %s",
            turn.asker_id, workspace_id, exc_info=True,
        )
        return False
    return workspace_has_permission(role, permission)


def room_permission_denial(
    db: Any, workspace_id: Any, action_name: str, caller_context: Any,
) -> Optional[Dict[str, Any]]:
    """In a room's turn, deny an action in ``ROOM_WORKSPACE_PERMISSIONS`` when the mark's asker
    does not hold the required workspace permission; None otherwise (or outside a room)."""
    if not in_a_room_turn():
        return None
    required = ROOM_WORKSPACE_PERMISSIONS.get(action_name)
    if required is None:
        return None
    if asker_has_workspace_permission(db, workspace_id, required, caller_context):
        return None
    logger.warning(
        "[rooms] %s denied in room — asker lacks workspace permission '%s' (workspace=%s)",
        action_name, required, workspace_id,
    )
    return {
        "success": False,
        "permission_denied": True,
        "required_permission": required,
        "error": f"Action '{action_name}' requires workspace permission '{required}'.",
    }


def read_as_the_room(action_name: str, params: Any) -> Any:
    """``params`` for the handler: in a room's turn, a call in ``READ_AS_NO_ONE`` carries no person; in a room's
    later run, and in a turn a product's end user asked for (PRD-303), no call does (no person drives it, so a
    person key it carries was not set by the server)."""
    if not (in_a_room_turn() and isinstance(params, dict)):
        return params
    if action_name not in READ_AS_NO_ONE and not nobodys_authority():
        return params
    return {key: value for key, value in params.items() if key not in PERSON_PARAMS}


def the_askers_words(chat_id: Any) -> Tuple[Any, ...]:
    """The conditions ``handlers_board_task_review.owner_words`` reads a chat's ``user`` messages under, as the
    words of the person the call is made for. In the room's own turn: the asker's messages alone, never another
    member's. Anywhere else, a room's messages are no one's words (none is read): a personal chat reads as
    before."""
    from sqlalchemy import exists, false

    from core.models.core import Chat, Message
    from core.models.rooms import CHAT_KIND_ROOM

    turn = current_room_turn()
    if turn is not None and str(turn.room_id) == str(chat_id):
        # No person asked (an end user's turn, PRD-303; a mark naming no one): no message is anyone's words.
        return (Message.author_user_id == turn.asker_id,) if turn.asker_id else (false(),)
    return (~exists().where(Chat.id == Message.chat_id, Chat.kind == CHAT_KIND_ROOM),)


def seen_in_a_room(memories: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``memories`` as a room's turn may read them: in a room, by the rule the prompt's own recall reads under
    (``consumers.chatbot.smart_memory``) with no viewer and no stored chat transcript: no private row, no
    record of another conversation, no operational noise; else unchanged. No relevance floor: the search
    ranks its own results. Nor any of the memory tool's notes, by the rule the tool's own commands read under
    (``memory_tool.notes_kept_from_this_turn``)."""
    kept = list(memories)
    if not in_a_room_turn():
        return kept
    from modules.memory.injection_filter import (CHAT_TRANSCRIPT_CONTENT_TYPES, EXCLUDED_INJECTION_CONTENT_TYPES,
                                                 filter_injectable_memories)
    from modules.memory.memory_tool import without_notes_kept_from_this_turn

    shown = filter_injectable_memories(kept, floor=0, viewer_subject_id=None,
                                       excluded_types=EXCLUDED_INJECTION_CONTENT_TYPES | CHAT_TRANSCRIPT_CONTENT_TYPES)
    return without_notes_kept_from_this_turn(shown)


__all__ = ["LATER_READS_ONLY", "READ_IN_A_LATER_RUN", "ROOM_WORKSPACE_PERMISSIONS", "read_by_its_registry",
           "writes_in_a_later_run", "asker_has_workspace_permission", "asker_is_an_admin",
           "no_instruction_is_approval", "room_permission_denial", "room_task_work_refusal", "the_dial_skips_no_card", "ALLOWED_IN_A_ROOM",
           "KEPT_FOR_LATER_RUNS", "KEPT_IN_THE_ROOMS_FIELD", "KEPT_OUT_OF_A_ROOM", "NARROWED_IN_A_ROOM", "NOT_CLEARED",
           "NOT_FOR_AN_END_USER", "READS_ONLY_FOR_AN_END_USER", "reads_only_said",
           "NOT_KEPT_FOR_LATER", "NOT_READABLE", "ROOM_CLASSES", "allowed_in_a_room", "decoded_in_a_room",
           "room_refusal", "NOT_IN_A_ROOM", "NOT_ON_THE_WORKSPACE", "NOT_READ_ACROSS", "NOT_READ_HERE",
           "NOT_READ_IN_A_ROOM", "NOT_STARTED_HERE", "READS_ACROSS_THE_ROOM", "READ_AS_NO_ONE", "RUNS_ON_THE_WORKSPACE",
           "STARTED_FROM_A_LIVE_TURN", "STARTS_WORK_ELSEWHERE", "NOT_FROM_A_LATER_RUN", "kept_off_the_workspace", "kept_to_the_room",
           "read_as_the_room", "refused_in_a_room", "runs_off_the_room", "seen_in_a_room", "the_askers_words"]
