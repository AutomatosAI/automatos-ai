"""PRD-299 Wave 1 (US-105, section 5.7): the action list for a server key.

Every platform action the registry holds (``modules.tools.discovery.platform_actions.register_all_actions``)
has exactly one entry here:

- ``SCOPE_OF``: an action a key may one day be offered, with the scope that will allow it (D7): the action's
  own registry category, with ``:read`` when its permission level is read and ``:write`` for anything else
  (write, internal_write, external_write and destructive alike), except an action a scope already grants
  exactly, which keeps that scope (``KEEPS_ITS_SCOPE``, PRD-299 section 5.2);
- ``EXCLUDED``: an action a key is never offered, with its reason from the closed list ``REASONS``.

``OFFERED`` is the actions a key may call today: the union of one tuple per scope
(``OFFERED_BY_SCOPE``), opened one scope at a time and only from ``SCOPE_OF``.

orchestrator/tests/test_prd299_w1_action_list.py holds this list equal to the registry in both directions, so
a new action with no entry fails CI, and so does an entry for an action that is gone. A built-in module's
tools (PRD-297, ``ModuleHost.add_tool``) are not here: they are registered only when a deployment names the
module, and are kept out of the registry's core listings.

Pure data: this file imports nothing from the app, as ``core.security.widget_scopes`` does not.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import FrozenSet, Mapping, Tuple

# The closed list of reasons (PRD-299 section 5.7). The route list adds its own reasons for routes.
A_PERSON_ONLY = "a-person-only"
PLATFORM_ADMIN = "platform-admin"
KEYS_AND_SECRETS = "keys-and-secrets"
MONEY = "money"
APPS = "apps"
PLUMBING = "plumbing"
# Wave 3 added three: what only a module's own key reaches (PRD-288 D44), what an offered action already gives a
# key, and what is drawn from more than a key may read.
A_MODULES_OWN_KEY = "a-modules-own-key"
ANOTHER_ACTION = "another-action"
PAST_A_KEYS_READS = "past-a-keys-reads"
REASONS: FrozenSet[str] = frozenset({A_PERSON_ONLY, PLATFORM_ADMIN, KEYS_AND_SECRETS, MONEY, APPS, PLUMBING,
                                     A_MODULES_OWN_KEY, ANOTHER_ACTION, PAST_A_KEYS_READS})

READ_SUFFIX = ":read"
WRITE_SUFFIX = ":write"

# PRD-299 section 5.2: where a scope already grants exactly that action, the action keeps that scope. A key
# starts a Playbook's run with playbooks:execute on POST /api/workflow-recipes/{id}/execute (PRD-274), so the
# same key starts it here; playbooks:write is making, changing and deleting a Playbook.
KEEPS_ITS_SCOPE: Mapping[str, str] = MappingProxyType({
    "platform_execute_playbook": "playbooks:execute",
})

# PRD-299 section 5.2: a category whose own name is already a scope's word with another meaning takes a word
# of its own. reports:write reports an agent's reply in the key's own chats (PRD-274), so the reports
# category, which is the reports agents file, is agent_reports: a key holding reports:write gains nothing here.
ITS_OWN_WORD: Mapping[str, str] = MappingProxyType({
    "reports": "agent_reports",
})

# The scope that will allow each action a key may one day be offered, by category.
SCOPE_OF: Mapping[str, str] = MappingProxyType({
    # agents
    "platform_fleet_status": "agents:read",
    "platform_get_agent": "agents:read",
    "platform_get_agent_heartbeat": "agents:read",
    "platform_list_agents": "agents:read",
    "platform_recommend_agent": "agents:read",
    "platform_assign_plugin_to_agent": "agents:write",
    "platform_assign_skill_to_agent": "agents:write",
    "platform_configure_agent_heartbeat": "agents:write",
    "platform_create_agent": "agents:write",
    "platform_delete_agent": "agents:write",
    "platform_unassign_skill_from_agent": "agents:write",
    "platform_update_agent": "agents:write",
    # analytics
    "platform_get_activity_feed": "analytics:read",
    "platform_get_agent_ranking": "analytics:read",
    "platform_get_bottlenecks": "analytics:read",
    "platform_get_completion_time": "analytics:read",
    "platform_get_cost_breakdown": "analytics:read",
    "platform_get_cost_per_execution": "analytics:read",
    "platform_get_efficiency_score": "analytics:read",
    "platform_get_error_rates": "analytics:read",
    "platform_get_llm_usage": "analytics:read",
    "platform_get_peak_hours": "analytics:read",
    "platform_get_predictive_alerts": "analytics:read",
    "platform_get_queue_depth": "analytics:read",
    "platform_get_sla_compliance": "analytics:read",
    "platform_get_success_rate": "analytics:read",
    "platform_workspace_stats": "analytics:read",
    # blog
    "platform_get_blog_post": "blog:read",
    "platform_list_blog_posts": "blog:read",
    "platform_create_blog_post": "blog:write",
    "platform_generate_cover_image": "blog:write",
    "platform_publish_blog_post": "blog:write",
    "platform_update_blog_post": "blog:write",
    # channels
    "platform_list_channels": "channels:read",
    # codegraph
    "platform_codegraph_architecture": "codegraph:read",
    "platform_codegraph_call_graph": "codegraph:read",
    "platform_codegraph_dependencies": "codegraph:read",
    "platform_codegraph_get_symbol": "codegraph:read",
    "platform_codegraph_list_projects": "codegraph:read",
    "platform_codegraph_search": "codegraph:read",
    "platform_codegraph_index": "codegraph:write",
    "platform_codegraph_reindex": "codegraph:write",
    "platform_codegraph_set_auto_reindex": "codegraph:write",
    # coding_sandbox
    "sandbox_list": "coding_sandbox:read",
    "sandbox_read_artifacts": "coding_sandbox:read",
    "sandbox_sync_repo": "coding_sandbox:read",
    "sandbox_create": "coding_sandbox:write",
    "sandbox_destroy": "coding_sandbox:write",
    "sandbox_exec": "coding_sandbox:write",
    # configuration
    "platform_get_power_mode": "configuration:read",
    # deliverables
    "platform_get_deliverable": "deliverables:read",
    "platform_list_deliverables": "deliverables:read",
    # discovery
    "platform_list_datasources": "discovery:read",
    "platform_list_llms": "discovery:read",
    # documents
    "platform_get_brand_kit": "documents:read",
    "platform_get_template_schema": "documents:read",
    "platform_grep_documents": "documents:read",
    "platform_list_documents": "documents:read",
    "platform_list_templates": "documents:read",
    "platform_read_document": "documents:read",
    "platform_search_documents": "documents:read",
    "platform_create_template": "documents:write",
    "platform_delete_document": "documents:write",
    "platform_reprocess_document": "documents:write",
    "platform_update_template": "documents:write",
    "platform_upload_document": "documents:write",
    # governance
    "platform_check_budget": "governance:read",
    "platform_get_blueprint": "governance:read",
    "platform_list_blueprints": "governance:read",
    "platform_validate_agent": "governance:read",
    "platform_ask_human": "governance:write",
    "platform_create_blueprint": "governance:write",
    "platform_update_blueprint": "governance:write",
    # graph
    "platform_graph_impact": "graph:read",
    "platform_graph_neighbors": "graph:read",
    "platform_graph_path": "graph:read",
    "platform_graph_stats": "graph:read",
    "platform_query_graph": "graph:read",
    # marketplace
    "platform_browse_marketplace_agents": "marketplace:read",
    "platform_browse_marketplace_plugins": "marketplace:read",
    "platform_browse_marketplace_skills": "marketplace:read",
    "platform_search_packages": "marketplace:read",
    "platform_install_marketplace_agent": "marketplace:write",
    "platform_install_plugin": "marketplace:write",
    "platform_install_skill": "marketplace:write",
    # memory
    "platform_browse_memories": "memory:read",
    "platform_search_memory": "memory:read",
    "platform_delete_memory": "memory:write",
    "platform_store_memory": "memory:write",
    # missions
    "platform_get_mission": "missions:read",
    "platform_list_missions": "missions:read",
    "platform_cancel_mission": "missions:write",
    "platform_create_mission": "missions:write",
    "platform_pause_mission": "missions:write",
    "platform_replan_mission": "missions:write",
    "platform_resume_mission": "missions:write",
    "platform_update_mission_plan": "missions:write",
    # notifications
    "platform_notify_owner": "notifications:write",
    # onboarding
    "platform_get_intake_status": "onboarding:read",
    "platform_scan_business_site": "onboarding:write",
    # playbooks
    "platform_get_playbook": "playbooks:read",
    "platform_get_playbook_execution": "playbooks:read",
    "platform_list_playbooks": "playbooks:read",
    "platform_add_playbook_step": "playbooks:write",
    "platform_create_playbook": "playbooks:write",
    "platform_delete_playbook": "playbooks:write",
    "platform_delete_playbook_step": "playbooks:write",
    "platform_execute_playbook": "playbooks:execute",  # KEEPS_ITS_SCOPE
    "platform_schedule_playbook": "playbooks:write",
    "platform_update_playbook": "playbooks:write",
    "platform_update_playbook_step": "playbooks:write",
    # reports
    "platform_browse_reports": "agent_reports:read",  # ITS_OWN_WORD
    "platform_get_latest_report": "agent_reports:read",  # ITS_OWN_WORD
    # scheduling
    "platform_get_schedule": "scheduling:read",
    "platform_list_scheduled_tasks": "scheduling:read",
    "platform_cancel_scheduled_task": "scheduling:write",
    "platform_schedule_task": "scheduling:write",
    # settings
    "platform_get_auto_reporting_prefs": "settings:read",
    "platform_get_autonomy_level": "settings:read",
    "platform_update_auto_reporting_prefs": "settings:write",
    # shopify
    "platform_shopify_sync_status": "shopify:read",
    # skills
    "platform_get_skill_content": "skills:read",
    "platform_create_workspace_skill": "skills:write",
    "platform_delete_workspace_skill": "skills:write",
    "platform_run_skill_script": "skills:write",
    "platform_update_skill": "skills:write",
    # socials
    "platform_get_social_history": "socials:read",
    "platform_get_social_plan": "socials:read",
    "platform_get_social_plan_slots": "socials:read",
    "platform_get_social_post": "socials:read",
    "platform_list_social_posts": "socials:read",
    "platform_add_social_topics": "socials:write",
    "platform_create_social_post": "socials:write",
    "platform_submit_social_post": "socials:write",
    "platform_update_social_post": "socials:write",
    # tasks
    "platform_board_snapshot": "tasks:read",
    "platform_board_summary": "tasks:read",
    "platform_get_task": "tasks:read",
    "platform_list_tasks": "tasks:read",
    "platform_assign_task": "tasks:write",
    "platform_create_task": "tasks:write",
    "platform_update_task": "tasks:write",
    "platform_update_task_status": "tasks:write",
    # team
    "platform_list_members": "team:read",
    "platform_remove_member": "team:write",
    # watches
    "platform_get_watch": "watches:read",
    "platform_list_watches": "watches:read",
    "platform_cancel_watch": "watches:write",
    "platform_create_watch": "watches:write",
    # web
    "platform_web_fetch": "web:read",
    "platform_web_search": "web:read",
    # widgets
    "platform_get_widget_config": "widgets:read",
    "platform_update_widget_config": "widgets:write",
    # workspace
    "platform_get_workspace_info": "workspace:read",
    "platform_list_workspace_plugins": "workspace:read",
    "platform_list_workspace_skills": "workspace:read",
    # workspace_exec
    "workspace_exec": "workspace_exec:write",
    # workspace_files
    "workspace_grep": "workspace_files:read",
    "workspace_list_dir": "workspace_files:read",
    "workspace_read_file": "workspace_files:read",
    "workspace_get_public_url": "workspace_files:write",
    "workspace_write_file": "workspace_files:write",
    # workspace_git
    "workspace_git": "workspace_git:write",
    # workspace_render
    "workspace_html_to_png": "workspace_render:write",
})

# Never offered to a key, with the reason. A line's comment says why, where the reason needs judgment.
EXCLUDED: Mapping[str, str] = MappingProxyType({
    # platform-admin: every admin_only and super_admin_only action (D9), and one read of the install's own settings.
    "platform_change_module_page": PLATFORM_ADMIN,
    "platform_configure_channel": PLATFORM_ADMIN,
    "platform_connect_app": PLATFORM_ADMIN,
    "platform_connect_channel": PLATFORM_ADMIN,
    "platform_create_routing_rule": PLATFORM_ADMIN,
    "platform_disconnect_app": PLATFORM_ADMIN,
    "platform_get_alerts": PLATFORM_ADMIN,
    "platform_get_logs": PLATFORM_ADMIN,
    "platform_get_system_health": PLATFORM_ADMIN,
    "platform_install_package": PLATFORM_ADMIN,
    "platform_invite_member": PLATFORM_ADMIN,
    "platform_list_services": PLATFORM_ADMIN,
    "platform_list_system_settings": PLATFORM_ADMIN,  # the install's own settings, not the workspace's; only the super admin writes them
    "platform_query_loki_logs": PLATFORM_ADMIN,
    "platform_query_prometheus": PLATFORM_ADMIN,
    "platform_revoke_api_key": PLATFORM_ADMIN,
    "platform_save_dashboard": PLATFORM_ADMIN,
    "platform_set_autonomy_level": PLATFORM_ADMIN,
    "platform_set_member_role": PLATFORM_ADMIN,
    "platform_set_power_mode": PLATFORM_ADMIN,
    "platform_set_skill_script_execution": PLATFORM_ADMIN,
    "platform_show_key_card": PLATFORM_ADMIN,
    "platform_start_channel": PLATFORM_ADMIN,
    "platform_stop_channel": PLATFORM_ADMIN,
    "platform_uninstall_plugin": PLATFORM_ADMIN,
    "platform_update_brand_kit": PLATFORM_ADMIN,
    "platform_update_system_setting": PLATFORM_ADMIN,
    "platform_update_workspace_settings": PLATFORM_ADMIN,
    # keys-and-secrets: minting, reading or revoking keys and credentials (the admin ones are platform-admin above).
    "platform_list_api_keys": KEYS_AND_SECRETS,  # lists the workspace's keys and their scopes
    # apps: Composio and connector actions (D12). Partner packs and MCP-out tools are never registered here.
    "platform_assign_tool_to_agent": APPS,  # gives an agent a Composio app
    "platform_list_connected_apps": APPS,  # the workspace's Composio connections
    "platform_list_tools": APPS,  # half its answer is the Composio app catalogue with the workspace's connections
    "platform_shopify_sync_catalog": APPS,  # pulls the connected Shopify store through its connection
    "platform_unassign_tool_from_agent": APPS,  # takes a Composio app from an agent
    # money: plans, billing and quotas.
    "platform_update_onboarding": MONEY,  # sets the workspace's plan and plan limits, as well as the onboarding stage
    # a-person-only: a person's chat or room turn with Auto, a card, a click, or deciding an approval (D2, D3).
    "platform_acknowledge_report": A_PERSON_ONLY,  # the owner's approval of an agent's report, which files it as approved knowledge; a key never decides one (D3)
    "platform_approve_mission": A_PERSON_ONLY,  # decides a Mission plan's approval; a key never decides one (D3)
    "platform_ask_agent": A_PERSON_ONLY,  # only in a room's live turn (its mark), for the person the chain acts for; refused elsewhere
    "platform_ask_orchestrator": A_PERSON_ONLY,  # asks Auto mid-run, bound to the calling run's server-set task; Auto stays a person's (D2)
    "platform_cancel_follow_up": A_PERSON_ONLY,  # cancels the person's own follow-up from Auto; refused for no person or not Auto
    "platform_checkpoint_thread": A_PERSON_ONLY,  # checkpoints the current conversation, by the server-set chat
    "platform_find_agent": A_PERSON_ONLY,  # only in a room's live turn (its mark), for the person the chain acts for; refused elsewhere
    "platform_get_brief": A_PERSON_ONLY,  # the person's brief; a call made for nobody is refused
    "platform_harness_apply": A_PERSON_ONLY,  # runs only as the resume of the owner's Approve click on a HARNESS card
    "platform_list_dashboard_sources": A_PERSON_ONLY,  # a dashboard is made and read by a person (PRD-300): its service judges the asking person, and a key has none
    "platform_list_follow_ups": A_PERSON_ONLY,  # the person's own follow-ups from Auto; refused for no person or not Auto
    "platform_my_actions": A_PERSON_ONLY,  # what Auto did in the asking person's chats; with no person it reads nothing
    "platform_offer_replies": A_PERSON_ONLY,  # reply chips under Auto's question in a person's chat; chat only
    "platform_propose_brand_kit": A_PERSON_ONLY,  # files an approval card on the calling agent's own ticket (server-set); a key has no ticket
    "platform_read_dashboard": A_PERSON_ONLY,  # a dashboard is a person's (PRD-300), as above
    "platform_reject_mission": A_PERSON_ONLY,  # declines a Mission plan's approval; a key never decides one (D3)
    "platform_reply_to_ask": A_PERSON_ONLY,  # only in a room's live turn (its mark), answering an ask addressed to the calling agent
    "platform_resume_context": A_PERSON_ONLY,  # where the person left off: their threads, by the server-set user
    "platform_room_summary": A_PERSON_ONLY,  # only in a room's live turn: keeps the summary in that room's field; refused elsewhere
    "platform_save_approved_brand_kit": A_PERSON_ONLY,  # saves only what the owner's Approve click on that card approved
    "platform_schedule_follow_up": A_PERSON_ONLY,  # Auto's check-back in the person's own chat; refused for no person or not Auto
    "platform_search_chat_history": A_PERSON_ONLY,  # the asking person's own chats, or the room of the turn; with no person it reads nothing
    "platform_suggest_next_step": A_PERSON_ONLY,  # a check-in's suggestion card for a person; refused without a check-in's server-set run
    "platform_try_dashboard_feed": A_PERSON_ONLY,  # a dashboard is a person's (PRD-300), as above
    # plumbing: the platform's own jobs, telemetry and Auto's own catalogue search, and what only a run's own
    # agents or a ticket session's folder can use.
    "platform_field_inject": PLUMBING,  # writes into a Mission's shared field, its agents' own working memory; a key has no Mission run
    "platform_field_query": PLUMBING,  # reads a Mission's shared field, as above; a key reads a Mission through missions:read
    "platform_field_stability": PLUMBING,  # measures a Mission's shared field, as above
    "platform_find_tools": PLUMBING,  # Auto's catalogue search for platform_execute; a key searches with find_action, by its scopes
    "platform_get_workspace_errors": PLUMBING,  # raw error text of failed LLM calls and tool runs, the platform's own telemetry
    "platform_harness_history": PLUMBING,  # the HARNESS job's own run records (iterations, coverage, convergence)
    "platform_harness_status": PLUMBING,  # the state of the weekly HARNESS review job (running, failed, scheduled)
    "platform_harness_trigger": PLUMBING,  # schedules the background HARNESS job now
    "platform_link_report_to_task": PLUMBING,  # the agents' own record of their work: a report linked to a finished ticket is filed as approved knowledge
    "platform_render_preview": PLUMBING,  # draws a page into a ticket session's folder; a key's call has no session, and it refuses
    "platform_send_notification": PLUMBING,  # raises the platform's own events (an approval waiting, a failed payment); a key's message to the owner is platform_notify_owner
    "platform_submit_report": PLUMBING,  # an agent's own report, filed under that agent's name into the knowledge Auto quotes; a key is no agent
    # a-modules-own-key: a module's records and its page. The module's own key reads and writes its own module's
    # records over the records routes (records:read, records:write, PRD-288 D44), and those routes refuse every
    # other key; this route is no wider.
    "platform_change_module_record": A_MODULES_OWN_KEY,
    "platform_create_module_record": A_MODULES_OWN_KEY,
    "platform_get_module_record": A_MODULES_OWN_KEY,
    "platform_list_module_records": A_MODULES_OWN_KEY,
    "platform_read_module_page": A_MODULES_OWN_KEY,
    # another-action: an offered action already gives a key what this one would.
    "platform_get_memory_stats": ANOTHER_ACTION,  # platform_browse_memories and platform_search_memory give a key its facts; these counts sample every tier, agents' and private facts included
    "platform_load_skill": ANOTHER_ACTION,  # platform_get_skill_content gives a key a skill's text, and only of a skill the workspace owns or switched on
    "platform_wait_for_task": ANOTHER_ACTION,  # platform_get_task reads the same ticket; this one holds the call, and one of the route's slots, for up to a minute and a half
    # past-a-keys-reads: the answer is drawn from more than a key may read, and no rule holds it to the key's share.
    "platform_graph_communities": PAST_A_KEYS_READS,  # a community's title and summary were written from every document in it, the ones a key cannot read included
    "platform_query_data": PAST_A_KEYS_READS,  # runs SQL on every database the workspace connected; a key carries no list of which it may reach
})

# The actions a key may call today, one tuple per category (PRD-299 US-102). A category opens by filling its
# tuple from SCOPE_OF; each name keeps the scope SCOPE_OF gives it (core.security.server_key_scopes.ACTION_SCOPES).
OFFERED_TASKS = (
    # US-103: the board, as GET /api/v1/tasks and GET /api/v1/tasks/{id} give it to a key.
    # platform_wait_for_task is never offered (EXCLUDED): a key reads the ticket again with platform_get_task.
    "platform_board_snapshot",
    "platform_board_summary",
    "platform_get_task",
    "platform_list_tasks",
)
OFFERED_AGENTS = (
    # US-103: the workspace's agents as the owner reads them, less a session agent's working directory
    # (a folder on its person's computer). platform_fleet_status names an agent's work only where the key
    # also reads that work's category, and counts open questions in place of naming them
    # (modules/tools/discovery/fleet_key_view.py). platform_recommend_agent embeds the objective once (a
    # search's embedding) and writes nothing. Every agents read is offered.
    "platform_fleet_status",
    "platform_get_agent",
    "platform_get_agent_heartbeat",
    "platform_list_agents",
    "platform_recommend_agent",
)
OFFERED_PLAYBOOKS = (
    # US-103: the workspace's Playbooks as the owner reads them (their steps, inputs and timers) and their
    # runs' results, the question a run stopped on included (modules/tools/discovery/playbook_key_reads.py).
    # A run's card number, and finding a run by it, are the board's: only with tasks:read as well.
    # platform_get_playbook_execution reads a step's whole output from the step's stored log when asked.
    "platform_get_playbook",
    "platform_get_playbook_execution",
    "platform_list_playbooks",
)
OFFERED_MISSIONS = (
    # US-103: the workspace's Missions, their plans, steps and results (a step's question to the owner
    # included), never what a person keeps of one: who started it, its settings and chat, a replan's notes
    # (modules/tools/discovery/mission_key_view.py). Its cards' numbers, and naming a Mission by one or by
    # its title, are the board's: only with tasks:read as well.
    "platform_get_mission",
    "platform_list_missions",
)
OFFERED_DOCUMENTS = (
    # US-103: the knowledge documents no team limits and no person keeps (services/document_key_access.py, the
    # rule GET /api/documents and POST /api/documents/search hold a key to), the templates and the brand kit.
    # platform_grep_documents (wave 3) matches only those documents' stored text, with its pattern's length and
    # its search's time bounded.
    "platform_get_brand_kit",
    "platform_get_template_schema",
    "platform_grep_documents",
    "platform_list_documents",
    "platform_list_templates",
    "platform_read_document",
    "platform_search_documents",
)
OFFERED_DELIVERABLES = (
    # US-103: the workspace's Deliverables as every member's Deliverables page lists them (no row of
    # v_workspace_outputs is limited to a team or kept by a person), each with its text on request and no link.
    "platform_get_deliverable",
    "platform_list_deliverables",
)
OFFERED_MEMORY = (
    # US-103: the workspace's own tier, less what an audience limits and what is private to a person, as
    # GET /api/memory gives a key (modules/tools/discovery/memory_key_reads.py). platform_get_memory_stats is
    # never offered (EXCLUDED).
    "platform_browse_memories",
    "platform_search_memory",
)

# PRD-299 Wave 3 (US-301): the reads of the catalogue's other categories. Each tuple holds the reads of its
# category whose answer is the workspace's own and no person's; a read that stays in SCOPE_OF has its reason
# beside its tuple, and PRD-299 section 5.4 says what each offered read gives a key.
OFFERED_ANALYTICS = (
    # What the workspace's models cost and how its runs went, as counts and sums. platform_workspace_stats
    # counts only the documents a key can read; platform_get_agent_ranking names an agent only with agents:read.
    # platform_get_activity_feed gives each kind of entry (a ticket, a Playbook's run, an agent's routine) only
    # where the key also holds that kind's read scope, and a chat by its title alone, never its words.
    "platform_get_activity_feed",
    "platform_get_agent_ranking",
    "platform_get_bottlenecks",
    "platform_get_completion_time",
    "platform_get_cost_breakdown",
    "platform_get_cost_per_execution",
    "platform_get_efficiency_score",
    "platform_get_error_rates",
    "platform_get_llm_usage",
    "platform_get_peak_hours",
    "platform_get_predictive_alerts",
    "platform_get_queue_depth",
    "platform_get_sla_compliance",
    "platform_get_success_rate",
    "platform_workspace_stats",
)
OFFERED_GRAPH = (
    # The Knowledge Graph as a key's document reads see it: only what comes from documents no team limits and
    # no person keeps (core.security.surface.reads_only_the_shared). platform_graph_stats counts that view.
    # platform_graph_communities is never offered (EXCLUDED).
    "platform_graph_impact",
    "platform_graph_neighbors",
    "platform_graph_path",
    "platform_graph_stats",
    "platform_query_graph",
)
OFFERED_CODEGRAPH = (
    # The code projects the workspace indexed: no project is a team's or a person's.
    "platform_codegraph_architecture",
    "platform_codegraph_call_graph",
    "platform_codegraph_dependencies",
    "platform_codegraph_get_symbol",
    "platform_codegraph_list_projects",
    "platform_codegraph_search",
)
OFFERED_GOVERNANCE = (
    # The workspace's blueprints and an agent's check against one. platform_check_budget gives a Mission's
    # spend and whether it is near or past its budget, never the ceiling the owner set (missions:read
    # withholds that too).
    "platform_check_budget",
    "platform_get_blueprint",
    "platform_list_blueprints",
    "platform_validate_agent",
)
OFFERED_SETTINGS = (
    # Two of the workspace's own settings, read only; no person's preferences.
    "platform_get_auto_reporting_prefs",
    "platform_get_autonomy_level",
)
OFFERED_CONFIGURATION = (
    "platform_get_power_mode",
)
OFFERED_DISCOVERY = (
    # platform_list_datasources counts only the documents a key can read, and names no connected database:
    # those are the database category's.
    "platform_list_datasources",
    "platform_list_llms",
)
OFFERED_WORKSPACE = (
    # platform_get_workspace_info counts only the documents a key can read.
    "platform_get_workspace_info",
    "platform_list_workspace_plugins",
    "platform_list_workspace_skills",
)
OFFERED_SCHEDULING = (
    # The workspace's scheduled tasks, less who made each. platform_get_schedule gives each other kind of
    # entry (a routine, a Playbook's timer, a Mission's or a ticket's deadline, a social post) only where the
    # key also holds that kind's read scope.
    "platform_get_schedule",
    "platform_list_scheduled_tasks",
)
OFFERED_BLOG = (
    "platform_get_blog_post",
    "platform_list_blog_posts",
)
OFFERED_SOCIALS = (
    # platform_get_social_post names no person: not who made or approved the post, and not a reviewer.
    "platform_get_social_history",
    "platform_get_social_plan",
    "platform_get_social_plan_slots",
    "platform_get_social_post",
    "platform_list_social_posts",
)
OFFERED_MARKETPLACE = (
    # platform_browse_marketplace_agents lists to a key only the agents the marketplace approved.
    "platform_browse_marketplace_agents",
    "platform_browse_marketplace_plugins",
    "platform_browse_marketplace_skills",
    "platform_search_packages",
)
OFFERED_SKILLS = (
    # A skill of the marketplace's catalogue the workspace switched on, or one the workspace owns.
    # platform_load_skill is never offered (EXCLUDED).
    "platform_get_skill_content",
)
OFFERED_CHANNELS = (
    "platform_list_channels",
)
OFFERED_SHOPIFY = (
    # The last sync's state, counts and times; a failed sync's stored error text is not given.
    "platform_shopify_sync_status",
)

# PRD-299 Wave 3, second part (US-301): the reads that needed a decision. PRD-299 section 5.4 says what each
# gives a key.
OFFERED_WEB = (
    # A search of the web and a fetch of one public page, through the install, inside the key's rate limit.
    "platform_web_fetch",
    "platform_web_search",
)
OFFERED_ONBOARDING = (
    # A business site scan's state and counts; a failed scan's stored text is not given.
    "platform_get_intake_status",
)
OFFERED_TEAM = (
    # The workspace's members: name, email, role and joining date.
    "platform_list_members",
)
OFFERED_REPORTS = (
    # The reports the workspace's agents filed, without their cost figures (those are analytics:read's). The
    # scope is agent_reports:read (ITS_OWN_WORD).
    "platform_browse_reports",
    "platform_get_latest_report",
)
# The workspace's volume and its coding sandboxes. Every action here waits for a person on a key's call, the
# reads too (WAITS_FOR_A_PERSON, READS_THAT_WAIT): the volume holds what no scope narrows.
OFFERED_WORKSPACE_FILES = (
    "workspace_grep",
    "workspace_list_dir",
    "workspace_read_file",
)
OFFERED_CODING_SANDBOX = (
    "sandbox_list",
    "sandbox_read_artifacts",
    "sandbox_sync_repo",
)
OFFERED_WATCHES = (
    "platform_get_watch",
    "platform_list_watches",
)
OFFERED_WIDGETS = (
    # The chat widget's visitor settings, without where its callbacks go.
    "platform_get_widget_config",
)


# PRD-299 Wave 2 (US-201): what a key changes, one tuple per write scope. A call that asks for confirmation
# (each category's delete) never runs on the key's call: it raises its approval and waits for a person
# (US-202, services/mcp_server/approvals.py). Work a write starts that runs later is the workspace's own
# (core/security/surface.py).
WRITES_TASKS = (
    "platform_assign_task",
    "platform_create_task",
    "platform_update_task",
    "platform_update_task_status",
)
# platform_assign_plugin_to_agent waits for a person (WAITS_FOR_A_PERSON): a plugin brings commands, hooks,
# agents and skills with scripts, which widen what an agent may run.
WRITES_AGENTS = (
    "platform_assign_plugin_to_agent",
    "platform_assign_skill_to_agent",
    "platform_configure_agent_heartbeat",
    "platform_create_agent",
    "platform_delete_agent",
    "platform_unassign_skill_from_agent",
    "platform_update_agent",
)
WRITES_PLAYBOOKS = (
    "platform_add_playbook_step",
    "platform_create_playbook",
    "platform_delete_playbook",
    "platform_delete_playbook_step",
    "platform_schedule_playbook",
    "platform_update_playbook",
    "platform_update_playbook_step",
)
RUNS_PLAYBOOKS = (
    "platform_execute_playbook",
)
WRITES_MISSIONS = (
    "platform_cancel_mission",
    "platform_create_mission",
    "platform_pause_mission",
    "platform_replan_mission",
    "platform_resume_mission",
    "platform_update_mission_plan",
)
WRITES_DOCUMENTS = (
    "platform_create_template",
    "platform_delete_document",
    "platform_reprocess_document",
    "platform_update_template",
    "platform_upload_document",
)
WRITES_MEMORY = (
    "platform_delete_memory",
    "platform_store_memory",
)

# PRD-299 Wave 3, second part (US-302): what a key changes in the catalogue's other categories. PRD-299
# section 5.5 says which of them wait for a person, and what each one's rule for a key is.
WRITES_CODEGRAPH = (
    "platform_codegraph_index",
    "platform_codegraph_reindex",
    "platform_codegraph_set_auto_reindex",
)
WRITES_ONBOARDING = (
    "platform_scan_business_site",
)
WRITES_TEAM = (
    "platform_remove_member",
)
WRITES_NOTIFICATIONS = (
    # A message to the workspace's owner, where the workspace set one up to be reached.
    "platform_notify_owner",
)
WRITES_GOVERNANCE = (
    # platform_ask_human puts a question on a Task's card, so the key holds tasks:write as well. A blueprint
    # is made or changed only after a person approves, and never with the limits an owner sets.
    "platform_ask_human",
    "platform_create_blueprint",
    "platform_update_blueprint",
)
WRITES_BLOG = (
    # A draft freely; what goes live, changes a post already public, or pays for an image waits for a person.
    "platform_create_blog_post",
    "platform_generate_cover_image",
    "platform_publish_blog_post",
    "platform_update_blog_post",
)
WRITES_SOCIALS = (
    # Topics and drafts, and a draft sent to a person's review. Nothing here renders, approves or publishes.
    "platform_add_social_topics",
    "platform_create_social_post",
    "platform_submit_social_post",
    "platform_update_social_post",
)
WRITES_MARKETPLACE = (
    "platform_install_marketplace_agent",
    "platform_install_plugin",
    "platform_install_skill",
)
WRITES_SKILLS = (
    # The workspace's own skills, instructions only.
    "platform_create_workspace_skill",
    "platform_delete_workspace_skill",
    "platform_run_skill_script",
    "platform_update_skill",
)
WRITES_WATCHES = (
    # A Watch that reports and acts on nothing; a key cancels only a Watch it set.
    "platform_cancel_watch",
    "platform_create_watch",
)
WRITES_SCHEDULING = (
    "platform_cancel_scheduled_task",
    "platform_schedule_task",
)
WRITES_SETTINGS = (
    "platform_update_auto_reporting_prefs",
)
WRITES_WIDGETS = (
    # The chat widget's two visitor settings; its callback and its AI notice stay the owner's.
    "platform_update_widget_config",
)
WRITES_WORKSPACE_FILES = (
    "workspace_get_public_url",
    "workspace_write_file",
)
WRITES_WORKSPACE_EXEC = (
    "workspace_exec",
)
WRITES_WORKSPACE_GIT = (
    "workspace_git",
)
WRITES_WORKSPACE_RENDER = (
    "workspace_html_to_png",
)
WRITES_CODING_SANDBOX = (
    "sandbox_create",
    "sandbox_destroy",
    "sandbox_exec",
)

# PRD-299 section 5.5: on a key's turn these raise their approval and wait for a person, as an action that
# asks for confirmation does, though the registry asks none of an agent. A key's one run (a ticket, a
# Playbook's run) is not here: that is what its scope is for.
WAITS_FOR_A_PERSON: FrozenSet[str] = frozenset({
    # Wave 2: each sets work running on a timer of its own, so what the key wrote would run again and again
    # with nobody asking for a run.
    "platform_configure_agent_heartbeat",
    "platform_schedule_playbook",
    # Wave 3: each spends on an outside service or a model with nobody asking, now or on every later push.
    "platform_codegraph_index",
    "platform_codegraph_reindex",
    "platform_codegraph_set_auto_reindex",
    "platform_scan_business_site",
    # Wave 3: code, git and files on the workspace's volume, and its coding sandboxes. A person sees every
    # call before it runs, a read's too (sandbox_create, sandbox_exec and workspace_get_public_url already
    # ask for confirmation).
    "sandbox_destroy",
    "sandbox_list",
    "sandbox_read_artifacts",
    "sandbox_sync_repo",
    "workspace_exec",
    "workspace_git",
    "workspace_grep",
    "workspace_html_to_png",
    "workspace_list_dir",
    "workspace_read_file",
    "workspace_write_file",
    # Wave 3: what installs or widens what an agent may run, deletes, pays per call, sets the workspace's own
    # rules, or sets work running on a timer.
    "platform_assign_plugin_to_agent",
    "platform_create_blueprint",
    "platform_delete_workspace_skill",
    "platform_generate_cover_image",
    "platform_install_marketplace_agent",
    "platform_install_plugin", "platform_install_skill",
    "platform_run_skill_script",
    "platform_schedule_task",
    "platform_update_blueprint",
})

# On a key's turn these wait for a person only when the call itself says so: a post that goes live, a change
# to a post already public. Each one's category module judges the call
# (modules/tools/execution/key_waits.py); a draft runs on the call.
WAITS_WHEN_ITS_CALL_SAYS: FrozenSet[str] = frozenset({
    "platform_publish_blog_post",
    "platform_update_blog_post",
})

# The reads on WAITS_FOR_A_PERSON, a closed list: every other name there changes something. A read that
# waits keeps its approval and nothing else (services/mcp_server/runner.py).
READS_THAT_WAIT: FrozenSet[str] = frozenset({
    "sandbox_list",
    "sandbox_read_artifacts",
    "sandbox_sync_repo",
    "workspace_grep",
    "workspace_list_dir",
    "workspace_read_file",
})

# Each tuple under the one scope that opens it. A tuple holds only actions SCOPE_OF gives that scope
# (orchestrator/tests/test_prd299_w1_action_list.py), so opening a scope never widens another.
OFFERED_BY_SCOPE: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "tasks:read": OFFERED_TASKS,
    "agents:read": OFFERED_AGENTS,
    "playbooks:read": OFFERED_PLAYBOOKS,
    "missions:read": OFFERED_MISSIONS,
    "documents:read": OFFERED_DOCUMENTS,
    "deliverables:read": OFFERED_DELIVERABLES,
    "memory:read": OFFERED_MEMORY,
    "analytics:read": OFFERED_ANALYTICS,
    "graph:read": OFFERED_GRAPH,
    "codegraph:read": OFFERED_CODEGRAPH,
    "governance:read": OFFERED_GOVERNANCE,
    "settings:read": OFFERED_SETTINGS,
    "configuration:read": OFFERED_CONFIGURATION,
    "discovery:read": OFFERED_DISCOVERY,
    "workspace:read": OFFERED_WORKSPACE,
    "scheduling:read": OFFERED_SCHEDULING,
    "blog:read": OFFERED_BLOG,
    "socials:read": OFFERED_SOCIALS,
    "marketplace:read": OFFERED_MARKETPLACE,
    "skills:read": OFFERED_SKILLS,
    "channels:read": OFFERED_CHANNELS,
    "shopify:read": OFFERED_SHOPIFY,
    "web:read": OFFERED_WEB,
    "onboarding:read": OFFERED_ONBOARDING,
    "team:read": OFFERED_TEAM,
    "agent_reports:read": OFFERED_REPORTS,
    "workspace_files:read": OFFERED_WORKSPACE_FILES,
    "coding_sandbox:read": OFFERED_CODING_SANDBOX,
    "watches:read": OFFERED_WATCHES,
    "widgets:read": OFFERED_WIDGETS,
    "tasks:write": WRITES_TASKS,
    "agents:write": WRITES_AGENTS,
    "playbooks:write": WRITES_PLAYBOOKS,
    "playbooks:execute": RUNS_PLAYBOOKS,
    "missions:write": WRITES_MISSIONS,
    "documents:write": WRITES_DOCUMENTS,
    "memory:write": WRITES_MEMORY,
    "codegraph:write": WRITES_CODEGRAPH,
    "onboarding:write": WRITES_ONBOARDING,
    "team:write": WRITES_TEAM,
    "notifications:write": WRITES_NOTIFICATIONS,
    "governance:write": WRITES_GOVERNANCE,
    "workspace_files:write": WRITES_WORKSPACE_FILES,
    "workspace_exec:write": WRITES_WORKSPACE_EXEC,
    "workspace_git:write": WRITES_WORKSPACE_GIT,
    "workspace_render:write": WRITES_WORKSPACE_RENDER,
    "coding_sandbox:write": WRITES_CODING_SANDBOX,
    "blog:write": WRITES_BLOG,
    "socials:write": WRITES_SOCIALS,
    "marketplace:write": WRITES_MARKETPLACE,
    "skills:write": WRITES_SKILLS,
    "watches:write": WRITES_WATCHES,
    "scheduling:write": WRITES_SCHEDULING,
    "settings:write": WRITES_SETTINGS,
    "widgets:write": WRITES_WIDGETS,
})

OFFERED: FrozenSet[str] = frozenset(name for names in OFFERED_BY_SCOPE.values() for name in names)
