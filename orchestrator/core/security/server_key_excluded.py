"""PRD-299 (US-105, section 5.7): the platform actions a server key is never offered, each with its reason.

The other half of the action list in ``core.security.server_key_actions``: every platform action the
registry holds is either in that module's ``SCOPE_OF`` or in ``EXCLUDED`` here, never in both, and
orchestrator/tests/test_prd299_w1_action_list.py holds the two equal to the registry in both directions.
A reason comes from the closed list ``REASONS``.

Pure data: this file imports nothing from the app, as ``core.security.server_key_actions`` does not.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import FrozenSet, Mapping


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

# Never offered to a key, with the reason. A line's comment says why, where the reason needs judgment.
EXCLUDED: Mapping[str, str] = MappingProxyType({
    # PRD-320: a wait names the people it is for, and every workflow route is a person's.
    "platform_list_workflows": A_PERSON_ONLY,
    "platform_read_workflow": A_PERSON_ONLY,
    "platform_try_workflow": A_PERSON_ONLY,
    "platform_draft_workflow": A_PERSON_ONLY,  # a draft waits for the person it was made for
    "platform_offer_workflow_start": A_PERSON_ONLY,  # a form in the asking person's own reply
    "platform_list_pr_reviews": A_PERSON_ONLY,  # PRD-323 W2: /api/v1/pdlc/** routes are person-only
    "platform_validate_pr_review_config": A_PERSON_ONLY,  # PRD-323 W2: /api/v1/pdlc/** routes are person-only
    "platform_get_pr_review_attestation": A_PERSON_ONLY,  # PRD-323 W3: /api/v1/pdlc/** routes are person-only
    "platform_get_living_spec": A_PERSON_ONLY,  # PRD-325 W1: /api/v1/pdlc/** routes are person-only
    "platform_preview_context_packet": A_PERSON_ONLY,  # PRD-325 W1: /api/v1/pdlc/** routes are person-only
    "platform_get_verification_scorecard": A_PERSON_ONLY,  # PRD-325 W2: /api/v1/pdlc/** routes are person-only
    "platform_list_compound_learnings": A_PERSON_ONLY,  # PRD-325 W3: /api/v1/pdlc/** routes are person-only
    "platform_get_compound_learning": A_PERSON_ONLY,  # PRD-325 W3: /api/v1/pdlc/** routes are person-only
    "platform_pdlc_list_apps": A_PERSON_ONLY,  # PRD-326 W1: /api/v1/pdlc/** routes are person-only
    "platform_pdlc_get_app": A_PERSON_ONLY,  # PRD-326 W1: /api/v1/pdlc/** routes are person-only
    "platform_pdlc_compile_spec": A_PERSON_ONLY,  # PRD-326 W1: compiles human-locked interview into living_spec@1
    "platform_pdlc_start_change": A_PERSON_ONLY,  # PRD-326 W1: human-confirmed governed PDLC change run
    "platform_pdlc_home": A_PERSON_ONLY,  # /api/v1/pdlc/** routes are person-only
    "platform_pdlc_list_changes": A_PERSON_ONLY,  # PRD-326 W1: /api/v1/pdlc/** routes are person-only
    "platform_pdlc_compose_blueprint": A_PERSON_ONLY,  # PRD-326 W2A: human-confirmed cross-island blueprint compose
    "platform_pdlc_get_blueprint": A_PERSON_ONLY,  # PRD-326 W2A: /api/v1/pdlc/blueprints/** routes are person-only
    "platform_pdlc_list_clusters": A_PERSON_ONLY,  # PRD-326 W2B: /api/v1/pdlc/clusters routes are person-only
    "platform_pdlc_list_deploy_targets": A_PERSON_ONLY,  # PRD-327 W1: /api/v1/pdlc/deploy-targets routes are person-only
    "platform_check_site_setup": A_PERSON_ONLY,  # PRD-322 US-304: returns inline setup cards for the asking person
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
    "platform_list_workflow_deliveries": PLATFORM_ADMIN,  # PRD-324: admin_only=True, requires workspace:manage driving person
    "platform_list_system_settings": PLATFORM_ADMIN,  # the install's own settings, not the workspace's; only the super admin writes them
    "platform_query_loki_logs": PLATFORM_ADMIN,
    "platform_query_prometheus": PLATFORM_ADMIN,
    "platform_revoke_api_key": PLATFORM_ADMIN,
    "platform_set_autonomy_level": PLATFORM_ADMIN,
    "platform_set_member_role": PLATFORM_ADMIN,
    "platform_set_power_mode": PLATFORM_ADMIN,
    "platform_set_skill_script_execution": PLATFORM_ADMIN,
    "platform_show_key_card": PLATFORM_ADMIN,
    "platform_show_setup_card": PLATFORM_ADMIN,
    "platform_bootstrap_site_pdlc": PLATFORM_ADMIN,
    "platform_sync_composio_connections": PLATFORM_ADMIN,  # PRD-326 W1: admin_only=True, workspace:manage Composio sync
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
    "platform_create_room": A_PERSON_ONLY,  # PRD-312 US-312-02: opens a room as the signed-in driving person (POST /api/rooms is a-person-only)
    "platform_find_agent": A_PERSON_ONLY,  # only in a room's live turn (its mark), for the person the chain acts for; refused elsewhere
    "platform_get_brief": A_PERSON_ONLY,  # the person's brief; a call made for nobody is refused
    "platform_harness_apply": A_PERSON_ONLY,  # runs only as the resume of the owner's Approve click on a HARNESS card
    "platform_list_follow_ups": A_PERSON_ONLY,  # the person's own follow-ups from Auto; refused for no person or not Auto
    "platform_my_actions": A_PERSON_ONLY,  # what Auto did in the asking person's chats; with no person it reads nothing
    "platform_ask_interview": A_PERSON_ONLY,  # PRD-306: an interview card a person answers in their chat or room
    "platform_offer_replies": A_PERSON_ONLY,  # reply chips under Auto's question in a person's chat; chat only
    "platform_propose_change": A_PERSON_ONLY,  # PRD-316: nobody approves a risky change they asked for; a key names no one to hold to that
    "platform_propose_brand_kit": A_PERSON_ONLY,  # files an approval card on the calling agent's own ticket (server-set); a key has no ticket
    "platform_reject_mission": A_PERSON_ONLY,  # declines a Mission plan's approval; a key never decides one (D3)
    "platform_reply_to_ask": A_PERSON_ONLY,  # only in a room's live turn (its mark), answering an ask addressed to the calling agent
    "platform_resume_context": A_PERSON_ONLY,  # where the person left off: their threads, by the server-set user
    "platform_room_summary": A_PERSON_ONLY,  # only in a room's live turn: keeps the summary in that room's field; refused elsewhere
    "platform_save_approved_brand_kit": A_PERSON_ONLY,  # saves only what the owner's Approve click on that card approved
    "platform_schedule_follow_up": A_PERSON_ONLY,  # Auto's check-back in the person's own chat; refused for no person or not Auto
    "platform_search_chat_history": A_PERSON_ONLY,  # the asking person's own chats, or the room of the turn; with no person it reads nothing
    "platform_show_dashboard_tile": A_PERSON_ONLY,  # a tile drawn in the asking person's own reply (PRD-300): its service judges that person, and a key has none
    "platform_suggest_next_step": A_PERSON_ONLY,  # a check-in's suggestion card for a person; refused without a check-in's server-set run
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
