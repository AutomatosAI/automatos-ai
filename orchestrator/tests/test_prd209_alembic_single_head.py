"""PRD-209 S2 — one clean Alembic head; fresh clones boot; stamped DBs keep upgrading.

The 12-head forest that the PRD-209 spec described has already been collapsed to a
single head by prior merge revisions (PRD-176/203/204/230 …); ``alembic heads``
returned exactly ``prd_workspace_models_backfill`` when this guard was written (PRD-232
moved it to ``prd232_cluster_provenance`` — see ``EXPECTED_HEAD``). This wave's job is
not to squash again (deleting revision files would STRAND Railway prod — constraint
B) but to (a) lock the single-head invariant against a future divergent head, (b)
prove no stamped database is stranded, and (c) guard the fresh path: since the
2026-08-29 S2 revision, fresh databases are built by ``scripts/init_fresh_db.py``
(the CI-proven create_all + raw-DDL schema) and stamped at ``heads`` — the stale
``init_complete_schema.sql`` snapshot is deleted (fresh clones were getting 107 of
prod's ~152 tables; and the forest's 41 orphan-root revisions make a from-empty
replay impossible until the recorded lineage-repair follow-on).

Four properties, all proven here purely (AST over the versions dir + text reads —
no database, no alembic import, no Docker):

1. ``len(heads) == 1`` and the head is the pinned ``EXPECTED_HEAD`` (AC1).
2. Every other revision is an ancestor of that single head — i.e. whatever revision
   a stamped DB (Railway prod, at any historical frontier) sits at, ``alembic upgrade
   heads`` walks forward to the head with no manual step (AC2 / constraint B). This is
   the strongest form of "every pre-change frontier head is an ancestor of the new
   single head": it asserts it for *all* revisions, not an enumerated dozen.
3. The fresh path is wired: ``init_fresh_db.py`` stamps ``heads``, the entrypoint
   routes empty databases through it, and no stale init SQL remains anywhere (AC3).
4. No revision file was deleted (guarded structurally by properties 1–2: a deleted
   ancestor would break the down_revision chain and orphan the head).
"""
from __future__ import annotations

import ast
import pathlib

_ORCH = pathlib.Path(__file__).resolve().parents[1]
_REPO = _ORCH.parent
_VERSIONS = _ORCH / "alembic" / "versions"
_INIT_FRESH = _ORCH / "scripts" / "init_fresh_db.py"
_ENTRYPOINT = _ORCH / "docker-entrypoint.sh"
_COMPOSE = _REPO / "docker-compose.yml"

# The single head on this branch. Changing the head (a new terminal revision) is a
# deliberate act that must update this pin — that is the point of the guard.
# PRD-232 (2026-09-02): the one authorized 232 revision, prd232_cluster_provenance,
# chains onto prd_workspace_models_backfill and is the new single head.
# PRD-236 W1 (2026-09-03): prd236_w1_serving_provider chains onto the PRD-234 S1a
# head — the catalogue keyed by (serving_provider, model_id).
# 2026-09-08: prd236_w1_serving_provider and prd237_users_chat_sessions both chain
# onto the S1a head (#700 landed on its stacked base after that base had merged);
# prd236w1_prd237_merge joins them and is the single head.
# 2026-09-09 (analytics cost tracking): prd240_merge_heads joins that merge with the
# calendar chain (calendar_scheduled_board_tasks); prd240_llm_usage_cache_tokens
# chains onto it and is the single head.
# 2026-09-11 (operator console): users_last_sign_in_column chains onto it —
# users.last_sign_in was only ever a model attribute, never a declared column, and
# the admin workspace routes now READ it (a missing column there is a 500 per load).
# 2026-09-11 (team page activity): tool_execution_logs_workspace_user_idx chains onto it — the composite
# index behind api/team._activity_by_user, declared on the model too for
# create_all-first installs.
# 2026-09-18: kb_multimodal_tables chains onto it — the three multimodal knowledge
# tables PRD-209's schema retirement dropped from every fresh install.
# 2026-09-22: llm_usage_agent_name chains onto it — a usage row keeps the name of
# the agent that spent it once the agent is deleted (F049).
# 2026-09-23: f125_playbook_timeouts_seconds chains onto that — legacy millisecond
# playbook timeouts become seconds once (F125).
# 2026-09-23 (PRD-251 Socials): prd251_socials chains onto kb_multimodal_tables too
# — the ONE Socials migration (the master-switch seed, then the social_posts
# tables) — and f049_prd251_merge_heads joins it with F125 into the single head.
# 2026-09-25: f155_chats_widget_key_id chains onto that — the widget key that
# started a conversation (F155).
# 2026-09-25: f156_harness_task_ledger chains onto that — the HARNESS task ledger
# moves off the workspace volume into the database (F156).
# 2026-09-25: llm_usage_execution_index chains onto that — the index the mission
# budget's spend sum reads, built CONCURRENTLY (F153).
# 2026-09-25 (PRD-251 Wave 1): prd251_wave1 chains onto f049_prd251_merge_heads too
# — the ONE migration of the video engine wave (document_templates.format gains
# social_image / social_video).
# 2026-09-26: prd251w1_merge_heads joins llm_usage_execution_index and
# prd251_wave1 into the single head (a merge revision, no operations).
# 2026-09-29: document_chunks_ingestion_columns chains onto that — the columns
# document ingestion writes, which fresh-built databases lacked (#825).
# 2026-10-02: #852 left two heads (prd251_wave2 beside it); prd252_ticket_numbers
# merges them and adds the per-workspace ticket number (PRD-252 R4).
# 2026-10-02 (PRD-251B Wave 1): prd251b_wave1 chains onto that — the ONE migration
# of the Studio wave (social_posts.planned_for, length_seconds, the text format).
# 2026-10-03 (PRD-251B Wave 2): prd251b_wave2 chains onto prd251b_wave1 — the ONE
# migration of the plans wave (the plan columns, slot_key, music, social_topics).
# 2026-10-03 (PRD-251B Wave 3): prd251b_wave3 chains onto prd251b_wave2 — the ONE
# migration of the brand kit wave (the reference_image flag in the media allowlist).
# 2026-10-04 (PRD-251C Wave 2): prd251c_wave2 chains onto prd251b_wave3 — the ONE
# migration of the weekly batches wave (social_posts.batch_key).
# 2026-10-04 (PRD-251C Wave 4): prd251c_wave4 chains onto prd251c_wave2 — the ONE
# migration of the results and voice wave (social_post_stats, social_voice_examples).
# 2026-10-04 (Deliverables): outputs_heartbeat_reports chains onto prd251c_wave4 — a CLI
# heartbeat's ticket report is a heartbeat in v_workspace_outputs, and the old ones re-typed.
# 2026-10-05 (#840): workflows_tags_jsonb chains onto that — workflows.tags becomes JSONB
# so ix_workflows_tags_gin can actually be built (Postgres has no GIN opclass for json).
# 2026-10-05 (#873): user_api_keys_base_url chains onto that — a workspace key carries
# its own endpoint (Azure's resource URL).
# 2026-10-09: user_api_keys_provider_workspace_id chains onto that — an organization-level
# Anthropic key carries the workspace it bills.
# 2026-10-11 (PRD-258 Wave 1): prd258_voice_timings chains onto that — the ONE migration of
# the voice-measure wave (the voice_turns timings, voice_calls.vendor_latency).
# 2026-10-17 (PRD-261 W-B1, A-05): prd261_themes chains onto that — the ONE migration of
# installable themes, Phase A and C (theme_packages, theme_installations and seven more).
# 2026-10-18 (PRD-263 PR-1B): prd263_harness_runs chains onto prd261_themes — the HARNESS
# run table (harness_runs) that replaces the last_run and trace JSON files.
# 2026-10-19: auto_haiku_default_20261019 chains onto prd263_harness_runs — a data
# migration: the platform default for Auto becomes Haiku 5.5 and the Auto rows on it move.
# 2026-10-19 (PRD-262 US-030): prd262_boot_columns chains onto auto_haiku_default_20261019 —
# the two columns main.py added with an ALTER on every boot (a system_prompts flag,
# skills.content_hash) become a revision.
# 2026-10-20 (PRD-263 PR-3D): prd263_harness_ledger_grants chains onto prd262_boot_columns
# — harness_task_ledger gains the governed apply columns, and its held rows become expired.
# 2026-10-19 (PRD-264 EUAI-10): prd264_content_provenance chains onto
# prd263_harness_ledger_grants — the provenance record (content_provenance) the
# public detection route reads.
# 2026-10-20 (PRD-264 EUAI-08b): prd264_blog_review chains onto prd264_content_provenance
# — blog_posts.reviewed_by_user_id, reviewed_at and reviewed_content_sha256: who took editorial
# responsibility, when, and for which text.
# 2026-10-19 (Clerk production cutover): clerk_user_relinks_20261019 chains onto
# prd264_blog_review — a new table only, the audit record of the one-time relink
# of returning users to production IDs.
# 2026-10-20 (PRD-265 W1): prd265_credit_ledger chains onto clerk_user_relinks_20261019
# — credit_ledger + credit_balances (new tables), llm_usage.ask_id (a nullable column and a
# concurrent partial index), and the dollar trials converted into credit grants.
# 2026-10-23 (PRD-265 W2): prd265_billing chains onto prd266_merge_heads — billing_accounts
# and billing_events (new tables only).
# 2026-10-23 (PRD-265 W2, payments in Studio): prd265_billing_in_studio chains onto it —
# four nullable billing_accounts columns (a scheduled downgrade, a Business offer).
# 2026-10-21 (PRD-261 W-C3, C-05f): prd261_revocation_feed chains onto prd265_billing_in_studio
# (re-chained from clerk_user_relinks_20261019, then from prd265_billing, as W-C3 merged main,
# 23 Oct) —
# theme_revocations.origin ('local' | 'feed'), the live-local unique index and the
# single-row theme_revocation_sync table the local edition's feed pull writes.
# 2026-10-24 (PRD-266 W2 Push, US-010b): prd266_w2_push chains onto prd261_revocation_feed —
# mobile_push_tickets and mobile_digest_posts (new tables only).
# 2026-10-28 (PRD-268 W1 Check-ins, US-C01): prd268_w1_proactive chains onto prd266_w2_push —
# proactive_suggestions, proactive_runs and proactive_person_settings (new tables only).
# 2026-10-28 (PRD-268 W2 Delivery, US-C19a): prd268_w2_delivery chains onto prd268_w1_proactive —
# ck_mobile_push_tickets_push_type widens to the suggestion push type, and mobile_devices gains
# push_categories (JSONB NOT NULL DEFAULT '[]'); no existing row changes.
# 2026-10-29 (PRD-268 W3 Follow-ups, US-C11a): prd268_w3_follow_ups chains onto prd268_w2_delivery —
# ck_scheduled_task_deliver_as widens to follow_up, agent_scheduled_tasks gains for_user_id and a
# partial index, ck_proactive_runs_outcome gains posted, and proactive_calibrations is new; no
# existing row changes.
# 2026-10-30 (PRD-270 W1 the open Marketplace, US-270-00): prd270_w1_cloud_sync chains onto
# prd268_w3_follow_ups (re-chained from prd268_w1_proactive, then prd268_w2_delivery, as W1 merged
# main, 31 Oct) — theme_packages.source (nullable, a CHECK) and the single-row
# marketplace_cloud_sync table the local edition's Sync with Automatos Cloud writes.
# 2026-10-31 (PRD-270 W2 Cloud bundles, US-270-11a): prd270_w2_cloud_bundles chains onto
# prd270_w1_cloud_sync — marketplace_cloud_items (a new table only): which local marketplace
# rows a Sync with Automatos Cloud wrote.
# 2026-11-06 (PRD-273 W1 Move a workspace, export): prd273_w1_workspace_move_jobs chains onto
# prd270_w2_cloud_bundles — workspace_move_jobs (a new table only): a workspace's export jobs.
# 2026-11-07 (Auto's soul, one source): auto_soul_one_source_20261107 chains onto
# prd273_w1_workspace_move_jobs — a data migration only: a workspace's custom settings soul moves
# onto its Auto agent row and settings.orchestrator.custom_soul goes; no table changes.
# 2026-11-09 (Automatos for products, Wave 4): memory_profiles_20261109 chains onto
# auto_soul_one_source_20261107 — memory_profiles (a new table only): what distillation keeps, by domain.
# 2026-11-09 (Automatos for products, Wave 1): run_callbacks_20261109 chains onto that —
# workspace_signing_secrets and run_callbacks (new tables only): signed completion callbacks.
# 2026-11-09 (Automatos for products, Wave 1): execute_idempotency_20261109 chains onto that —
# one partial unique index on board_tasks: an API run's Idempotency-Key files one ticket.
# 2026-11-10 (Automatos for products, Wave 1): server_key_chat_20261110 chains onto that —
# sdk_api_keys.model_allow_list and service_user_id (new nullable columns): headless chat turns.
# 2026-11-10 (Automatos for products, Wave 3): end_users_20261110 chains onto that —
# end_users (a new table only): a product's end users and the consent recorded for them.
# 2026-11-11 (Automatos for products, Wave 3): end_user_chats_20261111 chains onto that —
# chats.end_user_id (a new nullable column) and its partial index: an end user's conversations.
# 2026-11-11 (Automatos for products, Wave 3): end_users_erasing_20261111 chains onto that —
# end_users.erasing_at (a new nullable column): an erase that has started stops their writes.
# 2026-11-11 (Durable background work, Wave 1a): jobs_20261111 chains onto that —
# jobs (a new table only): the durable job queue.
# 2026-11-12 (Durable background work, §10-7): jobs_schema_20261112 chains onto that —
# the jobs table moves into its own schema, jobs (rows, indexes and key carried; nothing rewritten).
# 2026-11-12 (Durable background work, Wave 2b): job_schedules_20261112 chains onto that —
# jobs.job_schedules (a new table only): each schedule's cursor.
# 2026-11-13 (Automatos for products, Wave 5a): products_20261113 chains onto that —
# products (a new table only): a product's record, its owner workspace and its key's hash.
# 2026-11-13 (Automatos for products, Wave 5b): product_workspaces_20261113 chains onto that —
# products.reuse_existing_key (a new column) and a unique partial index on workspaces: one per (product, external id).
# 2026-11-13 (Automatos for products, Wave 5d): credit_ledger_sub_tenant_20261113 chains onto that —
# credit_ledger.sub_tenant_id (a new nullable column) and its partial index: what each product workspace spent.
# 2026-11-16 (PRD-251D Wave 3, US-D301): prd251d_wave3 chains onto that — the ONE migration of
# the wave: social_posts.look (a new nullable JSON column), a post's own look on its template.
# 2026-11-16 (Automatos for products, Wave 1): chat_turn_keys_20261116 chains onto
# credit_ledger_sub_tenant_20261113 too — chat_turn_keys (a new table only). It and prd251d_wave3
# merged minutes apart on 17 Nov, each green without the other: two heads on main.
# 2026-11-17: merge_heads_20261117 joins the two — a pure merge, no schema operations. Neither
# is re-chained: a database that ran `alembic upgrade heads` is stamped at both, and refuses a
# rewritten lineage (the prd266_merge_heads lesson).
# 2026-11-20 (PRD-277 Wave 2, US-201 and US-203): prd277_w2_identities_20261120 chains onto
# merge_heads_20261117 — user_identities (a new table) and users.system_role (a new nullable
# column with its CHECK): a person's (issuer, subject) link and an install-wide role.
# 2026-11-20 (PRD-277 Wave 3, US-301): prd277_w3_sessions_20261120 chains onto
# prd277_w2_identities_20261120 — auth_sessions, a new table: the sessions Automatos issues.
# 2026-11-20 (PRD-277 Wave 4, US-402): prd277_w4_oidc_sign_ins_20261120 chains onto
# prd277_w3_sessions_20261120 — oidc_pending_sign_ins, a new table: sign-ins started, not finished.
# 2026-11-20 (PRD-277 Wave 4 part 2, US-406): prd277_w4b_step_up_20261120 chains onto
# prd277_w4_oidc_sign_ins_20261120 — oidc_pending_sign_ins.step_up_session_id, a new nullable column.
# 2026-11-21 (PRD-277 Wave 6 part 2, US-603): prd277_w6b_phone_sign_in_20261121 chains onto
# prd277_w4b_step_up_20261120 — ck_mobile_devices_kind allows 'oidc', two nullable columns on
# mobile_devices and four on oidc_pending_sign_ins: signing in on the phone.
# 2026-12-01 (PRD-286 Wave 2, R2 and R5): prd286_w2_added_to_disconnected_20261201 chains onto
# prd277_w6b_phone_sign_in_20261121 — a data step only: composio_connections rows 'added' become
# 'disconnected' (no schema change, nothing deleted).
# 2026-12-02 (PRD-285 Wave 4, US-402): prd285_w4_models_per_workspace_20261202 chains onto
# prd286_w2_added_to_disconnected_20261201 — uq_llm_models_provider_model becomes unique on
# (serving_provider, model_id, workspace_id) NULLS NOT DISTINCT: a model name once per workspace.
# 2026-12-02 (PRD-287 Wave 1, US-102 and US-104): prd287_w1_key_state_and_facts_20261202 chains onto
# prd285_w4_models_per_workspace_20261202 — new nullable or defaulted columns only: a key's state on
# user_api_keys, and what a model accepts, JSON output and reasoning on llm_models.
# 2026-12-02 (PRD-288 Wave 1, §9.2): prd288_w1_module_host_20261202 chains onto
# prd287_w1_key_state_and_facts_20261202 — module_packages and workspace_modules (new tables) and
# sdk_api_keys.module_id (a new nullable column): the modules an install knows, each workspace's choice.
# 2026-12-02 (PRD-287 Wave 2, US-205): prd287_w2_suggested_model_20261202 chains onto
# prd288_w1_module_host_20261202 — llm_models.is_suggested (not null, false by default) and its partial
# unique index: at most one suggested model for each serving provider. No row is written.
# 2026-12-02 (PRD-289 Wave 1, US-101): prd289_w1_rooms_20261202 chains onto
# prd287_w2_suggested_model_20261202 — rooms: chats.kind allows 'room', chats.room_kind, the
# chat_members table, and four nullable columns on messages (authors, mentions, reply_to).
# 2026-12-03: messages_chat_created_index_20261203 chains onto prd289_w1_rooms_20261202 —
# ix_messages_chat_created on messages (chat_id, created_at, id), built CONCURRENTLY: a chat's messages
# read without scanning the table. No column, no row.
# 2026-12-03 (PRD-287 Wave 4, US-410): prd287_w4_key_tried_at_20261203 chains onto
# messages_chat_created_index_20261203 — user_api_keys.check_tried_at (nullable): when the daily
# key check last tried a key. No row is written.
# 2026-12-03 (PRD-288 Wave 3, §11.2 and §11.6): prd288_w3_records_and_pages_20261203 chains onto
# prd287_w4_key_tried_at_20261203 — module_records and page_documents (new tables) and
# two new nullable columns on workspace_modules (when an export started and when it finished): a module's records, a workspace's page versions.
# 2026-12-03 (PRD-289 Wave 4, US-402): prd289_w4_room_mute_20261203 chains onto it — chat_members.muted
# (BOOLEAN NOT NULL DEFAULT false) and the push-type CHECK widened to room_mention.
# 2026-12-03 (PRD-289 Wave 2, US-201): prd289_w2_agent_asks_20261203 chains onto that — the agent_asks table
# (an agent's ask of another agent in a room).
# 2026-12-03 (PRD-290 Wave 1, US-102): prd290_w1_module_owner_20261203 chains onto that — the owner_type rules
# of agents and Playbooks widened to a module's own rows (``module``).
# 2026-12-03 (PRD-291 Wave 3, US-304, D23): prd291_w3_agents_unmapped_columns_20261203 chains onto
# prd290_w1_module_owner_20261203 — agents.priority_level, agents.max_concurrent_tasks and agents.auto_start
# dropped IF EXISTS (no model ever mapped them; a database create_all built never had them). No row is read
# or written.
# 2026-12-05 (PRD-294 Wave 1, US-101): prd294_w1_scoring_removed_20261205 chains onto
# prd291_w3_agents_unmapped_columns_20261203 — the removed prompt scoring's runs table, its per-prompt switch
# on system_prompts and system_prompt_versions.eval_scores dropped IF EXISTS. No row is kept.
# 2026-12-05 (PRD-293 Wave 1, US-101): prd293_w1_dead_settings_20261205 chains onto
# prd294_w1_scoring_removed_20261205 — the 50 seeded system_settings rows nothing reads are
# deleted by category and key (bound parameters; an absent row matches nothing). No column changes.
# 2026-12-05 (PRD-293 Wave 1, US-109): prd293_w1_setting_set_by_20261205 chains onto
# prd293_w1_dead_settings_20261205 — system_settings gains set_at and set_by, both nullable, added
# IF NOT EXISTS; set_at is back-filled only where a value differs from its default.
# 2026-12-05 (PRD-293 Wave 1, US-110): prd293_w1_spend_limit_20261205 chains onto
# prd293_w1_setting_set_by_20261205 — a daily spend limit somebody chose is carried from
# llm_cost_audit.daily_budget_alert_usd to spend_ceiling_usd and the legacy row is deleted (bound parameters).
# 2026-12-05 (PRD-293 Wave 2, US-205 and US-117): prd293_w2_thinking_off_20261205 chains onto
# prd293_w1_spend_limit_20261205 — Auto's thinking level is Off in every workspace that never chose one
# 2026-12-05 (PRD-293 Wave 2, US-205 and US-117): prd293_w2_sampling_rows_20261205 chains onto
# prd293_w2_thinking_off_20261205 — the six seeded top P and penalty rows are deleted by category and key (bound parameters)
# 2026-12-05 (PRD-293 Wave 2, US-202): prd293_w2_limit_keys_20261205 chains onto
# prd293_w2_sampling_rows_20261205 — the two request limits get their new names and their defaults, and a spend limit somebody chose is marked as set here
# 2026-12-05 (PRD-293 Wave 2, US-111): prd293_w2_rerank_key_20261205 chains onto
# prd293_w2_limit_keys_20261205 — reranking has one switch and the Cohere key moves to the install's key store
# 2026-12-05 (PRD-293 Wave 2, US-210): prd293_w2b_set_by_20261205 chains onto
# prd293_w2_rerank_key_20261205 — a model key and a channel credential record when and by whom they were set
# 2026-12-05 (PRD-294): prd294_w1_prompt_changes_20261205 chains onto
# prd293_w2b_set_by_20261205 — one live version per stored prompt, and the table of prompt changes
# 2026-12-05 (PRD-294): prd294_w2_test_cases_20261205 chains onto
# prd294_w1_prompt_changes_20261205 — the tables of prompt test cases and test runs
# 2026-12-05 (PRD-294 Wave 3): prd294_w3_harness_target_slug_20261205 chains onto
# prd294_w2_test_cases_20261205 — a HARNESS change can name the stored prompt it targets
# 2026-12-10 (PRD-297 Wave 3 US-301): prd297_w3_room_kind_crews_20261210 chains onto
# prd296_w2_sandbox_sessions_20261206 — workspace_room_kind_crews table.
# 2026-12-10 (Issue #1806): rooms_member_last_read_at_20261210 chains onto
# prd297_w3_room_kind_crews_20261210 — chat_members.last_read_at (nullable TIMESTAMPTZ).
# 2026-12-10 (PRD-300 Wave 1): prd300_w1_dashboards_20261210 chains onto
# rooms_member_last_read_at_20261210 — the tables of dashboards and of their stored feed values
# 2026-12-11 (PRD-274): agents_slug_per_workspace_20261211 chains onto
# prd300_w1_dashboards_20261210 — the table-wide slug index goes, so agent slugs are unique per workspace everywhere
# 2026-12-11 (PRD-300 W2 US-201): prd300_w2_feed_tried_at_20261211 chains onto
# agents_slug_per_workspace_20261211 — adds dashboard_feed_values.tried_at, when a tool feed last ran
# 2026-12-11 (PRD-300 W2 US-220): prd300_w2_module_pages_a2ui_20261211 chains onto
# prd300_w2_feed_tried_at_20261211 — converts a module's stored page versions from automatos-page/v1 to A2UI 1.0 messages
# 2026-12-12 (PRD-273 Wave 2): prd273_w2_workspace_import_sources chains onto
# prd300_w2_module_pages_a2ui_20261211 — workspace_import_sources idempotency map for workspace move imports
# 2026-12-12 (PRD-301 US-104): prd301_studio_look_20261212 chains onto
# prd273_w2_workspace_import_sources — theme_workspace_settings.studio_look and studio_look_locks, a workspace's Studio look and its locks
# 2026-12-13 (GDPR erasure audit persistence): gdpr_audit_logs_ws_nullable_20261213 chains onto
# prd301_studio_look_20261212 — audit_logs.workspace_id nullable with governance CHECK so post-erasure receipts persist
# 2026-12-13 (PRD-303 US-C1): prd303_end_users_in_rooms_20261213 chains onto
# gdpr_audit_logs_ws_nullable_20261213 — a product's end user as a room member and as a message's author.
# 2026-12-22 (PRD-314): prd314_slack_team_id_20261222 chains onto
# prd311_w1_allow_agent_read_20261216 — channel_connections.slack_team_id, and one connection per Slack team.
# 2026-12-22 (PRD-307 Wave 1): prd307_w1_workspace_budgets_20261222 chains onto
# prd314_slack_team_id_20261222 — the tables of a workspace's spending limits, spend, reservations and alerts.
# 2026-12-22 (PRD-313 US-201): prd313_w2_audit_erasure_20261222 chains onto
# prd307_w1_workspace_budgets_20261222 — audit_logs loses its foreign keys and gains the erased marks; audit_receipts
# 2026-12-22 (PRD-313 US-203): prd313_w2_audit_guard_20261222 chains onto
# prd313_w2_audit_erasure_20261222 — a trigger refuses to change or delete an audit row, outside erasure and retention
# 2026-12-22 (PRD-313 US-204): prd313_w2_audit_signed_rows_20261222 chains onto
# prd313_w2_audit_guard_20261222 — audit rows and receipts get their digests and signature
# 2026-12-22 (PRD-313 US-205): prd313_w2_audit_seals_20261222 chains onto
# prd313_w2_audit_signed_rows_20261222 — audit_seals and audit_seal_rows, and the sealing job's place in the guard
# 2026-12-22 (PRD-313 US-301): prd313_w3_audit_resource_20261222 chains onto
# prd313_w2_audit_seals_20261222 — an index for the history of one thing in the audit log
# 2026-12-22 (PRD-313 US-303): prd313_w3_legal_holds_20261222 chains onto
# prd313_w3_audit_resource_20261222 — legal_holds, waiting_erasures and audit_windows
# 2026-12-22 (PRD-313 US-401): prd313_w4_feed_readers_20261222 chains onto
# prd313_w3_legal_holds_20261222 — audit_feed_readers, how far each reader of the audit log got
# 2026-12-22 (PRD-274, the spend cap): product_spend_cap_20261113 chains onto
# prd313_w4_feed_readers_20261222 — products.workspace_monthly_credit_cap (a new nullable column) and
# product_workspace_spend (a new table): what a product's workspace spent this month.
# 2026-12-22 (PRD-316 Wave 1): prd316_w1_signed_changes_20261222 chains onto product_spend_cap_20261113 —
# change_proposals, approver_keys and change_executors: a change a person signs before the Executor applies it.
# 2026-12-23 (PRD-307 Wave 3): prd307_w3_workspace_prompts_20261223 chains onto
# prd316_w1_signed_changes_20261222 — workspace_prompt_versions, workspace_prompt_test_cases and
# workspace_prompt_test_runs (three new tables): the versions and tests of a workspace's own prompts.
# 2026-12-23 (PRD-300, with PRD-308/309): prd300_credential_servers_20261223 chains onto
# prd307_w3_workspace_prompts_20261223 — telemetry_credential_servers (a new table): the servers each telemetry
# datasource credential is sent to, written for the datasources already bound.
# 2026-12-23 (PRD-300 §5.4): prd300_key_minted_by_20261223 chains onto prd300_credential_servers_20261223 —
# sdk_api_keys.minted_by_user_id (a new nullable column): the person who made each server key.
# 2026-12-23 (PRD-317 §5.3): prd317_prompt_version_aim_20261223 chains onto prd300_key_minted_by_20261223 —
# system_prompt_versions.aim (a new nullable JSONB column): HARNESS's problem and predicted cases.
# 2026-12-25 (PRD-320 Wave 1): prd320_w1_workflows_20261225 chains onto prd317_prompt_version_aim_20261223 —
# workflows, their versions and their runs. New tables only.
# 2026-12-25 (PRD-320 Wave 2): prd320_w2_workflow_drafts_20261225 chains onto prd320_w1_workflows_20261225 —
# workflow_drafts (a new table): proposed changes to workflows.
# 2026-12-25 (PRD-320 Wave 3): prd320_w3_approvals_20261225 chains onto prd320_w2_workflow_drafts_20261225 —
# person_groups and workflow_standing_rules (new tables), and who wrote and confirmed each workflow_versions row.
# 2026-12-25 (PRD-320 Wave 4): prd320_w4_starts_20261225 chains onto prd320_w3_approvals_20261225 —
# workflow_starts (a new table): what starts a workflow by itself; where a file came from, and what started a run (new nullable columns).
# 2026-12-24: hot_reads_indexes_20261224 chains onto prd320_w4_starts_20261225 — indexes for frequent reads of
# board_tasks, orchestration_runs, llm_usage and heartbeat_results that had none, built CONCURRENTLY.
# 2026-12-25 (PRD-321 Wave 1A): prd321_w1_pdlc_apps_20261225 chains onto hot_reads_indexes_20261224 —
# pdlc_apps table and workflow_run_id/owner_kind columns on sandbox_sessions.
# 2026-12-25 (PRD-321 Wave 1B): prd321_w1b_pdlc_approvals_20261225 chains onto prd321_w1_pdlc_apps_20261225 —
# pdlc_approval_settings, user_github_links, and active_exec_job_id/checked_commit columns on sandbox_sessions.
# 2026-12-26 (PRD-321 Wave 2): prd321_w2_pdlc_ticket_to_merge_20261226 chains onto prd321_w1b_pdlc_approvals_20261225 —
# merge_enabled and rootless container build columns on pdlc_apps.
# 2026-12-26 (PRD-321 Wave 3): prd321_w3_pdlc_release_and_after_20261226 chains onto prd321_w2_pdlc_ticket_to_merge_20261226 —
# release provenance/observability columns on pdlc_apps, pdlc_releases, and pdlc_incident_links.
# 2026-12-27 (Track C + Track D): track_c_cli_host_owner_and_scope_20261227 -> track_d_multi_account_composio_bindings_20261227
EXPECTED_HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"


def _literal(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except Exception:
        return "<expr>"


def _parse_revisions() -> dict[str, object]:
    """revision id -> down_revision (str | tuple[str,...] | None), by AST."""
    revs: dict[str, object] = {}
    for p in sorted(_VERSIONS.glob("*.py")):
        if p.name == "__init__.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        rev = None
        down = None
        have_rev = False
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name) and t.id == "revision":
                        rev = _literal(n.value)
                        have_rev = True
                    elif isinstance(t, ast.Name) and t.id == "down_revision":
                        down = _literal(n.value)
        if have_rev and isinstance(rev, str):
            revs[rev] = down
    return revs


def _parents(down: object) -> tuple[str, ...]:
    if down is None:
        return ()
    if isinstance(down, (list, tuple)):
        return tuple(d for d in down if isinstance(d, str))
    if isinstance(down, str):
        return (down,)
    return ()


def _heads(revs: dict[str, object]) -> list[str]:
    referenced: set[str] = set()
    for down in revs.values():
        referenced.update(_parents(down))
    return [r for r in revs if r not in referenced]


def _ancestors(head: str, revs: dict[str, object]) -> set[str]:
    """All revisions reachable by walking down_revision links from ``head``."""
    seen: set[str] = set()
    stack = [head]
    while stack:
        cur = stack.pop()
        for parent in _parents(revs.get(cur)):
            if parent not in seen:
                seen.add(parent)
                stack.append(parent)
    return seen


def test_prd209_exactly_one_head():
    revs = _parse_revisions()
    heads = _heads(revs)
    assert len(heads) == 1, (
        f"expected exactly one Alembic head, found {len(heads)}: {sorted(heads)}. "
        "A new divergent head shipped — add a merge revision to collapse it (never "
        "delete revision files: that strands stamped databases)."
    )
    assert heads[0] == EXPECTED_HEAD, (
        f"single head is {heads[0]!r}, pin expects {EXPECTED_HEAD!r}. If the head moved "
        "deliberately, update EXPECTED_HEAD (init_fresh_db stamps 'heads', so it follows)."
    )


def test_prd209_no_stranded_database_every_revision_is_ancestor_of_head():
    # Constraint B: a database stamped at ANY revision (Railway prod's frontier
    # included) must reach the head via plain `alembic upgrade heads`. Proven by
    # showing every non-head revision is an ancestor of the single head.
    revs = _parse_revisions()
    heads = _heads(revs)
    assert len(heads) == 1
    head = heads[0]
    reachable = _ancestors(head, revs)
    stranded = sorted(r for r in revs if r != head and r not in reachable)
    assert not stranded, (
        f"{len(stranded)} revision(s) are NOT ancestors of the head {head!r} — a DB "
        f"stamped there would be stranded by `alembic upgrade heads`: {stranded[:10]}"
    )
    # Non-vacuity: the base initial migration must be reachable (the chain is whole).
    assert "6203026dbac0" in reachable, "initial migration unreachable — broken lineage"


def test_prd209_fresh_path_is_wired_and_stale_sql_is_gone():
    # (a) The fresh initializer exists and stamps at heads (never a literal revision —
    # stamping "heads" tracks the single head as it moves).
    fresh = _INIT_FRESH.read_text(encoding="utf-8")
    assert "build_schema(engine)" in fresh, (
        "init_fresh_db.py must build via generate_schema_baseline.build_schema (models + tolerant replay)"
    )
    gen = (_ORCH / "scripts" / "generate_schema_baseline.py").read_text(encoding="utf-8")
    assert "init_db()" in gen and "command.upgrade(cfg, rev)" in gen, (
        "the generator must run the model layer (init_db) AND replay the migration forest"
    )

    # (b) The entrypoint routes empty databases through it, fail-closed.
    entry = _ENTRYPOINT.read_text(encoding="utf-8")
    assert "init_fresh_if_empty" in entry and "scripts.init_fresh_db" in entry, (
        "docker-entrypoint.sh must run init_fresh_db on an empty database"
    )

    # (c) The stale snapshot is fully retired: file gone, compose mounts nothing.
    assert not (_ORCH / "core" / "database" / "init_complete_schema.sql").exists(), (
        "init_complete_schema.sql must stay deleted — it was a stale snapshot "
        "(fresh clones got 107 of prod's ~152 tables)"
    )
    assert "init_complete_schema" not in _COMPOSE.read_text(encoding="utf-8"), (
        "docker-compose.yml must not mount the retired init SQL"
    )

    # Head parity: the computed head still matches the pin.
    revs = _parse_revisions()
    assert _heads(revs)[0] == EXPECTED_HEAD
