"""PRD-236 W1 — the catalogue knows who serves what.

Pure tests (no Postgres, no network): fake sessions stand in for the ORM, the
NVIDIA list is stubbed at the httpx boundary. What is pinned:

- the migration chains onto the PRD-234 S1a head and the head guard follows;
- pricing tiers derive from the row price; a route key is "provider:model_id";
- `_find_route` honours the caller's route, then OpenRouter's row, then any;
- `_model_to_out` labels the route, marks free routes and missing keys;
- the NVIDIA sync borrows metadata from OpenRouter's row for the same vendor id
  (alias-aware), prices the route at zero, skips non-chat ids, records a job;
- `check_model_for_agent` judges the tagged route only;
- `UsageTracker` prices the route that served the call;
- the manifest lists the catalogue and sync endpoints (PRD-287 US-306 deleted `installed-ids`).
"""
from __future__ import annotations

import json
import sys
import types
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from core.llm import providers as reg


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


def _row(**kw):
    base = dict(
        id=1, provider="moonshotai", serving_provider="openrouter", model_id="moonshotai/kimi-k3",
        display_name="Kimi K3", model_family="moonshotai", description="d", context_window=1048576,
        max_output_tokens=32768, input_cost_per_1k_tokens=0.003, output_cost_per_1k_tokens=0.015,
        capabilities={}, recommended_for=[], supports_functions=True, supports_vision=False,
        supports_streaming=True, status="active", sourcing="aggregator", category="premium",
        tags=["function-calling"], is_featured=False, is_default=False, is_suggested=False, requires_plan=None,
        install_count=0,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class _Q:
    """A query whose filters are evaluated in Python over a row list.

    Like SQLAlchemy, ``filter()`` returns a NEW query and never mutates the
    receiver (the code under test reuses a base query for several probes).
    Understood predicate shapes: ``Column == value`` on any attribute,
    ``Column.endswith(x)``, ``~Column.in_(xs)``; anything else is a no-op.
    """

    def __init__(self, rows):
        self._rows = list(rows)

    @staticmethod
    def _apply(rows, clause):
        try:
            op = clause.operator.__name__
        except Exception:
            op = ""
        try:
            if op == "eq":
                col, val = clause.left.name, clause.right.value
                return [r for r in rows if getattr(r, col, None) == val]
            if op in ("endswith_op", "endswith"):
                col, val = clause.left.name, clause.right.value
                return [r for r in rows if str(getattr(r, col, "")).endswith(val)]
            if op in ("not_in_op", "notin_op"):
                col = clause.left.name
                right = clause.right
                if hasattr(right, "value") and isinstance(right.value, (list, tuple, set)):
                    vals = list(right.value)
                elif hasattr(right, "element") and hasattr(right.element, "clauses"):
                    vals = [b.value for b in right.element.clauses]
                else:
                    vals = []
                return [r for r in rows if getattr(r, col, None) not in vals]
        except Exception:
            return rows
        return rows

    def filter(self, *clauses):
        rows = self._rows
        for c in clauses:
            rows = self._apply(rows, c)
        return _Q(rows)

    def update(self, values, synchronize_session=False):
        for r in self._rows:
            for k, v in values.items():
                setattr(r, k, v)
        return len(self._rows)

    def with_for_update(self):
        """PRD-287 US-406: the routes about to be retired are locked first (a no-op in memory)."""
        return self

    def join(self, *_a, **_k):
        return self

    def first(self):
        return self._rows[0] if self._rows else None

    def all(self):
        return list(self._rows)

    def order_by(self, *_a):
        return self

    def distinct(self):
        return self


class _Session:
    def __init__(self, rows_by_model=None, cache_rows=None, jobs=None):
        self.rows = rows_by_model or []
        self.cache = cache_rows or []
        self.added = []
        self.executed = []
        self.commits = 0

    def query(self, model, *rest):
        name = getattr(model, "__name__", "") or getattr(getattr(model, "class_", None), "__name__", "")
        if "Cache" in name:
            return _Q(self.cache)
        if "Job" in name:
            return _Q([])
        return _Q(self.rows)

    def add(self, obj):
        self.added.append(obj)

    def execute(self, stmt, *a, **k):
        self.executed.append(stmt)

    def commit(self):
        self.commits += 1

    def rollback(self):
        pass

    def flush(self):
        pass

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# S1.1 — migration + head guard
# --------------------------------------------------------------------------- #


def test_migration_chains_onto_prd234_head_and_guard_follows():
    versions = Path(__file__).resolve().parents[1] / "alembic" / "versions"
    src = (versions / "prd236_w1_serving_provider.py").read_text()
    assert 'revision = "prd236_w1_serving_provider"' in src
    assert 'down_revision = "prd234_s1a_cli_hosts_runtime_ref"' in src
    assert "uq_llm_models_provider_model" in src and "serving_provider" in src
    assert "new_column_name=\"sourcing\"" in src  # PRD-223 Q1 executed
    # 2026-09-08: prd237_users_chat_sessions chained onto the same S1a head, so the
    # single head is the merge revision that joins the two; the guard follows it.
    merge = (versions / "prd236w1_prd237_merge.py").read_text()
    assert 'revision = "prd236w1_prd237_merge"' in merge
    assert '"prd236_w1_serving_provider"' in merge and '"prd237_users_chat_sessions"' in merge
    # 2026-09-09: the analytics cost-tracking revisions chain onto that merge (via
    # prd240_merge_heads, which also joins the calendar chain); the guard follows.
    cache = (versions / "prd240_llm_usage_cache_tokens.py").read_text()
    assert 'down_revision = "prd240_merge_heads"' in cache
    joins = (versions / "prd240_merge_heads.py").read_text()
    assert '"prd236w1_prd237_merge"' in joins and '"calendar_scheduled_board_tasks"' in joins
    # 2026-09-11: users_last_sign_in_column chains onto the cache-tokens revision
    # (declaring users.last_sign_in, which the operator console now reads); the
    # guard follows it.
    last_seen = (versions / "users_last_sign_in_column.py").read_text()
    assert 'down_revision = "prd240_llm_usage_cache_tokens"' in last_seen
    guard = (Path(__file__).resolve().parent / "test_prd209_alembic_single_head.py").read_text()
    # 2026-09-11: tool_execution_logs_workspace_user_idx chains onto that (the team page's
    # activity index); the guard follows it.
    idx = (versions / "tool_execution_logs_workspace_user_idx.py").read_text()
    assert 'down_revision = "users_last_sign_in_column"' in idx
    # 2026-09-18: kb_multimodal_tables chains onto that (the multimodal knowledge
    # tables the fresh path lost); the guard follows it.
    kb = (versions / "kb_multimodal_tables.py").read_text()
    assert 'down_revision = "tool_execution_logs_workspace_user_idx"' in kb
    # 2026-09-22: llm_usage_agent_name chains onto that (F049 — a deleted agent's
    # spend keeps its name).
    named = (versions / "llm_usage_agent_name.py").read_text()
    assert 'down_revision = "kb_multimodal_tables"' in named
    # 2026-09-23: f125_playbook_timeouts_seconds chains onto that (F125 — legacy
    # millisecond playbook timeouts become seconds once).
    seconds = (versions / "f125_playbook_timeouts_seconds.py").read_text()
    assert 'down_revision = "llm_usage_agent_name"' in seconds
    # 2026-09-23: prd251_socials chains onto kb_multimodal_tables too (PRD-251's one
    # Socials migration), and f049_prd251_merge_heads joins it with F125.
    socials = (versions / "prd251_socials.py").read_text()
    assert 'down_revision = "kb_multimodal_tables"' in socials
    joined = (versions / "f049_prd251_merge_heads.py").read_text()
    assert '"f125_playbook_timeouts_seconds"' in joined and '"prd251_socials"' in joined
    # 2026-09-25: f155_chats_widget_key_id chains onto that (F155 — the widget key
    # that started a conversation).
    widget_key = (versions / "f155_chats_widget_key_id.py").read_text()
    assert 'down_revision = "f049_prd251_merge_heads"' in widget_key
    # 2026-09-25: f156_harness_task_ledger chains onto that (F156 — the HARNESS
    # ledger in the database).
    ledger = (versions / "f156_harness_task_ledger.py").read_text()
    assert 'down_revision = "f155_chats_widget_key_id"' in ledger
    # 2026-09-25: llm_usage_execution_index chains onto that (F153 — the index the
    # mission budget reads).
    index = (versions / "llm_usage_execution_index.py").read_text()
    assert 'down_revision = "f156_harness_task_ledger"' in index
    # 2026-09-25: prd251_wave1 chains onto the merge too (PRD-251 Wave 1's one migration).
    wave1 = (versions / "prd251_wave1.py").read_text()
    assert 'down_revision = "f049_prd251_merge_heads"' in wave1
    # 2026-09-26: prd251w1_merge_heads joins the two into one head; the guard follows it.
    joined_w1 = (versions / "prd251w1_merge_heads.py").read_text()
    assert '"llm_usage_execution_index"' in joined_w1 and '"prd251_wave1"' in joined_w1
    # 2026-09-29: document_chunks_ingestion_columns chains onto that (#825 — the
    # columns document ingestion writes); the guard follows it.
    chunks = (versions / "document_chunks_ingestion_columns.py").read_text()
    assert 'down_revision = "prd251w1_merge_heads"' in chunks
    # 2026-10-02: prd252_ticket_numbers merges the two heads #852 left (PRD-252 R4).
    numbers = (versions / "prd252_ticket_numbers.py").read_text()
    assert 'down_revision = ("prd251_wave2", "document_chunks_ingestion_columns")' in numbers
    # 2026-10-02 (PRD-251B Wave 1): prd251b_wave1 chains onto that merge — the ONE
    # migration of the Studio wave (social_posts.planned_for, length_seconds, the
    # text format); the guard follows it.
    studio = (versions / "prd251b_wave1.py").read_text()
    assert 'down_revision = "prd252_ticket_numbers"' in studio
    # 2026-10-03 (PRD-251B Wave 2): prd251b_wave2 chains onto it — the ONE migration of
    # the plans wave (the plan columns, slot_key, music, social_topics); the guard follows it.
    plans = (versions / "prd251b_wave2.py").read_text()
    assert 'down_revision = "prd251b_wave1"' in plans
    # 2026-10-03 (PRD-251B Wave 3): prd251b_wave3 chains onto it — the ONE migration of the
    # brand kit wave (the reference_image flag in the media allowlist); the guard follows it.
    brand = (versions / "prd251b_wave3.py").read_text()
    assert 'down_revision = "prd251b_wave2"' in brand
    # 2026-10-04 (PRD-251C Wave 2): prd251c_wave2 chains onto it — the ONE migration of the
    # weekly batches wave (social_posts.batch_key); the guard follows it.
    batches = (versions / "prd251c_wave2.py").read_text()
    assert 'down_revision = "prd251b_wave3"' in batches
    # 2026-10-04 (PRD-251C Wave 4): prd251c_wave4 chains onto it — the ONE migration of the
    # results and voice wave (social_post_stats, social_voice_examples); the guard follows it.
    results = (versions / "prd251c_wave4.py").read_text()
    assert 'down_revision = "prd251c_wave2"' in results
    # 2026-10-04 (Deliverables): outputs_heartbeat_reports chains onto it — a CLI heartbeat's
    # ticket report is a heartbeat in v_workspace_outputs; the guard follows it.
    heartbeats = (versions / "outputs_heartbeat_reports.py").read_text()
    assert 'down_revision = "prd251c_wave4"' in heartbeats
    # 2026-10-05 (#840): workflows_tags_jsonb chains onto it — workflows.tags becomes
    # JSONB so ix_workflows_tags_gin can actually be built; the guard follows it.
    tags_jsonb = (versions / "workflows_tags_jsonb.py").read_text()
    assert 'down_revision = "outputs_heartbeat_reports"' in tags_jsonb
    # 2026-10-05 (#873): user_api_keys_base_url chains onto it — a workspace key carries
    # its own endpoint (Azure's resource URL); the guard follows it.
    key_endpoint = (versions / "user_api_keys_base_url.py").read_text()
    assert 'down_revision = "workflows_tags_jsonb"' in key_endpoint
    # 2026-10-09: user_api_keys_provider_workspace_id chains onto it — an organization-level
    # Anthropic key carries the workspace it bills; the guard follows it.
    key_workspace = (versions / "user_api_keys_provider_workspace_id.py").read_text()
    assert 'down_revision = "user_api_keys_base_url"' in key_workspace
    # 2026-10-11 (PRD-258 Wave 1): prd258_voice_timings chains onto it — the ONE migration of
    # the voice-measure wave (voice_turns timings, voice_calls.vendor_latency); the guard follows it.
    timings = (versions / "prd258_voice_timings.py").read_text()
    assert 'down_revision = "user_api_keys_provider_workspace_id"' in timings
    # 2026-10-17 (PRD-261 W-B1, A-05): prd261_themes chains onto it — the ONE migration of
    # installable themes, Phase A and C (the nine theme tables).
    themes = (versions / "prd261_themes.py").read_text()
    assert 'down_revision = "prd258_voice_timings"' in themes
    # 2026-10-18 (PRD-263 PR-1B): prd263_harness_runs chains onto prd261_themes — the HARNESS
    # run table (harness_runs), a new table only.
    harness_runs = (versions / "prd263_harness_runs.py").read_text()
    assert 'down_revision = "prd261_themes"' in harness_runs
    # 2026-10-19: auto_haiku_default_20261019 chains onto it — a data migration (the
    # platform default for Auto becomes Haiku 5.5, the Auto rows on it move).
    haiku_default = (versions / "auto_haiku_default_20261019.py").read_text()
    assert 'down_revision = "prd263_harness_runs"' in haiku_default
    # 2026-10-19 (PRD-262 US-030): prd262_boot_columns chains onto auto_haiku_default_20261019 —
    # main.py's per-boot ALTERs (a system_prompts flag, skills.content_hash) become a
    # revision.
    boot_columns = (versions / "prd262_boot_columns.py").read_text()
    assert 'down_revision = "auto_haiku_default_20261019"' in boot_columns
    # 2026-10-20 (PRD-263 PR-3D): prd263_harness_ledger_grants chains onto it — the HARNESS
    # ledger gains the governed apply columns and its held rows become expired; the guard follows it.
    ledger_grants = (versions / "prd263_harness_ledger_grants.py").read_text()
    assert 'down_revision = "prd262_boot_columns"' in ledger_grants
    # 2026-10-19 (PRD-264 EUAI-10): prd264_content_provenance chains onto
    # prd263_harness_ledger_grants — the provenance record (content_provenance), a
    # new table only; the guard follows it.
    provenance = (versions / "prd264_content_provenance.py").read_text()
    assert 'down_revision = "prd263_harness_ledger_grants"' in provenance
    # 2026-10-20 (PRD-264 EUAI-08b): prd264_blog_review chains onto it — blog_posts gains
    # reviewed_by_user_id, reviewed_at and reviewed_content_sha256 (three nullable columns); the
    # guard follows it.
    blog_review = (versions / "prd264_blog_review.py").read_text()
    assert 'down_revision = "prd264_content_provenance"' in blog_review
    # 2026-10-19 (Clerk production cutover): clerk_user_relinks_20261019 chains onto
    # prd264_blog_review — a new table only (the audit record of the one-time
    # relink); the guard follows it.
    relinks = (versions / "clerk_user_relinks_20261019.py").read_text()
    assert 'down_revision = "prd264_blog_review"' in relinks
    # 2026-10-20 (PRD-265 W1): prd265_credit_ledger chains onto it — the credit ledger and
    # balances (new tables), llm_usage.ask_id, and trials as credit grants; the guard follows it.
    credit_ledger = (versions / "prd265_credit_ledger.py").read_text()
    assert 'down_revision = "clerk_user_relinks_20261019"' in credit_ledger
    # 2026-10-21 (PRD-266 W1 Connect): prd266_mobile_devices chains onto
    # clerk_user_relinks_20261019 too — the Automatos Go backend's device-pairing
    # tables, a new table only. A second, independent head alongside
    # prd265_credit_ledger (both PRs branched the same parent without a merge
    # revision); the guard follows it.
    mobile_devices = (versions / "prd266_mobile_devices.py").read_text()
    assert 'down_revision = "clerk_user_relinks_20261019"' in mobile_devices
    # 2026-10-22: prd266_merge_heads joins the two — a production database already
    # had both independently stamped (alembic upgrade heads, plural, before this
    # merge revision existed); rewriting prd266_mobile_devices' down_revision to
    # chain onto prd265_credit_ledger directly crashed that database ("Requested
    # revision ... overlaps with other requested revisions ..."). Pure merge, no
    # schema operations (mirrors prd203_merge_heads); the guard follows it.
    merged = (versions / "prd266_merge_heads.py").read_text()
    assert 'down_revision = (' in merged
    assert '"prd265_credit_ledger"' in merged and '"prd266_mobile_devices"' in merged
    # 2026-10-23 (PRD-265 W2): prd265_billing chains onto the merge — billing_accounts and
    # billing_events (new tables only); the guard follows it.
    billing = (versions / "prd265_billing.py").read_text()
    assert 'down_revision = "prd266_merge_heads"' in billing
    # 2026-10-23 (PRD-265 W2, payments in Studio): prd265_billing_in_studio chains onto it —
    # four nullable billing_accounts columns, added by ALTER (prd265_billing had already run).
    in_studio = (versions / "prd265_billing_in_studio.py").read_text()
    assert 'down_revision = "prd265_billing"' in in_studio
    # 2026-10-21 (PRD-261 W-C3, C-05f): prd261_revocation_feed chains onto
    # prd265_billing_in_studio (re-chained from clerk_user_relinks_20261019, then from
    # prd265_billing, as W-C3 merged main, 23 Oct) —
    # theme_revocations.origin and the single-row theme_revocation_sync table; the guard
    # follows it.
    revocation_feed = (versions / "prd261_revocation_feed.py").read_text()
    assert 'down_revision = "prd265_billing_in_studio"' in revocation_feed
    # 2026-10-24 (PRD-266 W2 Push, US-010b): prd266_w2_push chains onto it —
    # mobile_push_tickets and mobile_digest_posts, new tables only; the guard follows it.
    w2_push = (versions / "prd266_w2_push.py").read_text()
    assert 'down_revision = "prd261_revocation_feed"' in w2_push
    # 2026-10-28 (PRD-268 W1 Check-ins, US-C01): prd268_w1_proactive chains onto it —
    # proactive_suggestions, proactive_runs and proactive_person_settings, new tables only;
    # the guard follows it.
    proactive = (versions / "prd268_w1_proactive.py").read_text()
    assert 'down_revision = "prd266_w2_push"' in proactive
    # 2026-10-28 (PRD-268 W2 Delivery, US-C19a): prd268_w2_delivery chains onto it — the
    # push-type CHECK widens to suggestion and mobile_devices gains push_categories; the guard
    # follows it.
    delivery = (versions / "prd268_w2_delivery.py").read_text()
    assert 'down_revision = "prd268_w1_proactive"' in delivery
    # 2026-10-29 (PRD-268 W3 Follow-ups, US-C11a): prd268_w3_follow_ups chains onto it — the
    # deliver_as CHECK widens to follow_up, agent_scheduled_tasks gains for_user_id, the outcome
    # CHECK gains posted and proactive_calibrations is new.
    follow_ups = (versions / "prd268_w3_follow_ups.py").read_text()
    assert 'down_revision = "prd268_w2_delivery"' in follow_ups
    # 2026-10-30 (PRD-270 W1 the open Marketplace, US-270-00): prd270_w1_cloud_sync chains onto
    # it (re-chained from prd268_w1_proactive, then prd268_w2_delivery, as W1 merged main, 31 Oct)
    # — theme_packages.source and the single-row marketplace_cloud_sync table; the guard follows it.
    cloud_sync = (versions / "prd270_w1_cloud_sync.py").read_text()
    assert 'down_revision = "prd268_w3_follow_ups"' in cloud_sync
    # 2026-10-31 (PRD-270 W2 Cloud bundles, US-270-11a): prd270_w2_cloud_bundles chains onto
    # it — marketplace_cloud_items, a new table only; the guard follows it.
    cloud_bundles = (versions / "prd270_w2_cloud_bundles.py").read_text()
    assert 'down_revision = "prd270_w1_cloud_sync"' in cloud_bundles
    # 2026-11-06 (PRD-273 W1 Move a workspace, export): prd273_w1_workspace_move_jobs chains onto
    # it — workspace_move_jobs, a new table only.
    move_jobs = (versions / "prd273_w1_workspace_move_jobs.py").read_text()
    assert 'down_revision = "prd270_w2_cloud_bundles"' in move_jobs
    # 2026-11-07 (Auto's soul, one source): auto_soul_one_source_20261107 chains onto that — a
    # data migration only (the settings soul onto the Auto row); the guard follows it.
    one_soul = (versions / "auto_soul_one_source_20261107.py").read_text()
    assert 'down_revision = "prd273_w1_workspace_move_jobs"' in one_soul
    # 2026-11-09 (Automatos for products, Wave 4): memory_profiles_20261109 chains onto that —
    # memory_profiles, a new table only; the guard follows it.
    profiles = (versions / "memory_profiles_20261109.py").read_text()
    assert 'down_revision = "auto_soul_one_source_20261107"' in profiles
    # 2026-11-09 (Automatos for products, Wave 1): run_callbacks_20261109 chains onto that —
    # workspace_signing_secrets and run_callbacks, new tables only; the guard follows it.
    callbacks = (versions / "run_callbacks_20261109.py").read_text()
    assert 'down_revision = "memory_profiles_20261109"' in callbacks
    # 2026-11-09 (Automatos for products, Wave 1): execute_idempotency_20261109 chains onto that —
    # one partial unique index on board_tasks, no table and no row changed; the guard follows it.
    idempotency = (versions / "execute_idempotency_20261109.py").read_text()
    assert 'down_revision = "run_callbacks_20261109"' in idempotency
    # 2026-11-10 (Automatos for products, Wave 1): server_key_chat_20261110 chains onto that —
    # two nullable columns on sdk_api_keys, no row changed; the guard follows it.
    key_chat = (versions / "server_key_chat_20261110.py").read_text()
    assert 'down_revision = "execute_idempotency_20261109"' in key_chat
    # 2026-11-10 (Automatos for products, Wave 3): end_users_20261110 chains onto that —
    # end_users, a new table only; the guard follows it.
    end_users = (versions / "end_users_20261110.py").read_text()
    assert 'down_revision = "server_key_chat_20261110"' in end_users
    # 2026-11-11 (Automatos for products, Wave 3): end_user_chats_20261111 chains onto that —
    # one nullable column on chats and its partial index, no row changed; the guard follows it.
    end_user_chats = (versions / "end_user_chats_20261111.py").read_text()
    assert 'down_revision = "end_users_20261110"' in end_user_chats
    # 2026-11-11 (Automatos for products, Wave 3): end_users_erasing_20261111 chains onto that —
    # one nullable column on end_users, no row changed; the guard follows it.
    erasing = (versions / "end_users_erasing_20261111.py").read_text()
    assert 'down_revision = "end_user_chats_20261111"' in erasing
    # 2026-11-11 (Durable background work, Wave 1a): jobs_20261111 chains onto that —
    # jobs, a new table only; the guard follows it.
    jobs = (versions / "jobs_20261111.py").read_text()
    assert 'down_revision = "end_users_erasing_20261111"' in jobs
    # 2026-11-12 (Durable background work, §10-7): jobs_schema_20261112 chains onto that —
    # the jobs table moves into its own schema; the guard follows it.
    moved = (versions / "jobs_schema_20261112.py").read_text()
    assert 'down_revision = "jobs_20261111"' in moved
    # 2026-11-12 (Durable background work, Wave 2b): job_schedules_20261112 chains onto that —
    # jobs.job_schedules, a new table only; the guard follows it.
    cursors = (versions / "job_schedules_20261112.py").read_text()
    assert 'down_revision = "jobs_schema_20261112"' in cursors
    # 2026-11-13 (Automatos for products, Wave 5a): products_20261113 chains onto that —
    # products, a new table only; the guard follows it.
    products = (versions / "products_20261113.py").read_text()
    assert 'down_revision = "job_schedules_20261112"' in products
    # 2026-11-13 (Automatos for products, Wave 5b): product_workspaces_20261113 chains onto that —
    # a new column and a unique partial index; the guard follows it.
    found = (versions / "product_workspaces_20261113.py").read_text()
    assert 'down_revision = "products_20261113"' in found
    # 2026-11-13 (Automatos for products, Wave 5d): credit_ledger_sub_tenant_20261113 chains onto that —
    # a new nullable column and a partial index; the guard follows it.
    spent = (versions / "credit_ledger_sub_tenant_20261113.py").read_text()
    assert 'down_revision = "product_workspaces_20261113"' in spent
    # 2026-11-16 (PRD-251D Wave 3, US-D301): prd251d_wave3 chains onto that —
    # social_posts.look, a new nullable column; the guard follows it.
    looks = (versions / "prd251d_wave3.py").read_text()
    assert 'down_revision = "credit_ledger_sub_tenant_20261113"' in looks
    # 2026-11-16 (Automatos for products, Wave 1): chat_turn_keys_20261116 chains onto
    # credit_ledger_sub_tenant_20261113 too — a new table only. A second head beside prd251d_wave3:
    # the two merged minutes apart on 17 Nov, each green without the other.
    turn_keys = (versions / "chat_turn_keys_20261116.py").read_text()
    assert 'down_revision = "credit_ledger_sub_tenant_20261113"' in turn_keys
    # 2026-11-17: merge_heads_20261117 joins the two. A database deployed from the two-headed main
    # is stamped at both (alembic upgrade heads, plural), so neither is re-chained (the
    # prd266_merge_heads lesson). Pure merge, no schema operations; the guard follows it.
    joined = (versions / "merge_heads_20261117.py").read_text()
    assert 'down_revision = (' in joined
    assert '"prd251d_wave3"' in joined and '"chat_turn_keys_20261116"' in joined
    assert "from alembic import op" not in joined
    # 2026-11-20 (PRD-277 Wave 2, US-201 and US-203): prd277_w2_identities_20261120 chains onto
    # the merge — user_identities, a new table, and users.system_role, a new nullable column;
    # the guard follows it.
    people = (versions / "prd277_w2_identities_20261120.py").read_text()
    assert 'down_revision = "merge_heads_20261117"' in people
    # 2026-11-20 (PRD-277 Wave 3, US-301): prd277_w3_sessions_20261120 chains onto Wave 2's
    # revision — auth_sessions, a new table; the guard follows it.
    sessions = (versions / "prd277_w3_sessions_20261120.py").read_text()
    assert 'down_revision = "prd277_w2_identities_20261120"' in sessions
    # 2026-11-20 (PRD-277 Wave 4, US-402): prd277_w4_oidc_sign_ins_20261120 chains onto Wave 3's
    # revision — oidc_pending_sign_ins, a new table; the guard follows it.
    sign_ins = (versions / "prd277_w4_oidc_sign_ins_20261120.py").read_text()
    assert 'down_revision = "prd277_w3_sessions_20261120"' in sign_ins
    # 2026-11-20 (PRD-277 Wave 4 part 2, US-406): prd277_w4b_step_up_20261120 chains onto Wave 4's
    # first revision — oidc_pending_sign_ins.step_up_session_id, a new nullable column; the guard follows it.
    step_up = (versions / "prd277_w4b_step_up_20261120.py").read_text()
    assert 'down_revision = "prd277_w4_oidc_sign_ins_20261120"' in step_up
    # 2026-11-21 (PRD-277 Wave 6 part 2, US-603): prd277_w6b_phone_sign_in_20261121 chains onto Wave 4
    # part 2's revision — the 'oidc' device kind and the columns a phone's sign-in keeps; the guard follows it.
    phone = (versions / "prd277_w6b_phone_sign_in_20261121.py").read_text()
    assert 'down_revision = "prd277_w4b_step_up_20261120"' in phone
    # 2026-12-01 (PRD-286 Wave 2, R2 and R5): prd286_w2_added_to_disconnected_20261201 chains onto Wave 6
    # part 2's revision — composio_connections 'added' rows become 'disconnected'; the guard follows it.
    moved = (versions / "prd286_w2_added_to_disconnected_20261201.py").read_text()
    assert 'down_revision = "prd277_w6b_phone_sign_in_20261121"' in moved
    # 2026-12-02 (PRD-285 Wave 4, US-402): prd285_w4_models_per_workspace_20261202 chains onto PRD-286
    # Wave 2's revision — a model name once per workspace on llm_models; the guard follows it.
    per_workspace = (versions / "prd285_w4_models_per_workspace_20261202.py").read_text()
    assert 'down_revision = "prd286_w2_added_to_disconnected_20261201"' in per_workspace
    # 2026-12-02 (PRD-287 Wave 1, US-102 and US-104): prd287_w1_key_state_and_facts_20261202 chains onto
    # PRD-285 Wave 4's revision — a key's state and a model's facts, new columns only; the guard follows it.
    key_state = (versions / "prd287_w1_key_state_and_facts_20261202.py").read_text()
    assert 'down_revision = "prd285_w4_models_per_workspace_20261202"' in key_state
    # 2026-12-02 (PRD-288 Wave 1, §9.2): prd288_w1_module_host_20261202 chains onto PRD-287 Wave 1's
    # revision — module_packages, workspace_modules and sdk_api_keys.module_id; the guard follows it.
    module_host = (versions / "prd288_w1_module_host_20261202.py").read_text()
    assert 'down_revision = "prd287_w1_key_state_and_facts_20261202"' in module_host
    # 2026-12-02 (PRD-287 Wave 2, US-205): prd287_w2_suggested_model_20261202 chains onto PRD-288 Wave 1's
    # revision — llm_models.is_suggested and its one-per-provider index; the guard follows it.
    suggested = (versions / "prd287_w2_suggested_model_20261202.py").read_text()
    assert 'down_revision = "prd288_w1_module_host_20261202"' in suggested
    # 2026-12-02 (PRD-289 Wave 1, US-101): prd289_w1_rooms_20261202 chains onto PRD-287 Wave 2's
    # revision — rooms: chat_members, chats.room_kind and four nullable messages columns; the guard follows it.
    rooms = (versions / "prd289_w1_rooms_20261202.py").read_text()
    assert 'down_revision = "prd287_w2_suggested_model_20261202"' in rooms
    # 2026-12-03: messages_chat_created_index_20261203 chains onto PRD-289 Wave 1's revision — the index
    # ix_messages_chat_created on messages (chat_id, created_at, id); the guard follows it.
    chat_index = (versions / "messages_chat_created_index_20261203.py").read_text()
    assert 'down_revision = "prd289_w1_rooms_20261202"' in chat_index
    # 2026-12-03 (PRD-287 Wave 4, US-410): prd287_w4_key_tried_at_20261203 chains onto the messages chat
    # index — user_api_keys.check_tried_at; the guard follows it.
    key_tried = (versions / "prd287_w4_key_tried_at_20261203.py").read_text()
    assert 'down_revision = "messages_chat_created_index_20261203"' in key_tried
    # 2026-12-03 (PRD-288 Wave 3, §11.2 and §11.6): prd288_w3_records_and_pages_20261203 chains onto PRD-287
    # Wave 4's revision — module_records, page_documents and two export times on workspace_modules; the guard
    # follows it.
    records = (versions / "prd288_w3_records_and_pages_20261203.py").read_text()
    assert 'down_revision = "prd287_w4_key_tried_at_20261203"' in records
    # 2026-12-03 (PRD-289 Wave 4, US-402): prd289_w4_room_mute_20261203 chains onto PRD-288 Wave 3's revision —
    # chat_members.muted and the push-type CHECK widened to room_mention; the guard follows it.
    room_mute = (versions / "prd289_w4_room_mute_20261203.py").read_text()
    assert 'down_revision = "prd288_w3_records_and_pages_20261203"' in room_mute
    # 2026-12-03 (PRD-289 Wave 2, US-201): prd289_w2_agent_asks_20261203 chains onto the room mute revision —
    # the agent_asks table; the guard follows it.
    agent_asks = (versions / "prd289_w2_agent_asks_20261203.py").read_text()
    assert 'down_revision = "prd289_w4_room_mute_20261203"' in agent_asks
    # 2026-12-03 (PRD-290 Wave 1, US-102): prd290_w1_module_owner_20261203 chains onto the agent asks revision —
    # the owner_type rules widened to a module's own rows; the guard follows it.
    module_owner = (versions / "prd290_w1_module_owner_20261203.py").read_text()
    assert 'down_revision = "prd289_w2_agent_asks_20261203"' in module_owner
    # 2026-12-03 (PRD-291 Wave 3, US-304): prd291_w3_agents_unmapped_columns_20261203 chains onto PRD-290 Wave 1's
    # revision — the three agents columns no model maps, dropped IF EXISTS; the guard follows it.
    agent_columns = (versions / "prd291_w3_agents_unmapped_columns_20261203.py").read_text()
    assert 'down_revision = "prd290_w1_module_owner_20261203"' in agent_columns
    # 2026-12-05 (PRD-294 Wave 1, US-101): prd294_w1_scoring_removed_20261205 chains onto PRD-291 Wave 3's
    # revision — the removed prompt scoring's runs table and two columns, dropped IF EXISTS; the guard follows it.
    scoring_removed = (versions / "prd294_w1_scoring_removed_20261205.py").read_text()
    assert 'down_revision = "prd291_w3_agents_unmapped_columns_20261203"' in scoring_removed
    # 2026-12-05 (PRD-293 Wave 1, US-101): prd293_w1_dead_settings_20261205 chains onto PRD-294 Wave 1's
    # revision — the seeded system_settings rows nothing reads, deleted by category and key; the guard follows it.
    dead_settings = (versions / "prd293_w1_dead_settings_20261205.py").read_text()
    assert 'down_revision = "prd294_w1_scoring_removed_20261205"' in dead_settings
    # 2026-12-05 (PRD-293 Wave 1, US-109): prd293_w1_setting_set_by_20261205 chains onto the dead settings
    # revision — who set an install-wide setting and when, two nullable columns; the guard follows it.
    setting_set_by = (versions / "prd293_w1_setting_set_by_20261205.py").read_text()
    assert 'down_revision = "prd293_w1_dead_settings_20261205"' in setting_set_by
    # 2026-12-05 (PRD-293 Wave 1, US-110): prd293_w1_spend_limit_20261205 chains onto that revision — a chosen
    # daily spend limit is carried over and the legacy row deleted; the guard follows it.
    spend_limit = (versions / "prd293_w1_spend_limit_20261205.py").read_text()
    assert 'down_revision = "prd293_w1_setting_set_by_20261205"' in spend_limit
    # 2026-12-05 (PRD-293 Wave 2, US-205 and US-117): prd293_w2_thinking_off_20261205 chains onto that revision — Auto's thinking level is Off in every workspace that never chose one; the guard follows it.
    prd293_w2_thinking_off = (versions / "prd293_w2_thinking_off_20261205.py").read_text()
    assert 'down_revision = "prd293_w1_spend_limit_20261205"' in prd293_w2_thinking_off
    # 2026-12-05 (PRD-293 Wave 2, US-205 and US-117): prd293_w2_sampling_rows_20261205 chains onto that revision — the six seeded top P and penalty rows are deleted by category and key (bound parameters); the guard follows it.
    prd293_w2_sampling_rows = (versions / "prd293_w2_sampling_rows_20261205.py").read_text()
    assert 'down_revision = "prd293_w2_thinking_off_20261205"' in prd293_w2_sampling_rows
    # 2026-12-05 (PRD-293 Wave 2, US-202): prd293_w2_limit_keys_20261205 chains onto that revision — the two request limits get their new names and their defaults, and a spend limit somebody chose is marked as set here; the guard follows it.
    prd293_w2_limit_keys = (versions / "prd293_w2_limit_keys_20261205.py").read_text()
    assert 'down_revision = "prd293_w2_sampling_rows_20261205"' in prd293_w2_limit_keys
    # 2026-12-05 (PRD-293 Wave 2, US-111): prd293_w2_rerank_key_20261205 chains onto that revision — reranking has one switch and the Cohere key moves to the install's key store; the guard follows it.
    prd293_w2_rerank_key = (versions / "prd293_w2_rerank_key_20261205.py").read_text()
    assert 'down_revision = "prd293_w2_limit_keys_20261205"' in prd293_w2_rerank_key
    # 2026-12-05 (PRD-293 Wave 2, US-210): prd293_w2b_set_by_20261205 chains onto that revision — a model key and a channel credential record when and by whom they were set; the guard follows it.
    prd293_w2b_set_by = (versions / "prd293_w2b_set_by_20261205.py").read_text()
    assert 'down_revision = "prd293_w2_rerank_key_20261205"' in prd293_w2b_set_by
    # 2026-12-05 (PRD-294): prd294_w1_prompt_changes_20261205 chains onto that revision — one live version per stored prompt, and the table of prompt changes; the guard follows it.
    prd294_w1_prompt_changes = (versions / "prd294_w1_prompt_changes_20261205.py").read_text()
    assert 'down_revision = "prd293_w2b_set_by_20261205"' in prd294_w1_prompt_changes
    # 2026-12-05 (PRD-294): prd294_w2_test_cases_20261205 chains onto that revision — the tables of prompt test cases and test runs; the guard follows it.
    prd294_w2_test_cases = (versions / "prd294_w2_test_cases_20261205.py").read_text()
    assert 'down_revision = "prd294_w1_prompt_changes_20261205"' in prd294_w2_test_cases
    # 2026-12-05 (PRD-294 Wave 3): prd294_w3_harness_target_slug_20261205 chains onto that revision — a HARNESS change can name the stored prompt it targets; the guard follows it.
    prd294_w3_harness_target_slug = (versions / "prd294_w3_harness_target_slug_20261205.py").read_text()
    assert 'down_revision = "prd294_w2_test_cases_20261205"' in prd294_w3_harness_target_slug
    # 2026-12-06 (PRD-295 Wave 2 S2.4): prd295_w2_connector_webhooks_20261206 chains onto that revision — durable connector_webhook_events table; the guard follows it.
    prd295_w2_connector_webhooks = (versions / "prd295_w2_connector_webhooks_20261206.py").read_text()
    assert 'down_revision = "prd294_w3_harness_target_slug_20261205"' in prd295_w2_connector_webhooks
    # 2026-12-06 (PRD-296 Wave 1 S1.1): prd296_w1_sandbox_git_grants_20261206 chains onto that revision — sandbox_git_grants table; the guard follows it.
    prd296_w1_git_grants = (versions / "prd296_w1_sandbox_git_grants_20261206.py").read_text()
    assert 'down_revision = "prd295_w2_connector_webhooks_20261206"' in prd296_w1_git_grants
    # 2026-12-06 (PRD-296 Wave 2 S2.1): prd296_w2_sandbox_sessions_20261206 chains onto that revision — sandbox_sessions table; the guard follows it.
    prd296_w2_sessions = (versions / "prd296_w2_sandbox_sessions_20261206.py").read_text()
    assert 'down_revision = "prd296_w1_sandbox_git_grants_20261206"' in prd296_w2_sessions
    # 2026-12-10 (PRD-297 Wave 3 US-301): prd297_w3_room_kind_crews_20261210 chains onto that revision — workspace_room_kind_crews table; the guard follows it.
    prd297_w3_crews = (versions / "prd297_w3_room_kind_crews_20261210.py").read_text()
    assert 'down_revision = "prd296_w2_sandbox_sessions_20261206"' in prd297_w3_crews
    # 2026-12-10 (Issue #1806): rooms_member_last_read_at_20261210 chains onto that revision — chat_members.last_read_at; the guard follows it.
    rooms_last_read = (versions / "rooms_member_last_read_at_20261210.py").read_text()
    assert 'down_revision = "prd297_w3_room_kind_crews_20261210"' in rooms_last_read
    # 2026-12-10 (PRD-300 Wave 1): prd300_w1_dashboards_20261210 chains onto that revision — the tables of dashboards and of their stored feed values; the guard follows it.
    prd300_w1_dashboards = (versions / "prd300_w1_dashboards_20261210.py").read_text()
    assert 'down_revision = "rooms_member_last_read_at_20261210"' in prd300_w1_dashboards
    # 2026-12-11 (PRD-274): agents_slug_per_workspace_20261211 chains onto that revision — the table-wide slug index goes, so agent slugs are unique per workspace everywhere; the guard follows it.
    agents_slug_per_workspace = (versions / "agents_slug_per_workspace_20261211.py").read_text()
    assert 'down_revision = "prd300_w1_dashboards_20261210"' in agents_slug_per_workspace
    # 2026-12-11 (PRD-300 W2 US-201): prd300_w2_feed_tried_at_20261211 chains onto that revision — adds dashboard_feed_values.tried_at, when a tool feed last ran; the guard follows it.
    prd300_w2_feed_tried_at = (versions / "prd300_w2_feed_tried_at_20261211.py").read_text()
    assert 'down_revision = "agents_slug_per_workspace_20261211"' in prd300_w2_feed_tried_at
    # 2026-12-11 (PRD-300 W2 US-220): prd300_w2_module_pages_a2ui_20261211 chains onto that revision — converts a module's stored page versions from automatos-page/v1 to A2UI 1.0 messages; the guard follows it.
    prd300_w2_module_pages_a2ui = (versions / "prd300_w2_module_pages_a2ui_20261211.py").read_text()
    assert 'down_revision = "prd300_w2_feed_tried_at_20261211"' in prd300_w2_module_pages_a2ui
    # 2026-12-12 (PRD-273 Wave 2): prd273_w2_workspace_import_sources chains onto that revision — workspace_import_sources idempotency map.
    prd273_w2_import = (versions / "prd273_w2_workspace_import_sources.py").read_text()
    assert 'down_revision = "prd300_w2_module_pages_a2ui_20261211"' in prd273_w2_import
    # 2026-12-12 (PRD-301 US-104): prd301_studio_look_20261212 chains onto prd273_w2_workspace_import_sources — theme_workspace_settings.studio_look and studio_look_locks, a workspace's Studio look and its locks; the guard follows it.
    prd301_studio_look = (versions / "prd301_studio_look_20261212.py").read_text()
    assert 'down_revision = "prd273_w2_workspace_import_sources"' in prd301_studio_look
    # 2026-12-13 (GDPR erasure audit persistence): gdpr_audit_logs_ws_nullable_20261213 chains onto prd301_studio_look_20261212 — audit_logs.workspace_id nullable with governance CHECK.
    gdpr_audit_ws = (versions / "gdpr_audit_logs_ws_nullable_20261213.py").read_text()
    assert 'down_revision = "prd301_studio_look_20261212"' in gdpr_audit_ws
    # 2026-12-13 (PRD-303 US-C1): prd303_end_users_in_rooms_20261213 chains onto gdpr_audit_logs_ws_nullable_20261213 — a product's end user as a room member (chat_members.end_user_record_id, display_name) and as a message's author (messages.author_end_user_record_id), ck_chat_members_one_member widened to one of three; the guard follows it.
    prd303_end_users_in_rooms = (versions / "prd303_end_users_in_rooms_20261213.py").read_text()
    assert 'down_revision = "gdpr_audit_logs_ws_nullable_20261213"' in prd303_end_users_in_rooms
    # 2026-12-22 (PRD-274, the spend cap): product_spend_cap_20261113 chains onto prd313_w4_feed_readers_20261222 — a
    # product's monthly credit cap and each of its workspaces' month; the guard follows it.
    spend_cap = (versions / "product_spend_cap_20261113.py").read_text()
    assert 'down_revision = "prd313_w4_feed_readers_20261222"' in spend_cap
    # 2026-12-22 (PRD-316 Wave 1): prd316_w1_signed_changes_20261222 chains onto product_spend_cap_20261113 — changes a person signs, their approval keys and the Executors; the guard follows it.
    prd316_signed_changes = (versions / "prd316_w1_signed_changes_20261222.py").read_text()
    assert 'down_revision = "product_spend_cap_20261113"' in prd316_signed_changes
    # 2026-12-23 (PRD-307 Wave 3): prd307_w3_workspace_prompts_20261223 chains onto prd316_w1_signed_changes_20261222 — the versions,
    # test cases and test runs of a workspace's own prompts; the guard follows it.
    workspace_prompts = (versions / "prd307_w3_workspace_prompts_20261223.py").read_text()
    assert 'down_revision = "prd316_w1_signed_changes_20261222"' in workspace_prompts
    # 2026-12-23 (PRD-300, with PRD-308/309): prd300_credential_servers_20261223 chains onto
    # prd307_w3_workspace_prompts_20261223 — the servers each telemetry datasource credential is sent to; the guard
    # follows it.
    credential_servers = (versions / "prd300_credential_servers_20261223.py").read_text()
    assert 'down_revision = "prd307_w3_workspace_prompts_20261223"' in credential_servers
    # 2026-12-23 (PRD-300 §5.4): prd300_key_minted_by_20261223 chains onto prd300_credential_servers_20261223 — the
    # person who made each server key; the guard follows it.
    minted_by = (versions / "prd300_key_minted_by_20261223.py").read_text()
    assert 'down_revision = "prd300_credential_servers_20261223"' in minted_by
    # 2026-12-23 (PRD-317 §5.3): prd317_prompt_version_aim_20261223 chains onto prd300_key_minted_by_20261223 —
    # HARNESS's aim JSONB column on system_prompt_versions; the guard follows it.
    prompt_aim = (versions / "prd317_prompt_version_aim_20261223.py").read_text()
    assert 'down_revision = "prd300_key_minted_by_20261223"' in prompt_aim
    # 2026-12-25 (PRD-320 Wave 1): prd320_w1_workflows_20261225 chains onto prd317_prompt_version_aim_20261223 —
    # workflows, their versions and their runs; the guard follows it.
    workflows = (versions / "prd320_w1_workflows_20261225.py").read_text()
    assert 'down_revision = "prd317_prompt_version_aim_20261223"' in workflows
    # 2026-12-25 (PRD-320 Wave 2): prd320_w2_workflow_drafts_20261225 chains onto it — drafts; the guard follows it.
    drafts = (versions / "prd320_w2_workflow_drafts_20261225.py").read_text()
    assert 'down_revision = "prd320_w1_workflows_20261225"' in drafts
    # 2026-12-25 (PRD-320 Wave 3): prd320_w3_approvals_20261225 chains onto it — groups, standing rules and who confirmed a
    # version; the guard follows it.
    approvals = (versions / "prd320_w3_approvals_20261225.py").read_text()
    assert 'down_revision = "prd320_w2_workflow_drafts_20261225"' in approvals
    # 2026-12-25 (PRD-320 Wave 4): prd320_w4_starts_20261225 chains onto it — what starts a workflow by itself; the guard follows it.
    starts = (versions / "prd320_w4_starts_20261225.py").read_text()
    assert 'down_revision = "prd320_w3_approvals_20261225"' in starts
    # 2026-12-24: hot_reads_indexes_20261224 chains onto prd320_w4_starts_20261225 — indexes for frequent reads
    # of four tables; the guard follows it.
    hot_reads = (versions / "hot_reads_indexes_20261224.py").read_text()
    assert 'down_revision = "prd320_w4_starts_20261225"' in hot_reads
    # 2026-12-25 (PRD-321 Wave 1A): prd321_w1_pdlc_apps_20261225 chains onto hot_reads_indexes_20261224 —
    # pdlc_apps table and run-owned sandbox session columns; the guard follows it.
    pdlc_apps = (versions / "prd321_w1_pdlc_apps_20261225.py").read_text()
    assert 'down_revision = "hot_reads_indexes_20261224"' in pdlc_apps
    # 2026-12-25 (PRD-321 Wave 1B): prd321_w1b_pdlc_approvals_20261225 chains onto prd321_w1_pdlc_apps_20261225 —
    # pdlc_approval_settings, user_github_links, and async check tracking columns; the guard follows it.
    pdlc_approvals = (versions / "prd321_w1b_pdlc_approvals_20261225.py").read_text()
    assert 'down_revision = "prd321_w1_pdlc_apps_20261225"' in pdlc_approvals
    # 2026-12-26 (PRD-321 Wave 2): prd321_w2_pdlc_ticket_to_merge_20261226 chains onto prd321_w1b_pdlc_approvals_20261225 —
    # merge_enabled and rootless container build columns on pdlc_apps; the guard follows it.
    pdlc_w2 = (versions / "prd321_w2_pdlc_ticket_to_merge_20261226.py").read_text()
    assert 'down_revision = "prd321_w1b_pdlc_approvals_20261225"' in pdlc_w2
    # 2026-12-26 (PRD-321 Wave 3): prd321_w3_pdlc_release_and_after_20261226 chains onto prd321_w2_pdlc_ticket_to_merge_20261226 —
    # release provenance/observability columns on pdlc_apps, pdlc_releases, and pdlc_incident_links; the guard follows it.
    pdlc_w3 = (versions / "prd321_w3_pdlc_release_and_after_20261226.py").read_text()
    assert 'down_revision = "prd321_w2_pdlc_ticket_to_merge_20261226"' in pdlc_w3
    track_c = (versions / "track_c_cli_host_owner_and_scope_20261227.py").read_text()
    assert 'down_revision = "prd321_w3_pdlc_release_and_after_20261226"' in track_c
    track_d = (versions / "track_d_multi_account_composio_bindings_20261227.py").read_text()
    assert 'down_revision = "track_c_cli_host_owner_and_scope_20261227"' in track_d
    assert 'EXPECTED_HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"' in guard


def test_orm_row_is_keyed_by_route():
    from core.models.core import LLMModel

    cols = {c.name for c in LLMModel.__table__.columns}
    assert {"serving_provider", "sourcing", "external_id"} <= cols
    assert "tier" not in cols
    uniques = [tuple(c.name for c in u.columns) for u in LLMModel.__table__.constraints if u.__class__.__name__ == "UniqueConstraint"]
    # PRD-285 W4 (§5.12): one row per route and workspace; NULLS NOT DISTINCT keeps the install's rows
    # (no workspace) one per route, as the rule before it did.
    assert ("serving_provider", "model_id", "workspace_id") in uniques
    (rule,) = [u for u in LLMModel.__table__.constraints if u.name == "uq_llm_models_provider_model"]
    assert rule.dialect_options["postgresql"]["nulls_not_distinct"] is True
    assert not LLMModel.__table__.c.model_id.unique


# --------------------------------------------------------------------------- #
# S1.3 — marketplace helpers
# --------------------------------------------------------------------------- #


def test_price_tier_and_route_key():
    from api.llm_marketplace import price_tier_for, route_key

    assert price_tier_for(0) == "free"
    assert price_tier_for(0.0004) == "budget"
    assert price_tier_for(0.003) == "mid"
    assert price_tier_for(0.0031) == "premium"
    assert route_key("nvidia", "moonshotai/kimi-k3") == "nvidia:moonshotai/kimi-k3"


def test_find_route_prefers_the_callers_route_then_openrouter_then_any():
    from api.llm_marketplace import _find_route

    nv = _row(id=2, serving_provider="nvidia", input_cost_per_1k_tokens=0, output_cost_per_1k_tokens=0)
    orr = _row(id=1)
    db = _Session(rows_by_model=[nv, orr])
    assert _find_route(db, "moonshotai/kimi-k3", "nvidia") is nv
    assert _find_route(db, "moonshotai/kimi-k3", "NVIDIA") is nv  # alias-normalised
    assert _find_route(db, "moonshotai/kimi-k3") is orr           # OpenRouter first
    assert _find_route(_Session(rows_by_model=[nv]), "moonshotai/kimi-k3") is nv  # any
    assert _find_route(db, "moonshotai/kimi-k3", "deepseek") is None


def test_model_to_out_labels_the_route_free_and_missing_key():
    from api.llm_marketplace import _model_to_out

    nv = _row(id=2, serving_provider="nvidia", sourcing="hosted_open",
              input_cost_per_1k_tokens=0, output_cost_per_1k_tokens=0)
    out = _model_to_out(nv, available_providers={"openrouter"})
    assert out.serving_provider == "nvidia" and out.serving_provider_label == "NVIDIA"
    assert out.route_label == "Kimi K3 · NVIDIA"
    assert out.vendor == "moonshotai" and out.provider == "moonshotai"
    assert out.is_free and out.price_tier == "free"
    assert out.key_available is False
    assert not hasattr(out, "is_installed") and not hasattr(out, "install_count")  # PRD-287 §4.3
    assert "trial" in (out.terms_note or "").lower()

    orr = _model_to_out(_row(), available_providers={"openrouter"})
    assert orr.route_label == "Kimi K3 · OpenRouter" and not orr.is_free
    assert orr.price_tier == "mid" and orr.key_available is True


# --------------------------------------------------------------------------- #
# S1.2 — NVIDIA catalogue sync
# --------------------------------------------------------------------------- #


def _cache_row(model_id="moonshotai/kimi-k3", **kw):
    base = dict(
        model_id=model_id, provider=model_id.split("/")[0], display_name="Kimi K3", description="Moonshot's K3",
        context_length=1048576, max_completion_tokens=32768, prompt_cost=0.000003, completion_cost=0.000015,
        supports_tools=True, supports_vision=False, supports_streaming=True, category="premium",
        tags=["function-calling"], status="active",
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_nvidia_values_borrow_metadata_and_price_zero():
    from core.services.provider_catalog_sync import ProviderCatalogSync

    sync = ProviderCatalogSync(_Session(cache_rows=[_cache_row()]))
    values = sync._values_for_nvidia("moonshotai/kimi-k3", sync._borrow("moonshotai/kimi-k3"))
    assert values["display_name"] == "Kimi K3" and values["context_window"] == 1048576
    assert values["supports_functions"] is True
    assert values["input_cost_per_1k_tokens"] == 0.0 and values["output_cost_per_1k_tokens"] == 0.0
    assert values["sourcing"] == "hosted_open" and values["provider"] == "moonshotai"
    assert {"free", "nvidia", "function-calling"} <= set(values["tags"])
    assert values["external_id"] == "moonshotai/kimi-k3"


def test_nvidia_borrow_is_alias_aware_and_falls_back_to_defaults():
    from core.services.provider_catalog_sync import ProviderCatalogSync

    sync = ProviderCatalogSync(_Session(cache_rows=[_cache_row("deepseek/deepseek-v4-pro-0813", display_name="DeepSeek V4 Pro")]))
    borrowed = sync._borrow("deepseek-ai/deepseek-v4-pro-0813")  # NVIDIA vendor slug differs
    assert borrowed is not None and borrowed.display_name == "DeepSeek V4 Pro"

    values = sync._values_for_nvidia("nvidia/nemotron-3-super-120b-a12b", None)
    assert values["display_name"] == "Nemotron 3 Super 120b A12b"
    assert values["context_window"] == 0 and values["category"] == "free"
    assert values["input_cost_per_1k_tokens"] == 0.0 and values["sourcing"] == "hosted_open"


def test_non_chat_ids_are_skipped():
    from core.services.provider_catalog_sync import _NON_CHAT_ID

    for skipped in ("nvidia/nemotron-3-embed-1b", "nvidia/nemotron-4-340b-reward", "nvidia/nemotron-parse",
                    "nvidia/llama-3.1-nemotron-safety-guard-8b-v3", "google/deplot", "adept/fuyu-8b",
                    "nvidia/ai-synthetic-video-detector", "nvidia/nvclip", "nvidia/ising-calibration-1.5-31b"):
        assert _NON_CHAT_ID.search(skipped), skipped
    for kept in ("moonshotai/kimi-k3", "deepseek-ai/deepseek-v4-pro-0813", "openai/gpt-oss-20b",
                 "nvidia/nemotron-3-ultra-550b-a55b", "meta/llama-3.2-11b-vision-instruct", "nvidia/vila"):
        assert not _NON_CHAT_ID.search(kept), kept


def test_fetch_nvidia_ids_uses_the_registry_base_url(monkeypatch):
    from core.services import provider_catalog_sync as pcs

    seen = {}

    class _Resp:
        def raise_for_status(self):
            pass
        def json(self):
            return {"data": [{"id": "moonshotai/kimi-k3"}, {"id": "nvidia/nemotron-3-embed-1b"}, {"id": "moonshotai/kimi-k3"}]}

    class _Client:
        def __init__(self, timeout=None):
            seen["timeout"] = timeout
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def get(self, url, headers=None):
            seen["url"] = url
            seen["headers"] = headers
            return _Resp()

    monkeypatch.setattr(pcs.httpx, "Client", _Client)
    ids = pcs.ProviderCatalogSync._fetch_nvidia_ids(None)
    assert seen["url"] == "https://integrate.api.nvidia.com/v1/models" and seen["headers"] == {}
    assert ids == ["moonshotai/kimi-k3", "nvidia/nemotron-3-embed-1b"]  # de-duplicated, sorted
    pcs.ProviderCatalogSync._fetch_nvidia_ids("nvapi-x")
    assert seen["headers"] == {"Authorization": "Bearer nvapi-x"}


def test_sync_nvidia_upserts_routes_and_records_a_job(monkeypatch):
    from core.services import provider_catalog_sync as pcs

    db = _Session(cache_rows=[_cache_row()])
    sync = pcs.ProviderCatalogSync(db)
    monkeypatch.setattr(pcs.ProviderCatalogSync, "_fetch_nvidia_ids", staticmethod(
        lambda api_key=None: ["moonshotai/kimi-k3", "nvidia/nemotron-3-embed-1b", "openai/gpt-oss-20b"]))
    upserts = []
    monkeypatch.setattr(sync, "_upsert_route", lambda sp, mid, values: upserts.append((sp, mid, values)))

    stale = _row(id=9, serving_provider="nvidia", model_id="nvidia/gone-model", status="active")
    kept_row = _row(id=8, serving_provider="nvidia", model_id="moonshotai/kimi-k3", status="active")
    db.rows = [stale, kept_row]
    result = sync.sync_nvidia()
    assert result["status"] == "completed"
    assert result["models_synced"] == 2 and result["skipped_non_chat"] == 1 and result["borrowed_metadata"] == 1
    assert result["deprecated"] == 1 and stale.status == "deprecated" and kept_row.status == "active"
    assert [(sp, mid) for sp, mid, _ in upserts] == [("nvidia", "moonshotai/kimi-k3"), ("nvidia", "openai/gpt-oss-20b")]
    job = db.added[0]
    assert job.job_type == "nvidia_sync" and job.status == "completed" and job.models_synced == 2
    assert job.job_metadata["skipped_non_chat"] == 1


def test_sync_dispatch_refuses_unsyncable_providers():
    from core.services.provider_catalog_sync import ProviderCatalogSync, SYNCABLE_PROVIDERS

    # #829 added Anthropic; PRD-287 Wave 2 the four lists read with a key and Bedrock's own list.
    assert SYNCABLE_PROVIDERS == ("openrouter", "nvidia", "anthropic", "openai", "google", "deepseek", "grok",
                                  "bedrock")
    with pytest.raises(ValueError):
        ProviderCatalogSync(_Session()).sync("cohere")


def test_upsert_route_targets_the_route_constraint():
    from core.services.provider_catalog_sync import ProviderCatalogSync

    db = _Session()
    ProviderCatalogSync(db)._upsert_route("nvidia", "moonshotai/kimi-k3", {
        "provider": "moonshotai", "display_name": "Kimi K3", "context_window": 1, "max_output_tokens": 1,
        "input_cost_per_1k_tokens": 0.0, "output_cost_per_1k_tokens": 0.0, "status": "active",
        "sourcing": "hosted_open", "tags": [], "capabilities": {}, "recommended_for": [],
    })
    stmt = db.executed[0]
    compiled = str(stmt.compile(compile_kwargs={"literal_binds": False}))
    assert "ON CONFLICT ON CONSTRAINT uq_llm_models_provider_model DO UPDATE" in compiled
    assert "install_count" in compiled and "serving_provider" in compiled


# --------------------------------------------------------------------------- #
# S1.5/S2.1 — governance and pricing judge the tagged route
# --------------------------------------------------------------------------- #


def test_check_model_for_agent_judges_only_the_tagged_route(monkeypatch):
    from core.llm import model_policy

    quarantined_nv = SimpleNamespace(approval_status="quarantined", approved_roles=None,
                                     serving_provider="nvidia", model_id="moonshotai/kimi-k3", workspace_id="ws")
    approved_or = SimpleNamespace(approval_status="approved", approved_roles=None,
                                  serving_provider="openrouter", model_id="moonshotai/kimi-k3", workspace_id="ws")
    db = _Session(rows_by_model=[quarantined_nv, approved_or])
    monkeypatch.setattr(model_policy, "check_orchestrator_model", lambda m: (True, "ok"))

    allowed, reason = model_policy.check_model_for_agent(db, "ws", "moonshotai/kimi-k3", orchestrator_seat=False, provider="nvidia")
    assert not allowed and "quarantined" in reason
    allowed, _ = model_policy.check_model_for_agent(db, "ws", "moonshotai/kimi-k3", orchestrator_seat=False, provider="openrouter")
    assert allowed


def test_usage_tracker_prices_the_route_that_served_the_call(monkeypatch):
    from core.llm.usage_tracker import UsageTracker

    nv = _row(id=2, serving_provider="nvidia", input_cost_per_1k_tokens=0, output_cost_per_1k_tokens=0, sourcing="hosted_open")
    orr = _row(id=1)
    captured = []

    class _S(_Session):
        def add(self, obj):
            captured.append(obj)

    monkeypatch.setitem(sys.modules, "core.database.database",
                        types.SimpleNamespace(SessionLocal=lambda: _S(rows_by_model=[nv, orr])))
    UsageTracker.track(workspace_id=uuid4(), model_id="moonshotai/kimi-k3", provider="nvidia",
                       input_tokens=1000, output_tokens=1000)
    UsageTracker.track(workspace_id=uuid4(), model_id="moonshotai/kimi-k3", provider="openrouter",
                       input_tokens=1000, output_tokens=1000)
    assert captured[0].provider == "nvidia" and captured[0].total_cost == 0.0 and captured[0].tier == "hosted_open"
    assert captured[1].provider == "openrouter" and captured[1].total_cost == pytest.approx(0.018)


def test_route_manifest_lists_the_catalog_and_sync_endpoints():
    manifest = json.loads((Path(__file__).resolve().parents[1] / "reports" / "route-manifest.json").read_text())
    routes = manifest["routes"]
    for entry in (
        {"method": "GET", "path": "/api/marketplace/llm/catalog"},
        {"method": "GET", "path": "/api/marketplace/llm/sync/status"},
        {"method": "POST", "path": "/api/marketplace/llm/sync/{provider}"},
    ):
        assert entry in routes, entry
    assert manifest["route_count"] == len(routes)


def test_audit_cost_estimate_is_zero_on_a_free_route():
    from core.llm.clients.base import LLMConfig, LLMProvider
    from core.llm.manager import LLMManager

    free = LLMManager.__new__(LLMManager)
    free.config = LLMConfig(provider=LLMProvider.NVIDIA, model="moonshotai/kimi-k3", api_key="k")
    assert free._estimate_cost(30000, 100) == 0.0

    paid = LLMManager.__new__(LLMManager)
    paid.config = LLMConfig(provider=LLMProvider.OPENROUTER, model="moonshotai/kimi-k3", api_key="k")
    assert paid._estimate_cost(30000, 100) > 0.0

