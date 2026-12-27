"""PRD-313 §4.1: the tables whose changes leave an audit row, and what a row may say about each.

``audit_capture`` reads this list. Tables are named rather than imported, so the list costs nothing to
load. A column that is in none of a table's sets is recorded by name only, so a new one is safe before
anyone has thought about it. Never put a secret, a prompt, a message or a document's text in ``values``:
``sizes`` says how long it is, and that is all a row may say.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import FrozenSet, Mapping, Optional, Tuple

STAMPS = frozenset({"id", "workspace_id", "created_at", "updated_at"})


@dataclass(frozen=True)
class Ref:
    """The row of ``table`` whose id a watched row holds in ``column``; ``name`` is what it is called there."""

    table: str
    column: str
    name: str = "name"


@dataclass(frozen=True)
class Watched:
    """One table. ``kind`` is the row's resource type and the first half of its action.

    With a ``part`` the table joins something to its owner, and its rows are recorded as the owner's: an
    app given to an agent is ``agent:app_added`` on that agent, so its whole history is in one place."""

    kind: str
    name: Optional[str] = "name"
    key: Tuple[str, ...] = ("id",)
    part: Optional[str] = None
    # The row this one belongs to. It says which workspace, when this table does not.
    owner: Optional[Ref] = None
    # What this row switches on or hands over, when its name is in another table.
    item: Optional[Ref] = None
    # Columns, or ``column.key`` inside a JSON one, whose values a row may hold.
    values: FrozenSet[str] = field(default_factory=frozenset)
    # Columns of text or lists whose length a row may hold, never their content.
    sizes: FrozenSet[str] = field(default_factory=frozenset)
    # JSON columns whose changed top-level keys are worth naming. The keys must be ours, not a user's.
    keyed: FrozenSet[str] = field(default_factory=frozenset)
    # Columns only the system writes. A change to nothing else leaves no row.
    quiet: FrozenSet[str] = field(default_factory=frozenset)
    # Columns that work moves along: a task's status, a workspace's settings. What a person, a key or an agent
    # does to them is recorded. What the system does by itself is not: it would fill the log with steps.
    progress: FrozenSet[str] = field(default_factory=frozenset)
    # The column that says which workspace. A table's own row can be the workspace.
    workspace: str = "workspace_id"
    # Many-to-many relationships, each with the watched table that joins it.
    links: Mapping[str, str] = field(default_factory=dict)


WATCHED: Mapping[str, Watched] = MappingProxyType({
    "agents": Watched(
        "agent",
        values=frozenset({
            "name", "status", "agent_type", "job_title", "team", "team_lead_enabled", "reports_to_id", "persona_id",
            "use_custom_persona", "voice_profile_id", "is_shared", "required_role", "owner_type", "cloned_from_id",
            "tags", "model_config.model_id", "model_config.provider", "model_config.temperature",
            "model_config.max_tokens", "configuration.thinking_level",
        }),
        sizes=frozenset({"description", "custom_persona_prompt", "responsibilities"}),
        keyed=frozenset({"configuration", "model_config"}),
        quiet=frozenset({
            "performance_metrics", "model_usage_stats", "semantic_embedding", "semantic_text_hash", "quality_score",
            "emergence_score", "performance", "reliability", "readiness", "coherence", "efficiency", "eci", "validity",
            "discriminatory_power", "install_count",
        }),
        links=MappingProxyType({"skills": "agent_skills"}),
    ),
    "agent_blueprints": Watched(
        "blueprint", values=frozenset({"name", "is_default"}), sizes=frozenset({"description"}),
        keyed=frozenset({"rules"}),
    ),
    "personas": Watched(
        "persona", values=frozenset({"name", "category", "is_active", "scope", "source", "suggested_temperature"}),
        sizes=frozenset({"description", "system_prompt"}),
    ),
    "workflow_recipes": Watched(
        "playbook",
        values=frozenset({
            "name", "owner_type", "is_public", "is_approved", "tags", "cloned_from_id", "schedule_config.type",
            "schedule_config.enabled", "schedule_config.cron_expression", "schedule_config.timezone",
        }),
        sizes=frozenset({"description", "steps", "inputs", "outputs"}),
        keyed=frozenset({"execution_config", "schedule_config"}),
        quiet=frozenset({
            "quality_score", "learning_data", "use_count", "success_rate", "popularity", "average_rating",
            "install_count", "last_used_at", "lock_version", "changelog",
        }),
    ),
    # A change to a skill's files alone shows as its content_hash.
    "skills": Watched(
        "skill",
        values=frozenset({"name", "skill_type", "category", "is_active", "tags", "skill_version", "skill_source",
                          "package_slug"}),
        sizes=frozenset({"description", "prompt_template", "implementation", "tools_schema"}),
        quiet=frozenset({"performance_data", "lock_version", "last_sync_at", "filesystem_path"}),
    ),
    "documents": Watched(
        "document", name="filename",
        values=frozenset({"filename", "file_type", "file_size", "source_type", "is_shared", "team_access", "tags"}),
        sizes=frozenset({"description"}),
        quiet=frozenset({
            "status", "chunk_count", "file_path", "processed_date", "upload_date", "last_accessed", "rag_query_count",
            "content_hash", "doc_metadata",
        }),
    ),
    "document_templates": Watched(
        "document_template", values=frozenset({"name", "format", "category", "is_active", "version"}),
        sizes=frozenset({"description", "template_content", "blocks"}), quiet=frozenset({"thumbnail_url"}),
    ),
    "database_knowledge_sources": Watched(
        "database_source",
        values=frozenset({
            "name", "dialect", "credential_id", "is_active", "max_rows_limit", "query_timeout_seconds",
            "connection_pool_size", "query_cache_ttl", "schema_cache_ttl",
        }),
        sizes=frozenset({"description"}),
        quiet=frozenset({
            "schema_metadata", "schema_version", "schema_hash", "last_introspected", "last_successful_query", "status",
            "error_message",
        }),
    ),
    "agent_skills": Watched(
        "agent", name=None, key=("agent_id", "skill_id"), part="skill", owner=Ref("agents", "agent_id"),
        item=Ref("skills", "skill_id"), quiet=frozenset({"priority"}),
    ),
    "agent_assigned_plugins": Watched(
        "agent", name=None, key=("agent_id", "plugin_id"), part="plugin", owner=Ref("agents", "agent_id"),
        item=Ref("marketplace_plugins", "plugin_id"), quiet=frozenset({"priority", "assigned_at"}),
    ),
    "agent_app_assignments": Watched(
        "agent", name="app_name", part="app", owner=Ref("agents", "agent_id"), values=frozenset({"is_active"}),
        quiet=frozenset({"priority", "assigned_at", "assigned_by"}),
    ),
    "workspace_enabled_skills": Watched(
        "workspace_skill", name=None, key=("workspace_id", "skill_id"), item=Ref("skills", "skill_id"),
        quiet=frozenset({"enabled_at", "enabled_by"}),
    ),
    "workspace_enabled_plugins": Watched(
        "workspace_plugin", name=None, key=("workspace_id", "plugin_id"), item=Ref("marketplace_plugins", "plugin_id"),
        quiet=frozenset({"enabled_at", "enabled_by"}),
    ),
    "workspace_tool_config": Watched(
        "tool_config", name="adapter_tool_name", values=frozenset({"tool_id", "enabled", "credential_id"}),
        quiet=frozenset({"cached_metadata"}),
    ),
    "widget_installations": Watched(
        "widget_installation", name=None, item=Ref("marketplace_widgets", "widget_id", "display_name"),
        values=frozenset({"uninstalled_at"}), quiet=frozenset({"last_used_at", "use_count", "installed_at"}),
    ),
    "composio_connections": Watched(
        "app_connection", name="app_name", owner=Ref("composio_entities", "entity_id"),
        values=frozenset({"app_name", "alias", "scope_tier", "inheritable", "is_default", "status", "sync_enabled"}),
        quiet=frozenset({
            "connected_at", "expires_at", "connection_metadata", "last_synced_at", "total_documents_synced",
            "last_successful_sync",
        }),
    ),
    "cloud_sync_config": Watched(
        "cloud_sync", name=None, owner=Ref("composio_connections", "connection_id", name="app_name"),
        values=frozenset({"sync_enabled", "sync_frequency_minutes", "default_team_access"}),
        quiet=frozenset({"last_sync_at"}),
    ),
    "trigger_subscriptions": Watched(
        "app_trigger", name="trigger_name", owner=Ref("composio_entities", "entity_id"),
        values=frozenset({"trigger_name", "is_active", "agent_id", "workflow_id"}),
    ),
    # The secret columns of the next four are in no set: a row says that one changed, and nothing of it.
    "credentials": Watched(
        "credential",
        values=frozenset({
            "name", "credential_type_id", "source_kind", "environment", "is_active", "expires_at", "tags",
        }),
        sizes=frozenset({"description"}), quiet=frozenset({"last_tested", "test_status", "test_message"}),
    ),
    "channel_connections": Watched(
        "channel", name="platform", values=frozenset({"platform", "status", "mode", "default_agent_id"}),
        quiet=frozenset({
            "webhook_url", "last_verified", "last_error", "metadata", "message_count", "last_activity_at",
            "last_test_at", "last_test_ok", "set_at", "set_by",
        }),
    ),
    "sdk_api_keys": Watched(
        "api_key",
        values=frozenset({
            "name", "key_prefix", "key_type", "permissions", "rate_limit_requests", "rate_limit_tokens",
            "default_agent_id", "team", "module_id", "allowed_domains", "is_active", "expires_at",
        }),
        quiet=frozenset({"last_used_at", "service_user_id"}),
    ),
    "user_api_keys": Watched(
        "model_key", name="provider", values=frozenset({"provider", "is_active"}),
        quiet=frozenset({
            "last_used_at", "usage_count", "key_fingerprint", "check_status", "checked_at", "check_message",
            "check_tried_at", "set_at", "set_by",
        }),
    ),
    "cli_hosts": Watched(
        "cli_host", values=frozenset({"name", "status", "paired_at", "revoked_at"}),
        quiet=frozenset({"last_seen_at", "capabilities"}),  # the host reports both of itself
    ),
    # --- the workspace itself, and the work in it ---
    # Its deletion is not here: the closing receipt says it (§4.7).
    "workspaces": Watched(
        "workspace", workspace="id", values=frozenset({"name", "slug", "plan", "is_active", "paused_at"}),
        sizes=frozenset({"paused_reason"}), keyed=frozenset({"settings", "plan_limits"}),
        quiet=frozenset({"onboarding", "clerk_org_id", "is_personal"}), progress=frozenset({"settings"}),
    ),
    "teams": Watched("team", values=frozenset({"name"}), quiet=frozenset({"normalized_name"})),
    "routing_rules": Watched(
        "routing_rule", name=None,
        values=frozenset({"source_channel", "target_agent_id", "target_workflow_id", "priority", "is_active"}),
        sizes=frozenset({"intent_keywords"}),
    ),
    "watches": Watched(
        "watch", name="title",
        values=frozenset({
            "title", "watch_type", "target_type", "target_id", "status", "owner_agent_id", "policy", "deadline_at",
            "check_interval_seconds", "allowed_actions", "action_budget",
        }),
        sizes=frozenset({"description", "success_criteria", "failure_criteria"}),
        quiet=frozenset({
            "last_checked_at", "next_check_at", "actions_taken", "final_score", "final_verdict", "lineage",
            "closed_at", "version_id",
        }),
        progress=frozenset({"status"}),
    ),
    "board_tasks": Watched(
        "task", name="title",
        values=frozenset({
            "title", "status", "priority", "review_mode", "assigned_agent_id", "owner_user_id", "reviewer_user_id",
            "source_type", "parent_task_id", "sla_deadline",
        }),
        sizes=frozenset({"description", "raw_prompt", "review_feedback", "blocked_reason", "attachment_ids", "tags"}),
        quiet=frozenset({
            "lock_version", "result", "error_message", "started_at", "completed_at", "blocked_at", "runtime_ref",
            "lease_until", "attempts", "sla_breach_notified", "workspace_seq", "orchestration_run_id",
            "orchestration_task_id",
        }),
        progress=frozenset({"status", "blocked_reason", "planning_data", "review_feedback"}),
    ),
    "orchestration_runs": Watched(
        "mission", name=None,
        values=frozenset({"state", "assigned_coordinator_id", "deadline", "token_budget_estimate", "stop_reason"}),
        sizes=frozenset({"goal"}), keyed=frozenset({"config", "budget_config"}),
        quiet=frozenset({
            "state_type", "output_summary", "tokens_used", "replan_count", "stop_detail", "budget_spent",
            "completion_evidence", "started_at", "completed_at", "version_id",
        }),
        progress=frozenset({"state", "stop_reason", "plan", "risks", "config", "token_budget_estimate"}),
    ),
    "blog_posts": Watched(
        "blog_post", name="title",
        values=frozenset({"title", "slug", "status", "category", "tags", "scheduled_for", "author_agent_id"}),
        sizes=frozenset({"content", "excerpt"}),
        quiet=frozenset({"view_count", "reading_time_minutes", "published_at"}),
    ),
    "social_campaigns": Watched(
        "social_plan", values=frozenset({
            "name", "kind", "status", "approval_mode", "starts_on", "ends_on", "timezone", "late_policy",
        }),
        sizes=frozenset({"goal", "audience", "sources", "slot_overrides"}), keyed=frozenset({"cadence", "make"}),
        quiet=frozenset({"approved_hash_set", "approved_by", "approved_at"}),
        progress=frozenset({"status", "research"}),
    ),
    "social_posts": Watched(
        "social_post", name="title",
        values=frozenset({
            "title", "status", "format", "campaign_id", "scheduled_for", "timezone", "override_unsourced",
        }),
        sizes=frozenset({"brief"}),
        quiet=frozenset({"content_hash", "review_log", "length_seconds", "preview", "approved_hash", "approved_at"}),
        progress=frozenset({"status", "media", "voice", "footage", "music", "copy", "variables", "look"}),
    ),
    "social_topics": Watched(
        "social_topic", name="title", values=frozenset({"title", "origin", "pinned_on"}), sizes=frozenset({"angle"}),
        quiet=frozenset({"used_post_id", "used_at"}),
    ),
    "social_voice_examples": Watched("social_voice_example", name=None, values=frozenset({"post_id"})),
    "sites": Watched(
        "site", name="display_name", values=frozenset({"display_name", "type", "status"}),
        keyed=frozenset({"settings"}), progress=frozenset({"settings", "capabilities"}),
    ),
    "telemetry_datasources": Watched(
        "telemetry_source",
        values=frozenset({"name", "engine", "auth_mode", "credential_id", "is_enabled", "allow_agent_read",
                          "min_interval_seconds"}),
    ),
    # --- knowledge ---
    "memory_profiles": Watched(
        "memory_profile", values=frozenset({"name", "slug"}),
        sizes=frozenset({"description", "focus", "keep", "skip", "examples"}),
    ),
    "end_users": Watched(  # its id is the site's own name for a visitor, so it is not kept
        "end_user", name=None, values=frozenset({"retention_days", "consent_recorded_at"}),
        quiet=frozenset({"erasing_at"}),
    ),
    "semantic_metrics": Watched(
        "database_metric", owner=Ref("database_knowledge_sources", "source_id"),
        values=frozenset({"name", "aggregation", "is_certified"}), sizes=frozenset({"sql_expression", "description"}),
        quiet=frozenset({"usage_count", "last_used"}),
    ),
    "semantic_dimensions": Watched(
        "database_dimension", owner=Ref("database_knowledge_sources", "source_id"),
        values=frozenset({"name", "type"}), sizes=frozenset({"sql_expression", "description"}),
        quiet=frozenset({"cached_values", "total_unique_values"}),
    ),
    "nl2sql_training_examples": Watched(
        "database_example", name=None, values=frozenset({"database_source_id", "is_verified", "verification_source"}),
        sizes=frozenset({"question", "sql"}),
        quiet=frozenset({"usage_count", "last_used_at", "embedding", "embedding_id"}),
    ),
    # --- modules, models, looks and what else the workspace has switched on ---
    "workspace_modules": Watched(
        "module", name="module_id", key=("module_id", "workspace_id"), values=frozenset({"module_id", "is_on"}),
        quiet=frozenset({"records_exported_at", "records_export_started_at", "switched_on_at", "switched_off_at"}),
    ),
    "page_documents": Watched(
        "page_version", name="page_id", values=frozenset({"owner_kind", "owner_id", "page_id", "status"}),
        sizes=frozenset({"note"}), quiet=frozenset({"default_digest", "decided_at"}),
    ),
    "workspace_room_kind_crews": Watched(
        "room_crew", name="room_kind", values=frozenset({"room_kind", "agent_ids", "include_auto"}),
        quiet=frozenset({"suggested_agents", "suggested_auto"}),
    ),
    "workspace_models": Watched(
        "workspace_model", name=None, item=Ref("llm_models", "model_id", name="model_id"),
        values=frozenset({"is_active", "source", "approval_status", "approved_roles"}),
        quiet=frozenset({"installed_at"}),
    ),
    "theme_installations": Watched(
        "theme", name="theme_id", values=frozenset({"theme_id", "pinned_version", "is_default", "uninstalled_at"}),
        quiet=frozenset({"installed_at", "pending_package_id"}),
    ),
    "theme_workspace_settings": Watched(
        "theme_settings", name=None, key=("workspace_id",),
        values=frozenset({"private_uploads", "members_may_choose", "install_role"}),
    ),
    "voice_profiles": Watched("voice", values=frozenset({"name", "provider", "is_default"})),
    "business_profiles": Watched(
        "business_profile", name="domain", values=frozenset({"domain", "archetype"}),
        sizes=frozenset({"voice_notes", "sectors", "brands", "standards", "goals"}),
        quiet=frozenset({"raw_map_urls", "selected_urls", "quality_findings", "draft_plan", "status"}),
        progress=frozenset({
            "archetype", "company_name", "sectors", "brands", "standards", "voice_notes", "goals",
        }),
    ),
    "workflows": Watched(
        "workflow", values=frozenset({"name", "status", "is_shared", "priority"}),
        sizes=frozenset({"description", "goal", "context"}),
        quiet=frozenset({"last_execution", "success_rate", "complexity_score"}), progress=frozenset({"status"}),
    ),
    "patterns": Watched(
        "pattern", values=frozenset({"name", "pattern_type", "is_active"}), sizes=frozenset({"description"}),
        quiet=frozenset({"usage_count", "effectiveness_score"}),
    ),
    "agent_app_features": Watched(
        "agent", part="app_action", owner=Ref("agents", "agent_id"), name="action_name",
        values=frozenset({"app_name", "action_name", "enabled"}), quiet=frozenset({"usage_count", "last_used_at"}),
    ),
    "sandbox_git_grants": Watched(
        "git_access", name="repo",
        values=frozenset({"repo", "allowed_branch_prefix", "allow_write", "allow_delete", "credential_id",
                          "expires_at", "revoked_at"}),
    ),
    # --- written only by SQL, with no model of their own (NO_MODEL) ---
    "agent_scheduled_tasks": Watched(  # its description is the instruction the agent is given
        "scheduled_task", name=None,
        values=frozenset({"task_type", "schedule", "status", "target_agent_id", "deliver_as", "max_runs"}),
        sizes=frozenset({"description"}),
        quiet=frozenset({"run_count", "last_run_at", "next_run_at", "last_error"}), progress=frozenset({"status"}),
    ),
    "codegraph_projects": Watched(
        "code_project", values=frozenset({"name", "source_type", "branch", "auto_reindex"}),
        quiet=frozenset({
            "status", "total_files", "total_symbols", "total_relationships", "language", "last_indexed",
            "index_duration_seconds",
        }),
    ),
    "agent_reports": Watched(
        "report", name="title",
        values=frozenset({"title", "report_type", "status", "grade", "agent_id", "file_type", "deleted_at"}),
        sizes=frozenset({"summary", "grade_notes"}),
        quiet=frozenset({"graded_by", "graded_at", "acknowledged_by", "file_size_bytes", "metrics"}),
    ),
    "deliverables": Watched(
        "output", name="title",
        values=frozenset({"title", "artifact_type", "source_type", "status", "agent_id", "file_type", "deleted_at"}),
        sizes=frozenset({"summary"}),
        quiet=frozenset({"file_size_bytes", "preview_url", "preview_type", "source_id", "agent_name", "extra"}),
    ),
    # --- what the whole install shares ---
    "skill_sources": Watched(
        "skill_source", name="source_name", values=frozenset({"source_name", "source_type", "git_branch", "status"}),
        quiet=frozenset({
            "last_sync_at", "last_sync_status", "last_sync_error", "local_cache_path", "skills_discovered",
        }),
    ),
    "marketplace_plugins": Watched(
        "plugin", values=frozenset({"slug", "name", "version", "approval_status", "security_status", "is_active",
                                    "is_featured", "source_type"}),
        sizes=frozenset({"rejection_reason"}),
        quiet=frozenset({"enable_count", "materialized_skill_ids", "token_estimate"}),
    ),
    "marketplace_widgets": Watched(
        "widget_listing", values=frozenset({"name", "version", "status", "permissions"}),
        quiet=frozenset({"install_count", "rating_average", "rating_count", "published_at"}),
    ),
    "theme_packages": Watched(
        "theme_package", name="theme_id", values=frozenset({"theme_id", "version", "status", "reviewed", "source"}),
        quiet=frozenset({"scan_report", "scan_verdict"}),
    ),
    "theme_review_events": Watched("theme_review", name="event", values=frozenset({"event", "package_id"})),
    "theme_revocations": Watched(
        "theme_revocation", name="theme_id", values=frozenset({"theme_id", "version_range", "level", "lifted_at"}),
        sizes=frozenset({"reason"}),
    ),
    "rag_configurations": Watched(
        "search_settings",
        values=frozenset({"name", "embedding_model", "chunk_size", "chunk_overlap", "retrieval_strategy", "top_k",
                          "similarity_threshold", "is_active"}),
    ),
    "context_policies": Watched(
        "context_policy", name="policy_id", values=frozenset({"policy_id", "domain", "max_total_chars", "version"}),
        sizes=frozenset({"slots"}),
    ),
    "system_configurations": Watched(
        "system_config", name="config_key", values=frozenset({"config_key", "is_active"}),
    ),
    "system_prompt_test_cases": Watched(
        "system_prompt_test", values=frozenset({"name", "deleted_at"}), sizes=frozenset({"expectation"}),
    ),
    "system_prompt_versions": Watched(
        "system_prompt", name=None, item=Ref("system_prompts", "prompt_id", name="slug"),
        values=frozenset({"version_number", "status"}), sizes=frozenset({"content", "change_note", "aim"}),
    ),
    "workspace_prompt_versions": Watched(  # PRD-307: an agent's persona or a Playbook step's prompt; what, not its words
        "prompt_version", name="target_id",
        values=frozenset({"target_kind", "target_id", "version_number", "status", "action", "reason", "from_version",
                          "without_test"}),
        sizes=frozenset({"content", "change_note"}),
    ),
    "workspace_prompt_test_cases": Watched(
        "prompt_test", values=frozenset({"name", "target_kind", "target_id"}), sizes=frozenset({"expectation"}),
    ),
})
# PRD-307 §4.3: the columns whose change may change the words of an agent's persona or of a Playbook's step.
WORDS: Mapping[str, FrozenSet[str]] = MappingProxyType({
    "agents": frozenset({"persona_id", "custom_persona_prompt", "use_custom_persona"}),
    "personas": frozenset({"system_prompt"}),
    "workflow_recipes": frozenset({"steps"}),
})
NO_MODEL = frozenset({"agent_reports", "agent_scheduled_tasks", "codegraph_projects", "deliverables"})


__all__ = ["NO_MODEL", "STAMPS", "Ref", "WATCHED", "WORDS", "Watched"]
