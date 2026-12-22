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
        values=frozenset({"app_name", "status", "sync_enabled"}),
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
})


__all__ = ["STAMPS", "Ref", "WATCHED", "Watched"]
