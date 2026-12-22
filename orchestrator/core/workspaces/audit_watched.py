"""PRD-313 §4.1: the tables whose changes leave an audit row, and what a row may say about each.

``audit_capture`` reads this list. Tables are named rather than imported, so the list costs nothing to
load. A column that is in none of a table's sets is recorded by name only, so a new one is safe before
anyone has thought about it. Never put a secret, a prompt, a message or a document's text in ``values``:
``sizes`` says how long it is, and that is all a row may say.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import FrozenSet, Mapping, Optional

STAMPS = frozenset({"id", "workspace_id", "created_at", "updated_at"})


@dataclass(frozen=True)
class Watched:
    """One table. ``kind`` is the row's resource type and the first half of its action."""

    kind: str
    name: Optional[str] = "name"
    # Columns, or ``column.key`` inside a JSON one, whose values a row may hold.
    values: FrozenSet[str] = field(default_factory=frozenset)
    # Columns of text or lists whose length a row may hold, never their content.
    sizes: FrozenSet[str] = field(default_factory=frozenset)
    # JSON columns whose changed top-level keys are worth naming. The keys must be ours, not a user's.
    keyed: FrozenSet[str] = field(default_factory=frozenset)
    # Columns only the system writes. A change to nothing else leaves no row.
    quiet: FrozenSet[str] = field(default_factory=frozenset)
    # Many-to-many relationships whose members' names are recorded as they come and go.
    links: FrozenSet[str] = field(default_factory=frozenset)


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
        links=frozenset({"skills"}),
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
})


__all__ = ["STAMPS", "WATCHED", "Watched"]
