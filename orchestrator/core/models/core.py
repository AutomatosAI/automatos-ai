"""
Database Models for Automatos AI System
=======================================

Comprehensive data models for agents, skills, workflows, documents, and system configuration.
"""

from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, Float, JSON, ForeignKey, Table, CheckConstraint, UniqueConstraint, Index, text
from sqlalchemy import event
from sqlalchemy.dialects.postgresql import ARRAY as PG_ARRAY, JSONB, UUID
# Base moved to core/database/base.py to avoid circular imports
from core.database.base import Base
# PRD-251 S1.2: the social template formats live with their contract, which is pure.
from core.social_templates import SOCIAL_TEMPLATE_FORMATS
from core.playbook_schedule import schedule_problem  # F271: so do a playbook schedule's types.
from core.thinking_level import AgentConfiguration  # an agent's thinking level is checked where it enters
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from datetime import datetime
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
from enum import Enum
from uuid import uuid4
# F292: a playbook's steps say their order on every read.
from core.playbook_steps import steps_in_order
from core.playbook_review_gate import review_gate_problem
from core.models.blog_post_review import BlogPostReviewColumns
from core.models.end_users import END_USER_ID_MAX
from core.models.user_identities import UserSystemRoleColumns
from core.models.rooms import RoomChatColumns, RoomMessageColumns, room_chat_table_args, room_message_table_args
from core.models.model_catalog_columns import LLMModelFactsColumns, LLMModelSuggestedColumns, UserApiKeyCheckColumns, one_suggested_per_provider

# Association tables for many-to-many relationships
# PRD-191 S1/S4: one link per (agent, skill) — enforced, not implied — and a
# real per-attachment priority (the uncapped-primary slot is a decision, F054).
agent_skills = Table('agent_skills', Base.metadata,
    Column('agent_id', Integer, ForeignKey('agents.id')),
    Column('skill_id', Integer, ForeignKey('skills.id')),
    Column('priority', Integer, nullable=False, server_default='0'),
    UniqueConstraint('agent_id', 'skill_id', name='uq_agent_skills_agent_id_skill_id'),
)

workflow_agents = Table('workflow_agents', Base.metadata,
    Column('workflow_id', Integer, ForeignKey('workflows.id')),
    Column('agent_id', Integer, ForeignKey('agents.id'))
)

# ===================================================================
# LLM MODEL REGISTRY (PRD-15: Multi-Model Configuration)
# ===================================================================

class LLMModel(LLMModelFactsColumns, LLMModelSuggestedColumns, Base):  # PRD-287: facts (US-104), suggested (US-205)
    """
    Registry of available LLM models from different providers.
    Stores model metadata, capabilities, costs, and recommended use cases.
    """
    __tablename__ = 'llm_models'
    __table_args__ = (
        # PRD-236 W1: one row per ROUTE ("moonshotai/kimi-k3" on OpenRouter and on NVIDIA). PRD-285 W4 (§5.12):
        # and per workspace; NULLS NOT DISTINCT keeps two install rows (no workspace) of one name a clash.
        UniqueConstraint('serving_provider', 'model_id', 'workspace_id', name='uq_llm_models_provider_model', postgresql_nulls_not_distinct=True),
        one_suggested_per_provider(),  # PRD-287 R12: at most one suggested model for each serving provider
    )

    id = Column(Integer, primary_key=True)
    # The VENDOR of the model ('openai', 'moonshotai', 'deepseek-ai'…) — for
    # direct rows it coincides with the serving provider.
    provider = Column(String(50), nullable=False, index=True)
    # PRD-236 W1: the registry slug of the API that serves this row
    # ('openrouter', 'nvidia', 'openai'…). Installs and routing key on it.
    serving_provider = Column(String(50), nullable=False, index=True, server_default='openrouter', default='openrouter')
    model_id = Column(String(255), nullable=False, index=True)  # vendor-prefixed for hosted routes
    display_name = Column(String(255), nullable=False)  # Human-readable name
    model_family = Column(String(100), index=True)  # 'gpt-4', 'claude-3', 'llama-2', etc.
    
    # Capabilities
    capabilities = Column(JSON, default=dict)  # {"reasoning": "high", "coding": "excellent", ...}
    context_window = Column(Integer, nullable=False)  # Max context tokens
    max_output_tokens = Column(Integer, nullable=False)  # Max output tokens
    supports_functions = Column(Boolean, default=False)
    supports_vision = Column(Boolean, default=False)
    supports_streaming = Column(Boolean, default=True)
    
    # Cost information (in USD)
    input_cost_per_1k_tokens = Column(Float)  # Cost per 1K input tokens
    output_cost_per_1k_tokens = Column(Float)  # Cost per 1K output tokens
    
    # Metadata
    description = Column(Text)
    release_date = Column(DateTime)
    deprecation_date = Column(DateTime)
    status = Column(String(50), default='active', index=True)  # 'active', 'deprecated', 'beta'
    recommended_for = Column(JSON, default=list)  # ['code_analysis', 'creative_writing', ...]
    
    # Settings
    default_temperature = Column(Float, default=0.7)
    min_temperature = Column(Float, default=0.0)
    max_temperature = Column(Float, default=2.0)

    # PRD-54: Marketplace fields. PRD-236 W1 / PRD-223 Q1: ``tier`` became
    # ``sourcing`` — the registry kind of the serving provider
    # (direct | aggregator | hosted_open); the PRICING tier is derived from price.
    sourcing = Column(String(50), default='direct')
    tags = Column(JSON, default=list)
    category = Column(String(100))  # general, coding, creative, fast, premium
    popularity_score = Column(Integer, default=0)
    install_count = Column(Integer, default=0)
    avg_rating = Column(Float)
    is_featured = Column(Boolean, default=False)
    is_default = Column(Boolean, default=False)  # included in all workspaces
    requires_plan = Column(String(50))  # NULL (all plans), pro, enterprise
    external_id = Column(String(255))  # the serving provider's native id (PRD-236)
    pricing_updated_at = Column(DateTime)

    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    # PRD-37: Workspace isolation (nullable for system-wide models)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id'), nullable=True)

    # Relationships
    workspace_installs = relationship("WorkspaceModel", back_populates="model", cascade="all, delete-orphan")


class WorkspaceModel(Base):
    """Tracks which models a workspace has installed from the marketplace."""
    __tablename__ = 'workspace_models'

    id = Column(Integer, primary_key=True)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=False)
    model_id = Column(Integer, ForeignKey('llm_models.id', ondelete='CASCADE'), nullable=False)
    installed_at = Column(DateTime, default=func.now())
    is_active = Column(Boolean, default=True)
    source = Column(String(50), default='marketplace')  # default, marketplace, admin

    # PRD-223 W1: per-workspace model governance. approval_status quarantines a
    # model workspace-wide ('approved' | 'quarantined' | 'unreviewed');
    # approved_roles is the opt-in role grant list (see model_policy.MODEL_ROLES)
    # — empty/None means "platform policy governs", a non-empty list restricts;
    # approval_evidence records how the grant was earned
    # ({checklist_row | harness_run, approved_by, approved_at, notes}).
    approval_status = Column(String(20), nullable=False, default='unreviewed', server_default='unreviewed')
    approved_roles = Column(JSON, nullable=True)
    approval_evidence = Column(JSON, nullable=True)

    model = relationship("LLMModel", back_populates="workspace_installs")

    __table_args__ = (
        # Each workspace can install a model only once
        UniqueConstraint('workspace_id', 'model_id', name='uq_workspace_model'),
    )


class UserApiKey(UserApiKeyCheckColumns, Base):  # PRD-287 R4: the key's state
    """BYOK (Bring Your Own Key) — user-provided API keys per workspace."""
    __tablename__ = 'user_api_keys'

    id = Column(Integer, primary_key=True)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=False)
    provider = Column(String(50), nullable=False)  # openai, anthropic, google, openrouter
    encrypted_key = Column(Text, nullable=False)
    display_name = Column(String(255))
    # #873: the key's own endpoint (Azure's resource URL); NULL for providers with a fixed one
    base_url = Column(Text, nullable=True)
    # 9 Oct 2026: the Anthropic workspace (wrkspc_…) an organization-level key bills,
    # sent as anthropic-workspace-id; NULL for a key scoped to its workspace already
    provider_workspace_id = Column(String(64), nullable=True)
    # the key's fingerprint (PBKDF2, hex), set with provider_workspace_id: the client finds the workspace by it
    key_fingerprint = Column(String(64), nullable=True, index=True)
    is_active = Column(Boolean, default=True)
    last_used_at = Column(DateTime)
    usage_count = Column(Integer, default=0)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class LLMUsage(Base):
    """Per-request LLM usage tracking for analytics and billing."""
    __tablename__ = 'llm_usage'

    id = Column(Integer, primary_key=True)  # will be BIGSERIAL in migration
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id'), nullable=False, index=True)
    model_id = Column(String(255), nullable=False, index=True)
    provider = Column(String(100), nullable=False)
    tier = Column(String(50), nullable=False)  # direct, aggregator, byok

    # Request details
    agent_id = Column(Integer)
    # F049: the agent's name, stamped when the agent is deleted (agent_id has no FK
    # and would otherwise name nothing). Readers prefer the live agents.name.
    agent_name = Column(String(255), nullable=True)
    execution_id = Column(String(255))
    # PRD-265: the ask (one user turn, or one run of scheduled work) this call was
    # part of — ``execution_id`` can span many asks (chat:<conversation>) — and
    # whether the call is billable: ``customer`` (customer work, waiting for the
    # meter), ``charged`` (metered), ``overhead`` (absorbed, decision D-3). NULL
    # on calls that are not a model call someone asked for (retrieval, media).
    ask_id = Column(String(64), nullable=True)
    charge_class = Column(String(16), nullable=True)
    request_type = Column(String(50))  # chat, agent, recipe, routing, embedding
    prompt_versions = Column(JSONB, nullable=True)  # PRD-294: the stored prompts the call sent, slug -> version
    # Token usage: ``input_tokens`` is the FULL prompt (fresh + cached + written) on every provider; the cache counters break it down.
    input_tokens = Column(Integer, nullable=False)
    output_tokens = Column(Integer, nullable=False)
    total_tokens = Column(Integer, nullable=False)
    cache_read_tokens = Column(Integer, nullable=False, default=0, server_default='0')
    cache_write_tokens = Column(Integer, nullable=False, default=0, server_default='0')

    # Cost
    input_cost = Column(Float, nullable=False)
    output_cost = Column(Float, nullable=False)
    total_cost = Column(Float, nullable=False)
    is_byok = Column(Boolean, default=False)

    # Performance
    latency_ms = Column(Integer)
    status = Column(String(50))  # success, error, timeout, rate_limited; reserved: a render's held seconds (media_render_quota); pending: paid media booked before its job ended (socials media_ledger)
    error_message = Column(Text)

    created_at = Column(DateTime, default=func.now())

    # F153: the mission budget sums a run's rows by execution_id on every dispatch check.
    __table_args__ = (
        Index("idx_llm_usage_workspace_execution", "workspace_id", "execution_id"),
        # PRD-265 (migration prd265_credit_ledger builds both CONCURRENTLY, partial):
        # an ask's calls, and the calls waiting for the meter (a metered call leaves it).
        Index("ix_llm_usage_ask_id", "ask_id", postgresql_where=text("ask_id IS NOT NULL")),
        Index("ix_llm_usage_to_meter", "id", postgresql_where=text("charge_class = 'customer'")),
        Index("ix_llm_usage_execution", "execution_id", postgresql_where=text("execution_id IS NOT NULL")),  # what one run cost
        {"extend_existing": True},
    )


@event.listens_for(LLMUsage, "before_insert")
def _stamp_the_ask(_mapper, _connection, row: LLMUsage) -> None:
    """PRD-265: a usage row carries the ask and the charge class in scope when it
    is written (``LLMManager`` names the class of each model call it records).

    Every writer goes through ``UsageTracker`` (calls, embeddings, reranks, media);
    stamping here keeps them all in step without threading the fields through each.
    The best-effort writer threads run in a copy of the caller's context
    (``core.best_effort._submit``), so the caller's scope is the one read.
    """
    from core.llm.usage_context import current_usage_scope

    scope = current_usage_scope()
    if row.ask_id is None:
        row.ask_id = scope.get("ask_id")
    if row.charge_class is None:
        row.charge_class = scope.get("charge_class")

# Database Models
class Team(Base):
    """PRD-158 S1: a real (small) Teams entity per workspace.

    ``normalized_name`` is the canonical (lowercased/trimmed) form from
    ``core.team_access.normalize_team`` — unique per workspace, so 'Support' and
    'support' are one team. ``name`` keeps a human display label. Documents stay
    multi-team via ``documents.team_access``; agents are single-team via
    ``agents.team`` (schema leaves room for multi-team later).
    """
    __tablename__ = 'teams'
    __table_args__ = (
        UniqueConstraint('workspace_id', 'normalized_name', name='uq_teams_workspace_normalized'),
        Index('ix_teams_workspace', 'workspace_id'),
        {'extend_existing': True},
    )

    id = Column(Integer, primary_key=True)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=False)
    name = Column(String(100), nullable=False)
    normalized_name = Column(String(100), nullable=False)
    created_at = Column(DateTime, nullable=False, server_default=func.now())


class Agent(Base):
    __tablename__ = 'agents'
    __table_args__ = (
        UniqueConstraint('workspace_id', 'slug', name='uq_agent_workspace_slug'),
        {'extend_existing': True},
    )

    id = Column(Integer, primary_key=True)
    public_id = Column(UUID(as_uuid=True), default=uuid4, unique=True, nullable=True, index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    agent_type = Column(String(100), nullable=False)  # 'custom', 'system', 'specialized'
    status = Column(String(50), default='active')  # 'active', 'inactive', 'training'
    configuration = Column(JSON)  # Agent-specific config
    performance_metrics = Column(JSON)  # Performance data
    tags = Column(JSON, default=list)  # Lightweight capability tags
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    created_by = Column(String(255))
    
    # Ownership & Visibility (New)
    created_by_user_id = Column(Integer, ForeignKey('users.id'), nullable=True)
    is_shared = Column(Boolean, default=True)  # True = visible to workspace, False = private to creator

    # PRD-37: Workspace isolation (nullable for marketplace agents)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id'), nullable=True)

    # Marketplace fields (PRD-48: Single-table architecture)
    owner_type = Column(String(20), nullable=False, default='workspace', server_default='workspace')
    owner_id = Column(String(255), nullable=True)

    cloned_from_id = Column(Integer, ForeignKey('agents.id', ondelete='SET NULL'), nullable=True)
    original_creator_id = Column(Integer, ForeignKey('users.id'), nullable=True)

    install_count = Column(Integer, default=0, server_default='0')
    is_featured = Column(Boolean, default=False, server_default='false')
    is_approved = Column(Boolean, default=False, server_default='false')

    marketplace_category = Column(String(100), nullable=True)
    marketplace_icon = Column(String(500), nullable=True)
    version = Column(String(50), default='1.0.0', server_default='1.0.0')

    # PRD-42: Persona assignment
    persona_id = Column(UUID(as_uuid=True), ForeignKey('personas.id'), nullable=True, index=True)
    custom_persona_prompt = Column(Text, nullable=True)
    use_custom_persona = Column(Boolean, default=False, server_default='false')

    # PRD-74: Voice profile assignment
    voice_profile_id = Column(UUID(as_uuid=True), ForeignKey('voice_profiles.id'), nullable=True)

    # PRD-67: CTO Agent / System agents
    is_system_agent = Column(Boolean, default=False, server_default='false')  # Global, platform-seeded
    required_role = Column(String(50), nullable=True)  # If set, only visible to users with this system_role
    slug = Column(String(255), nullable=True)  # Stable ID for system agents (idempotent seeding); unique per workspace via uq_agent_workspace_slug

    # Mission Zero: Org structure
    team = Column(String(100), nullable=True)       # Department/team name (e.g., "Engineering", "Marketing")
    job_title = Column(String(200), nullable=True)  # Human-readable role (e.g., "Lead Developer", "SEO Analyst")
    reports_to_id = Column(Integer, ForeignKey('agents.id', ondelete='SET NULL'), nullable=True)
    responsibilities = Column(JSONB, default=list, server_default='[]', nullable=False)  # Wave 1.A: structured ownership list
    # PRD-140 Phase 1: explicit opt-in for the team-lead feedback loop.
    # An agent is "a team lead" when it has direct reports (derived); the
    # loop only runs when the operator also flips this flag.
    team_lead_enabled = Column(Boolean, default=False, server_default='false', nullable=False)

    # PRD-64: Semantic routing embedding
    semantic_embedding = Column(JSONB, nullable=True)       # 2048-float vector for cosine similarity
    semantic_text_hash = Column(String(64), nullable=True)  # SHA-256 for staleness detection

    # Evaluation fields for enhanced assessment
    quality_score = Column(Float, nullable=True)  # Quality metric
    emergence_score = Column(Float, nullable=True)  # Emergence metric
    performance = Column(Float, nullable=True)  # Performance score
    reliability = Column(Float, nullable=True)  # Reliability metric
    readiness = Column(Float, nullable=True)  # Interaction readiness score
    coherence = Column(Float, nullable=True)  # Coherence metric
    efficiency = Column(Float, nullable=True)  # Efficiency metric
    eci = Column(Float, nullable=True)  # Emergent capability index
    validity = Column(Float, nullable=True)  # Validity score
    discriminatory_power = Column(Float, nullable=True)  # Discriminatory power
    
    # PRD-15: Multi-Model Configuration
    # NOTE: No Python-side default. Agents must get model_config explicitly from their
    # creator (wizard, AgentFactory, seed_auto_agent) or resolve at runtime via
    # _get_default_llm_config_from_settings(). A sticky default here silently shackled
    # agents to gpt-4 (8K ctx). See drop_agents_model_config_default alembic migration.
    model_config = Column(JSON, nullable=True)  # Model configuration for this agent
    
    model_usage_stats = Column(JSON, default=lambda: {
        "total_tokens": 0,
        "total_cost": 0.0,
        "total_requests": 0,
        "avg_tokens_per_request": 0,
        "last_used_at": None
    })  # Model usage tracking
    
    # Relationships
    # PRD-191 S4: ordered by the attachment-level priority so the first skill
    # is the real primary (highest priority wins; stable within equal priority).
    skills = relationship(
        "Skill", secondary=agent_skills, back_populates="agents",
        order_by=agent_skills.c.priority.desc(),
    )
    workflows = relationship("Workflow", secondary=workflow_agents, back_populates="agents")
    executions = relationship("WorkflowExecution", back_populates="agent")
    # Tool/app assignments are managed via `AgentAppAssignment` (Composio cache model).

    # Mission Zero: Org hierarchy
    reports_to = relationship("Agent", remote_side=[id], foreign_keys=[reports_to_id], backref="direct_reports")

    # Marketplace relationships
    cloned_from = relationship("Agent", remote_side=[id], foreign_keys=[cloned_from_id], backref="clones")
    original_creator = relationship("User", foreign_keys=[original_creator_id])

    # PRD-42: Persona relationship
    persona = relationship("Persona", foreign_keys=[persona_id])

    # PRD-74: Voice profile relationship
    voice_profile = relationship("VoiceProfile", foreign_keys=[voice_profile_id])

    # PRD-42: Plugin assignments (marketplace plugins assigned to this agent)
    assigned_plugins = relationship(
        "AgentAssignedPlugin",
        cascade="all, delete-orphan",
        order_by="AgentAssignedPlugin.priority.asc()",
    )

    @property
    def is_marketplace_item(self) -> bool:
        """Check if this agent is a marketplace item."""
        return self.owner_type == 'marketplace'

    @property
    def is_team_lead_derived(self) -> bool:
        """True when this agent has at least one direct report.

        PRD-140 Phase 1: derived capability — an agent CAN be a team lead.
        The feedback loop only fires when ``team_lead_enabled`` is also True.
        Uses the loaded ``direct_reports`` backref when present; falls back
        to a simple count query otherwise.
        """
        reports = getattr(self, "direct_reports", None)
        if reports is None:
            return False
        try:
            return len(list(reports)) > 0
        except Exception:
            return False


class Skill(Base):
    __tablename__ = 'skills'
    
    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    skill_type = Column(String(100), nullable=False)  # 'cognitive', 'technical', 'communication'
    category = Column(String(100), nullable=True)  # Skill category from schema
    implementation = Column(Text)  # Code or configuration
    parameters = Column(JSON)  # Skill parameters
    performance_data = Column(JSON)  # Usage statistics
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    created_by = Column(String(255))

    # PRD-37: Workspace isolation for multi-tenant SaaS
    # PRD-71: nullable — NULL = marketplace/global skill, UUID = workspace-specific
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id'), nullable=True)

    # PRD-71: Plugin materialization — tracks which plugin package this skill came from
    package_slug = Column(String(100), nullable=True)

    # PRD-22: New fields for Git-backed skills
    prompt_template = Column(Text, nullable=True)  # Core skill content (Level 2 progressive disclosure)
    tools_schema = Column(JSONB, nullable=True)  # PRD-22: Executable tool definitions for agents
    skill_version = Column(String(20), nullable=True)  # Version string
    lock_version = Column(Integer, nullable=False, default=1, server_default='1')  # PRD-304 W2 optimistic lock
    skill_source = Column(String(50), nullable=True)  # Source identifier (builtin-seeds, anthropic-official, etc.)
    git_repo_url = Column(Text, nullable=True)  # Git repository URL
    git_commit_sha = Column(String(40), nullable=True)  # Git commit SHA
    git_branch = Column(String(100), nullable=True)  # Git branch
    filesystem_path = Column(Text, nullable=True)  # Path to skill directory
    tags = Column(JSONB, nullable=True)  # Tags array for categorization
    skill_metadata = Column(JSONB, nullable=True)  # Flexible metadata JSON
    last_sync_at = Column(DateTime(timezone=True), nullable=True)  # Last Git sync timestamp
    content_hash = Column(String(64), nullable=True)  # SHA-256 of on-disk content for freshness check
    
    # Relationships
    agents = relationship("Agent", secondary=agent_skills, back_populates="skills")
    # PRD-22: New relationships
    files = relationship("SkillFile", back_populates="skill", cascade="all, delete-orphan")
    source = relationship("SkillSource", foreign_keys=[skill_source], back_populates="skills", 
                         primaryjoin="Skill.skill_source == SkillSource.source_name")
    versions = relationship("SkillVersion", back_populates="skill", cascade="all, delete-orphan")
    audit_logs = relationship("SkillAuditLog", back_populates="skill")

# ===================================================================
# PRD-22: Git-backed Skills Models
# ===================================================================

class SkillFile(Base):
    """PRD-22: Skill files for progressive disclosure"""
    __tablename__ = 'skill_files'
    
    id = Column(Integer, primary_key=True)
    skill_id = Column(Integer, ForeignKey('skills.id', ondelete='CASCADE'), nullable=False)
    file_path = Column(String(500), nullable=False)  # Relative path within skill directory
    file_type = Column(String(50), nullable=False)   # core, resource, script, example
    content_summary = Column(Text, nullable=True)    # Brief summary for indexing
    file_size_bytes = Column(Integer, nullable=True)
    estimated_tokens = Column(Integer, nullable=True)
    load_level = Column(Integer, nullable=False, default=3)  # 1=metadata, 2=core, 3=resource
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    # Relationships
    skill = relationship("Skill", back_populates="files")


class SkillSource(Base):
    """PRD-22: Skill sources (Git repositories, uploads, etc.)"""
    __tablename__ = 'skill_sources'
    
    id = Column(Integer, primary_key=True)
    source_name = Column(String(100), nullable=False, unique=True)
    source_type = Column(String(50), nullable=False)  # git, upload, seed, marketplace
    
    # Git-specific fields
    git_url = Column(Text, nullable=True)
    git_branch = Column(String(100), nullable=True, default='main')
    git_commit_sha = Column(String(40), nullable=True)
    
    # Local storage
    local_cache_path = Column(Text, nullable=False)
    
    # Auto-update configuration
    auto_update = Column(Boolean, default=False)
    update_frequency_hours = Column(Integer, nullable=True, default=24)
    
    # Metadata
    skills_discovered = Column(Integer, default=0)
    status = Column(String(50), default='active')  # active, error, syncing, inactive
    last_sync_at = Column(DateTime(timezone=True), nullable=True)
    last_sync_status = Column(String(50), nullable=True)  # success, error, partial
    last_sync_error = Column(Text, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    created_by = Column(String(255), nullable=True)
    
    # Relationships
    skills = relationship("Skill", foreign_keys="Skill.skill_source", back_populates="source",
                         primaryjoin="SkillSource.source_name == Skill.skill_source")
    audit_logs = relationship("SkillAuditLog", back_populates="source")


class SkillVersion(Base):
    """PRD-22: Skill version history"""
    __tablename__ = 'skill_versions'
    
    id = Column(Integer, primary_key=True)
    skill_id = Column(Integer, ForeignKey('skills.id', ondelete='CASCADE'), nullable=False)
    version = Column(String(20), nullable=False)
    git_commit_sha = Column(String(40), nullable=True)
    changelog = Column(Text, nullable=True)
    is_current = Column(Boolean, default=False)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    created_by = Column(String(255), nullable=True)
    
    # Relationships
    skill = relationship("Skill", back_populates="versions")


class SkillAuditLog(Base):
    """PRD-22: Audit log for skill operations"""
    __tablename__ = 'skill_audit_log'
    
    id = Column(Integer, primary_key=True)
    skill_id = Column(Integer, ForeignKey('skills.id', ondelete='SET NULL'), nullable=True)
    source_id = Column(Integer, ForeignKey('skill_sources.id', ondelete='SET NULL'), nullable=True)
    
    # Action details
    action = Column(String(50), nullable=False)  # create, update, delete, load, execute, sync
    action_details = Column(JSON, nullable=True)
    
    # User context
    user_id = Column(String(255), nullable=True)
    ip_address = Column(String(50), nullable=True)
    user_agent = Column(Text, nullable=True)
    
    # Result
    status = Column(String(50), nullable=False)  # success, error, warning
    error_message = Column(Text, nullable=True)
    execution_time_ms = Column(Integer, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    skill = relationship("Skill", back_populates="audit_logs")
    source = relationship("SkillSource", back_populates="audit_logs")


class Pattern(Base):
    __tablename__ = 'patterns'
    
    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    pattern_type = Column(String(100), nullable=False)  # 'coordination', 'communication', 'decision'
    pattern_data = Column(JSON)  # Pattern definition
    usage_count = Column(Integer, default=0)
    effectiveness_score = Column(Float, default=0.0)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    created_by = Column(String(255))

    # PRD-37: Workspace isolation for multi-tenant SaaS
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id'), nullable=False)

class Workflow(Base):
    __tablename__ = 'workflows'
    
    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    goal = Column(Text, nullable=True)  # High-level objective (9-stage enhancement)
    context = Column(Text, nullable=True)  # Additional context (9-stage enhancement)
    workflow_definition = Column(JSON)  # Workflow steps and logic
    status = Column(String(50), default='draft')  # 'draft', 'active', 'archived'
    owner = Column(String(255), nullable=True)
    # JSONB (#840): the only type Postgres gives a default GIN opclass to, so
    # ix_workflows_tags_gin can exist and Workflow.tags.contains([tag]) (api/workflows.py)
    # compiles to the native @> operator instead of falling back to a text-cast ILIKE scan.
    tags = Column(JSONB, nullable=True)
    default_policy_id = Column(String(128), nullable=True)
    last_execution = Column(JSON, nullable=True)  # Latest execution summary (9-stage enhancement)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    created_by = Column(String(255))
    
    # Ownership & Visibility (New)
    created_by_user_id = Column(Integer, ForeignKey('users.id'), nullable=True)
    is_shared = Column(Boolean, default=True)

    priority = Column(String(50), nullable=True)  # Workflow priority (9-stage enhancement)
    expected_duration = Column(Integer, nullable=True)  # Expected duration in seconds (9-stage enhancement)
    complexity_score = Column(Float, nullable=True)  # Workflow complexity (9-stage enhancement)
    success_rate = Column(Float, nullable=True)  # Success rate (9-stage enhancement)
    
    # PRD-37: Workspace isolation
    workspace_id = Column(UUID(as_uuid=True), ForeignKey("workspaces.id"), nullable=False)
    
    # Relationships
    agents = relationship("Agent", secondary=workflow_agents, back_populates="workflows")
    executions = relationship("WorkflowExecution", back_populates="workflow")

class WorkflowExecution(Base):
    __tablename__ = 'workflow_executions'
    
    id = Column(Integer, primary_key=True)
    workflow_id = Column(Integer, ForeignKey('workflows.id'))
    agent_id = Column(Integer, ForeignKey('agents.id'))
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id'), nullable=False)
    status = Column(String(50), default='pending')  # 'pending', 'running', 'completed', 'failed'
    input_data = Column(JSON)
    output_data = Column(JSON)
    execution_log = Column(Text)
    started_at = Column(DateTime, default=func.now())
    completed_at = Column(DateTime)
    error_message = Column(Text)
    
    # PRD-15: Track models used in workflow execution
    models_used = Column(JSON, default=list)  # [{"agent_id": 5, "model_id": "gpt-4", "input_tokens": 1500, "output_tokens": 800, "cost": 0.051}]
    
    # 9-Stage enhancement: Execution metadata for analytics
    execution_metadata = Column(JSON, default=dict, nullable=True)
    
    # Relationships
    workflow = relationship("Workflow", back_populates="executions")
    agent = relationship("Agent", back_populates="executions")

class Document(Base):
    __tablename__ = 'documents'
    
    id = Column(Integer, primary_key=True)
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255))
    file_type = Column(String(100))
    file_size = Column(Integer)
    file_path = Column(String(500))
    content_hash = Column(String(255))
    status = Column(String(50), default='uploaded')  # 'uploaded', 'processing', 'processed', 'failed'
    chunk_count = Column(Integer, default=0)
    tags = Column(PG_ARRAY(String), default=list)  # Fixed: Use PostgreSQL ARRAY instead of JSON to match DB schema
    description = Column(Text)
    doc_metadata = Column(JSON)
    upload_date = Column(DateTime, default=func.now())
    processed_date = Column(DateTime)
    created_by = Column(String(255))
    
    # Ownership & Visibility (New)
    created_by_user_id = Column(Integer, ForeignKey('users.id'), nullable=True)
    is_shared = Column(Boolean, default=True)
    
    # PRD-124: Team-based document scoping (empty = visible to all agents)
    team_access = Column(PG_ARRAY(String), default=list)

    # PRD-37: Workspace isolation for multi-tenant SaaS
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id'), nullable=False)

    # PRD-72: Document access tracking (columns added by migration)
    last_accessed = Column(DateTime, nullable=True)
    rag_query_count = Column(Integer, default=0)

    # PRD-164 S3 (Q58): provenance scope. NULL = regular upload;
    # 'agent_output' = flywheel-ingested agent output (mission synthesis,
    # generated document, submitted report) — a filterable, team-like scope.
    source_type = Column(String(50), nullable=True)

class SystemConfiguration(Base):
    __tablename__ = 'system_configurations'
    
    id = Column(Integer, primary_key=True)
    config_key = Column(String(255), unique=True, nullable=False)
    config_value = Column(JSON)
    description = Column(Text)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    updated_by = Column(String(255))

class RAGConfiguration(Base):
    __tablename__ = 'rag_configurations'
    
    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    embedding_model = Column(String(255))
    chunk_size = Column(Integer, default=1000)
    chunk_overlap = Column(Integer, default=200)
    retrieval_strategy = Column(String(100), default='similarity')
    top_k = Column(Integer, default=5)
    similarity_threshold = Column(Float, default=0.7)
    configuration = Column(JSON)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    created_by = Column(String(255))

# Pydantic Models for API
class AgentStatus(str, Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    TRAINING = "training"
    PAUSED = "paused"  # PRD-290 D4: set by a module while it is off; a person may only keep it (services/agent_status.py)

class AgentType(str, Enum):
    CUSTOM = "custom"
    SYSTEM = "system"
    SPECIALIZED = "specialized"
    CODE_ARCHITECT = "code_architect"
    SECURITY_EXPERT = "security_expert"
    PERFORMANCE_OPTIMIZER = "performance_optimizer"
    DATA_ANALYST = "data_analyst"
    INFRASTRUCTURE_MANAGER = "infrastructure_manager"

class SkillType(str, Enum):
    COGNITIVE = "cognitive"
    TECHNICAL = "technical"
    COMMUNICATION = "communication"

class SkillCategory(str, Enum):
    DEVELOPMENT = "development"
    SECURITY = "security"
    INFRASTRUCTURE = "infrastructure"
    ANALYTICS = "analytics"
    DATA = "data"
    PERFORMANCE = "performance"
    AI = "ai"
    DOCUMENTATION = "documentation"
    SYSTEM = "system"
    MONITORING = "monitoring"

class WorkflowStatus(str, Enum):
    DRAFT = "draft"
    ACTIVE = "active"
    ARCHIVED = "archived"

class ExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

# API Request/Response Models
class AgentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    job_title: Optional[str] = Field(None, max_length=120)
    agent_type: str  # Flexible agent type - no enum restriction
    configuration: AgentConfiguration = None
    skill_ids: Optional[List[int]] = []
    tool_ids: Optional[List[int]] = []  # NEW: Phase 3 - Tools
    tags: Optional[List[str]] = []
    marketplace_category: Optional[str] = None
    # #831: org-chart fields, previously writable only through Auto's tools.
    team: Optional[str] = Field(None, max_length=100)
    reports_to_id: Optional[int] = None

class AgentUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    job_title: Optional[str] = Field(None, max_length=120)
    agent_type: Optional[str] = None  # Allow updating agent type/category
    marketplace_category: Optional[str] = None  # UI category (Research, Marketing, etc.)
    status: Optional[AgentStatus] = None
    configuration: AgentConfiguration = None
    skill_ids: Optional[List[int]] = None
    tool_ids: Optional[List[int]] = None  # NEW: Allow updating tool assignments
    app_access_mode: Optional[str] = None  # PRD-318 US-302.4 (D1): 'all' or 'selected'
    tags: Optional[List[str]] = None
    # #831: org-chart fields, previously writable only through Auto's tools.
    # An empty string clears team (matches job_title); reports_to_id=0 clears the manager.
    team: Optional[str] = Field(None, max_length=100)
    reports_to_id: Optional[int] = None

class AgentResponse(BaseModel):
    id: int
    public_id: Optional[str] = None  # UUID exposed externally (widgets, API); use this instead of id
    name: str
    description: Optional[str]
    job_title: Optional[str] = None
    # #831: previously only GET /api/agents/org-chart returned these.
    team: Optional[str] = None
    reports_to_id: Optional[int] = None
    agent_type: str
    status: str
    configuration: Optional[Dict[str, Any]]
    performance_metrics: Optional[Dict[str, Any]] = None
    tags: List[str] = []
    created_at: datetime
    updated_at: datetime
    created_by: Optional[str] = None
    skills: List[Dict[str, Any]] = []
    tools: List[Dict[str, Any]] = []  # Assigned apps/integrations (Composio)
    app_access_mode: str = "all"  # PRD-318 US-302.4 (D1): 'all' (no assignment rows) or 'selected'
    plugins: List[Dict[str, Any]] = []  # Assigned marketplace plugins
    agent_model_config: Optional[Dict[str, Any]] = None  # PRD-15: Model configuration (renamed from model_config - Pydantic reserved)
    model_usage_stats: Optional[Dict[str, Any]] = None  # PRD-54: LLM usage stats
    # PRD-67: System agent fields
    is_system_agent: bool = False
    slug: Optional[str] = None
    required_role: Optional[str] = None
    marketplace_category: Optional[str] = None  # UI category for icon mapping
    # PRD-245 S1.5: the platform tools each of the agent's skills tells it to call that its ticket sessions
    # cannot, and what to call instead where a session has an equivalent. The agent form says this, so the
    # operator learns it there and not from a report that came back thin. Null in the agents list, which does
    # not work it out.
    session_tool_gaps: Optional[List[Dict[str, Any]]] = None
    # F244: why the agent can't run now (the AI credit ran out, no CLI host online); None when it can.
    unavailable: Optional[str] = None

class SkillCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    skill_type: SkillType
    implementation: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None

class SkillUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    implementation: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    is_active: Optional[bool] = None

class SkillResponse(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    skill_type: str
    implementation: Optional[str] = ""
    parameters: Optional[Dict[str, Any]] = None
    performance_data: Optional[Dict[str, Any]] = {}
    is_active: bool = True
    created_at: datetime
    updated_at: datetime
    created_by: Optional[str] = ""

class WorkflowCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    goal: Optional[str] = Field(None, description="High-level objective of the workflow (overrides description if provided)")
    context: Optional[Dict[str, Any]] = Field(None, description="Additional context for workflow execution (e.g., codegraph_project, pr_number, git_url)")
    workflow_definition: Dict[str, Any] = Field(default_factory=dict)
    agent_ids: Optional[List[int]] = []
    owner: Optional[str] = None
    tags: Optional[List[str]] = []
    default_policy_id: Optional[str] = None

class WorkflowUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    workflow_definition: Optional[Dict[str, Any]] = None
    status: Optional[WorkflowStatus] = None
    agent_ids: Optional[List[int]] = None
    owner: Optional[str] = None
    tags: Optional[List[str]] = None
    default_policy_id: Optional[str] = None

class WorkflowResponse(BaseModel):
    id: int
    name: str
    description: Optional[str]
    goal: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    workflow_definition: Dict[str, Any]
    status: str
    owner: Optional[str]
    tags: Optional[List[str]]
    default_policy_id: Optional[str]
    created_at: datetime
    updated_at: datetime
    created_by: Optional[str] = None
    agents: List[Dict[str, Any]] = []
    last_execution: Optional[Dict[str, Any]] = None  # Latest execution summary

class WorkflowExecutionCreate(BaseModel):
    workflow_id: int
    agent_id: int
    input_data: Optional[Dict[str, Any]] = None

class WorkflowExecutionResponse(BaseModel):
    id: int
    workflow_id: int
    agent_id: int
    status: str
    input_data: Optional[Dict[str, Any]]
    output_data: Optional[Dict[str, Any]]
    execution_log: Optional[str]
    started_at: datetime
    completed_at: Optional[datetime]
    error_message: Optional[str]

class DocumentUploadResponse(BaseModel):
    document_id: int
    filename: str
    status: str
    message: str

class DocumentResponse(BaseModel):
    id: int
    filename: str
    original_filename: Optional[str]
    file_type: Optional[str]
    file_size: Optional[int]
    # SHA-256 of the uploaded bytes. Exposed so callers (e.g. Academy corpus sync)
    # can match a document by exact content rather than by filename.
    content_hash: Optional[str] = None
    status: str
    chunk_count: Optional[int]
    tags: Optional[List[str]]
    description: Optional[str]
    team_access: Optional[List[str]] = None
    upload_date: datetime
    processed_date: Optional[datetime]
    created_by: Optional[str] = None
    last_accessed: Optional[datetime] = None
    rag_query_count: Optional[int] = 0
    # PRD-164 S3 (Q58): 'agent_output' rows are the flywheel scope
    source_type: Optional[str] = None
    # F086: how much of the extracted text the stored chunks hold, and whether
    # that is under the owner-facing threshold ("partial — 61% kept").
    kept_pct: Optional[int] = None
    partial: bool = False

class SystemConfigCreate(BaseModel):
    config_key: str
    # The column is a plain JSON column — some keys store an object
    # (system_icon_mappings), others store a bare scalar (active_icon_style
    # is a string). Dict[str, Any] rejected the scalar keys with a 422.
    config_value: Any
    description: Optional[str] = None

class SystemConfigResponse(BaseModel):
    id: int
    config_key: str
    config_value: Any
    description: Optional[str]
    is_active: bool
    created_at: datetime
    updated_at: datetime
    updated_by: Optional[str]

class RAGConfigCreate(BaseModel):
    name: str
    embedding_model: Optional[str] = None  # Resolved from system_settings at runtime
    chunk_size: Optional[int] = 1000
    chunk_overlap: Optional[int] = 200
    retrieval_strategy: Optional[str] = "similarity"
    top_k: Optional[int] = 5
    similarity_threshold: Optional[float] = 0.7
    configuration: Optional[Dict[str, Any]] = None

class RAGConfigResponse(BaseModel):
    id: int
    name: str
    embedding_model: Optional[str]
    chunk_size: int
    chunk_overlap: int
    retrieval_strategy: str
    top_k: int
    similarity_threshold: float
    configuration: Optional[Dict[str, Any]]
    is_active: bool
    created_at: datetime
    updated_at: datetime
    created_by: Optional[str] = None

class ComponentHealth(BaseModel):
    """Health status of individual system component"""
    name: str
    status: str
    last_check: datetime
    metrics: Optional[Dict[str, Any]] = None

class SystemHealthResponse(BaseModel):
    """Comprehensive system health response"""
    overall_status: str
    components: List[ComponentHealth]
    system_metrics: Dict[str, Any]
    uptime: str
    version: str
    timestamp: datetime
    # PRD-222 US-007 — booleans-only capability report (no secret values).
    capabilities: Optional[Dict[str, bool]] = None
    # PRD-305 — top-level image profile ("full" or "lite"), never inside capabilities.
    image_profile: str = "full"

class AgentStatistics(BaseModel):
    """Agent statistics for dashboard"""
    total_agents: int
    active_agents: int
    inactive_agents: int
    agents_by_type: Dict[str, int]
    average_performance: float
    total_executions: int
    successful_executions: int
    failed_executions: int

class SystemMetrics(BaseModel):
    """System performance metrics"""
    uptime: str
    cpu_usage: float
    memory_usage: float
    active_connections: int
    total_requests: int
    error_rate: float

class AgentTemplate(BaseModel):
    """Agent template for creation wizard"""
    name: str
    description: str
    agent_type: AgentType
    default_skills: List[str]
    default_configuration: Dict[str, Any]

# New models for advanced memory and tool systems

class Task(Base):
    """Task model with enhanced memory and tool execution support"""
    __tablename__ = 'tasks'
    
    id = Column(Integer, primary_key=True)
    title = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    status = Column(String(50), nullable=False, default='pending')
    owner_id = Column(Integer, nullable=False)  # User reference
    
    # Memory system fields (from code review 05_memory_systems)
    immediate_memory = Column(JSON, nullable=True)     # Real-time context
    working_memory = Column(JSON, nullable=True)       # Active task context  
    short_term_memory = Column(JSON, nullable=True)    # Recent context
    long_term_memory = Column(JSON, nullable=True)     # Persistent context
    importance = Column(Float, nullable=True, default=0.5)  # Memory importance weight
    
    # Tool execution fields (from code review 06_tool_integrated_reasoning)
    tools = Column(JSON, nullable=True)                # Selected tools
    tool_scores = Column(JSON, nullable=True)          # Tool ranking scores
    dependencies = Column(JSON, nullable=True)         # Tool dependencies
    execution_status = Column(JSON, nullable=True)     # Tool execution results
    reasoning = Column(JSON, nullable=True)            # Reasoning steps
    
    # Augmentation fields (from code review 05_memory_systems)  
    augmented_memory = Column(JSON, nullable=True)     # External context
    similarity_score = Column(Float, nullable=True)    # Augmentation weight
    
    # Multi-agent system fields (from code review 07_multi_agent_systems)
    consensus_score = Column(Float, nullable=True)  # Consensus metric
    coordination = Column(JSON, nullable=True)  # Agent coordination plan
    optimization = Column(JSON, nullable=True)  # Agent optimization weights
    optimization_config = Column(JSON, nullable=True)  # Applied optimization configuration
    
    # Field theory integration fields (from code review 08_field_theory_integration)
    field_value = Column(Float, nullable=True)  # Scalar field value
    influence_weights = Column(JSON, nullable=True)  # Field weights
    gradient = Column(JSON, nullable=True)  # Propagation gradient
    field_timestamp = Column(DateTime, nullable=True)  # Last field update
    propagation_timestamp = Column(DateTime, nullable=True)  # Last propagation
    interactions = Column(JSON, nullable=True)  # Task-task interactions
    emergent_effect = Column(Float, nullable=True)  # Emergent field effect
    embeddings = Column(JSON, nullable=True)  # Cached embeddings
    stability = Column(Float, nullable=True)  # Field stability score
    prev_field_value = Column(Float, nullable=True)  # Previous field value for stability calc
    
    # Standard timestamps
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

class User(UserSystemRoleColumns, Base):  # PRD-277 US-203: users.system_role
    """User model with Clerk authentication (PRD-37: SaaS Foundation)"""
    __tablename__ = 'users'
    
    id = Column(Integer, primary_key=True)
    username = Column(String(255), unique=True, nullable=False)
    email = Column(String(255), unique=True, nullable=False)
    
    # PRD-37: Clerk authentication fields
    clerk_user_id = Column(String(255), unique=True, nullable=True)
    name = Column(String(255), nullable=True)
    avatar_url = Column(String(500), nullable=True)
    last_sign_in = Column(DateTime, nullable=True)
    is_active = Column(Boolean, default=True)
    # PRD-237 S6: the hosted edition's open-conversation tabs, keyed by
    # workspace id — {"<ws>": {activeChatId, draftOpen, openChatIds, lastReadAt,
    # updatedAt}}. NULL until the user opens a chat; NULL forever in the local
    # edition, which keeps its session in the browser (owner decision D1).
    chat_sessions = Column(JSON().with_variant(JSONB(), "postgresql"), nullable=True)
    
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

# Enhanced Pydantic Models for new functionality

class TaskCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    owner_id: int
    importance: Optional[float] = 0.5

class TaskUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    status: Optional[str] = None
    importance: Optional[float] = None
    
class TaskResponse(BaseModel):
    id: int
    title: str
    description: Optional[str]
    status: str
    owner_id: int
    importance: float
    tools: Optional[List[str]]
    reasoning: Optional[Dict[str, Any]]
    created_at: datetime
    updated_at: datetime

class MemoryItemCreate(BaseModel):
    session_id: str
    content: Dict[str, Any]
    memory_type: str = "working_data"
    importance: Optional[float] = 0.5
    tags: Optional[List[str]] = []

class MemoryItemResponse(BaseModel):
    id: str
    session_id: str
    content: Dict[str, Any]
    memory_type: str
    memory_level: str
    importance: float
    access_count: int
    tags: Optional[List[str]]
    created_at: datetime
    last_access: datetime

class ExternalKnowledgeCreate(BaseModel):
    content: Dict[str, Any]
    source: str = "external"
    knowledge_metadata: Optional[Dict[str, Any]] = None

class ExternalKnowledgeResponse(BaseModel):
    id: int
    content: Dict[str, Any]
    source: str
    knowledge_metadata: Optional[Dict[str, Any]]
    access_count: int
    created_at: datetime

class WebSocketMessage(BaseModel):
    type: str
    data: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.now)

# PRD-142 Wave 5 (WS-AA): the evaluation/benchmark/component-metrics/
# integration-analysis models were verified dead and removed; their tables
# are dropped by alembic/versions/prd142_wave5_drop_dead_tables.py.


# ===================================================================
# PRD-27: CHAT MODELS
# ===================================================================

class Chat(RoomChatColumns, Base):  # PRD-289 W1: chats.room_kind; 'room' is a kind (core.models.rooms)
    """Chat session with user (PRD-27)"""
    __tablename__ = 'chats'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    user_id = Column(Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=True)
    title = Column(String(255), nullable=False)
    created_at = Column(DateTime, nullable=False, server_default=func.now())
    updated_at = Column(DateTime, nullable=False, server_default=func.now(), onupdate=func.now())
    visibility = Column(String(20), default='private', nullable=False)
    last_context = Column(JSONB, default=dict, server_default='{}')
    # PRD-205 S2/S3: 'user' = ordinary conversation; 'auto' = the per-user
    # per-workspace thread where Auto speaks unprompted (background verdicts,
    # scheduled-task output). One 'auto' thread per (workspace, user) —
    # enforced by the partial unique index below; ordinary in every other way.
    kind = Column(String(20), nullable=False, default='user', server_default='user')
    # PRD-206 S2: the thread checkpoint — {topic, decisions[], open_questions[],
    # last_summary, next_step, updated_at, checkpointed_at, trigger}. Written by
    # the checkpoint distill (idle sweep + platform_checkpoint_thread); read by
    # the S3 resume payload. NULL until the thread has been checkpointed.
    summary = Column(JSONB, nullable=True)
    # F155: the widget key that started this conversation. A widget key reads
    # and resumes only the conversations it started; NULL is no key's.
    widget_key_id = Column(UUID(as_uuid=True), nullable=True)
    # PRD-274 W3: the end user a server key's conversation is for; only their turns continue it.
    end_user_id = Column(String(END_USER_ID_MAX), nullable=True)

    # Relationships
    messages = relationship("Message", back_populates="chat", cascade="all, delete-orphan")
    votes = relationship("Vote", back_populates="chat", cascade="all, delete-orphan")
    user = relationship("User", backref="chats")

    __table_args__ = (
        CheckConstraint("visibility IN ('private', 'public')", name='check_chat_visibility'),
        *room_chat_table_args(),  # check_chat_kind ('user', 'auto', 'room') and ck_chats_room_kind
        Index('ix_chats_workspace_user', 'workspace_id', 'user_id'),
        Index('ix_chats_workspace_end_user', 'workspace_id', 'end_user_id',
              postgresql_where=text("end_user_id IS NOT NULL")),
        Index(
            'uq_chats_auto_thread', 'workspace_id', 'user_id',
            unique=True,
            postgresql_where=text("kind = 'auto'"),
        ),
        {'extend_existing': True}
    )


class PinnedDocument(Base):
    """PRD-157 S5: a document pinned to a chat so its content is always present
    in that conversation's context (within the token budget)."""
    __tablename__ = 'pinned_documents'

    id = Column(Integer, primary_key=True, autoincrement=True)
    chat_id = Column(UUID(as_uuid=True), ForeignKey('chats.id', ondelete='CASCADE'), nullable=False)
    document_id = Column(Integer, ForeignKey('documents.id', ondelete='CASCADE'), nullable=False)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=False)
    created_at = Column(DateTime, nullable=False, server_default=func.now())
    created_by_user_id = Column(Integer, ForeignKey('users.id', ondelete='SET NULL'), nullable=True)

    __table_args__ = (
        UniqueConstraint('chat_id', 'document_id', name='uq_pinned_chat_document'),
        Index('ix_pinned_documents_chat', 'chat_id'),
        {'extend_existing': True},
    )


class Message(RoomMessageColumns, Base):  # PRD-289 W1: a room message's author, mentions, reply_to
    """Individual message within a chat (PRD-27)"""
    __tablename__ = 'messages'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    chat_id = Column(UUID(as_uuid=True), ForeignKey('chats.id', ondelete='CASCADE'), nullable=False)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=False)
    role = Column(String(20), nullable=False)
    parts = Column(JSONB, nullable=False, default=list, server_default='[]')
    attachments = Column(JSONB, default=list, server_default='[]')
    # PRD-185 S7: retrieval provenance for the turn that produced this message
    # ({document_ids, chunk_ids, query}). Read at vote time to write a complete
    # rag_feedback row. NULL for turns that retrieved nothing. Kept off `parts`
    # so it never reaches the AI-SDK render contract.
    retrieval_context = Column(JSONB, nullable=True)
    # PRD-201 S1: the per-turn context-assembly trace — mode, per-section
    # {name, priority, token_estimate, rendered_nonempty, trimmed}, the driving
    # model, the resolved budget ceiling, injected memory ids and prep_ms. The
    # durable answer to "what did Auto know when it said that?"; written
    # regardless of OTEL_ENABLED. NULL for turns built before this shipped or
    # by non-chat planes. Kept off `parts` so it never reaches the AI-SDK render
    # contract (same discipline as retrieval_context).
    context_trace = Column(JSONB, nullable=True)
    # PRD-205 S3: background-author provenance — {origin: 'watcher'|
    # 'scheduled_task', label: 'Auto · background', link_type, link_id}.
    # NULL for every in-turn message. Kept off `parts` so it never reaches
    # the AI-SDK render contract (same discipline as retrieval_context).
    source = Column(JSONB, nullable=True)
    created_at = Column(DateTime, nullable=False, server_default=func.now())

    # Relationships
    chat = relationship("Chat", back_populates="messages")
    votes = relationship("Vote", back_populates="message", cascade="all, delete-orphan")
    
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant', 'system')", name='check_message_role'), *room_message_table_args(),
        Index('ix_messages_chat_created', 'chat_id', 'created_at', 'id'), {'extend_existing': True}  # a chat's messages
    )


class Vote(Base):
    """User vote on assistant messages (PRD-27)"""
    __tablename__ = 'votes'
    
    chat_id = Column(UUID(as_uuid=True), ForeignKey('chats.id', ondelete='CASCADE'), primary_key=True)
    message_id = Column(UUID(as_uuid=True), ForeignKey('messages.id', ondelete='CASCADE'), primary_key=True)
    is_upvoted = Column(Boolean, nullable=False)
    created_at = Column(DateTime, nullable=False, server_default=func.now())
    
    # Relationships
    chat = relationship("Chat", back_populates="votes")
    message = relationship("Message", back_populates="votes")


class Artifact(Base):
    """Versioned artifacts (code, documents, images) (PRD-27)"""
    __tablename__ = 'artifacts'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    created_at = Column(DateTime, nullable=False, primary_key=True, server_default=func.now())
    user_id = Column(Integer, ForeignKey('users.id', ondelete='SET NULL'))
    title = Column(String(255), nullable=False)
    content = Column(Text)
    kind = Column(String(20), nullable=False)
    artifact_metadata = Column('metadata', JSONB, default=dict, server_default='{}')
    
    # Relationships
    user = relationship("User", backref="artifacts")
    
    __table_args__ = (
        CheckConstraint("kind IN ('code', 'text', 'image', 'sheet', 'document')", name='check_artifact_kind'),
        {'extend_existing': True}
    )


# A playbook step's type: an agent step (the default, no "type") or a fixed
# generate_document step, which renders a template with no agent and no prompt
# (PRD-63; social formats, PRD-251 US-117). api/recipe_executor.py runs both.
PLAYBOOK_DOCUMENT_STEP = "generate_document"
PLAYBOOK_STEP_FIELDS = ("step_id", "order", "agent_id", "prompt_template")
PLAYBOOK_DOCUMENT_STEP_FIELDS = ("step_id", "order")


class WorkflowTemplate(Base):
    """
    Workflow templates that users can use to quickly create workflows.
    Templates include pre-configured steps, agents, and settings.

    Uses single-table architecture: both workspace and marketplace recipes
    are stored here, distinguished by owner_type.
    """
    __tablename__ = 'workflow_recipes'  # Renamed from workflow_templates

    # Primary identification
    id = Column(Integer, primary_key=True)
    template_id = Column(String(100), unique=True, nullable=False, index=True)  # e.g., "ai-code-review"
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=False)

    # Ownership and workspace isolation (single-table architecture)
    workspace_id = Column(UUID, ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=True, index=True)
    owner_type = Column(String(20), nullable=False, default='workspace', index=True)  # 'workspace' or 'marketplace'
    owner_id = Column(String(255))  # workspace_id for workspace recipes, 'marketplace' for marketplace

    # Cloning and attribution
    cloned_from_id = Column(Integer, ForeignKey('workflow_recipes.id', ondelete='SET NULL'), nullable=True)
    original_creator_id = Column(Integer, ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    created_by_user_id = Column(Integer, ForeignKey('users.id', ondelete='SET NULL'), nullable=True)

    # Categorization
    tags = Column(JSONB, default=list)  # ["code-review", "security", "automation"]

    # Template definition
    template_definition = Column(JSONB, nullable=False)  # Full workflow structure
    # Contains: { steps: [], agents: [], config: {}, variables: [] }

    # Workflow definition (new 9-stage architecture)
    steps = Column(JSONB, nullable=True)  # Array of step definitions: [{ step_number, agent_id, prompt_template, pass_to, error_handling }]
    inputs = Column(JSONB, nullable=True)  # Input schema like function signature: { "param": { "type": "string", "required": true } }
    outputs = Column(JSONB, nullable=True)  # Expected output format: { "field": { "type": "string" } }
    execution_config = Column(JSONB, nullable=True)  # Runtime behavior: { mode, max_retries, timeout_per_step, quality_threshold }
    schedule_config = Column(JSONB, nullable=True)  # Scheduling: { type: "manual"|"cron"|"trigger", cron_expression, trigger_config }

    # Self-learning fields (Learn-Quality-Memory stages)
    quality_score = Column(Float, nullable=True)  # Average quality from Stage 7 assessments (0.0 - 1.0)
    learning_data = Column(JSONB, nullable=True)  # Patterns, suggestions, performance metrics from Stage 6

    # Recommended configuration
    recommended_agents = Column(JSONB, default=list)  # Agent types that work well with this template
    required_tools = Column(JSONB, default=list)  # Tools that must be installed

    # Usage and popularity
    use_count = Column(Integer, default=0)  # How many workflows created from this template
    success_rate = Column(Float, default=0.0)  # Average success rate of workflows using this template
    popularity = Column(Integer, default=0)  # Popularity score (0-100)
    average_rating = Column(Float, default=0.0)  # User ratings (0-5)
    install_count = Column(Integer, default=0)  # Marketplace install counter

    # Visibility and access
    is_public = Column(Boolean, default=True)  # Public templates visible to all users
    is_featured = Column(Boolean, default=False)  # Featured on templates page
    is_system = Column(Boolean, default=False)  # System templates (can't be deleted)
    is_approved = Column(Boolean, default=False)  # Approval status for marketplace items

    # Metadata
    preview_image = Column(String(500))  # URL to preview image
    documentation_url = Column(String(500))  # Link to detailed documentation
    marketplace_category = Column(String(100))  # Marketplace-specific category
    marketplace_icon = Column(String(500))  # Icon URL for marketplace

    # Versioning
    version = Column(String(50), default='1.0')
    lock_version = Column(Integer, nullable=False, default=1, server_default='1')  # PRD-304 W2 optimistic lock
    changelog = Column(JSONB, default=list)  # Version history

    # Timestamps and ownership
    created_at = Column(DateTime, default=func.now(), nullable=False)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now(), nullable=False)
    created_by = Column(String(255), nullable=False)
    last_used_at = Column(DateTime)

    # Relationships
    workspace = relationship('Workspace', foreign_keys=[workspace_id])
    cloned_from = relationship('WorkflowTemplate', remote_side=[id], foreign_keys=[cloned_from_id])
    original_creator = relationship('User', foreign_keys=[original_creator_id])
    created_by_user = relationship('User', foreign_keys=[created_by_user_id])

    @property
    def is_marketplace_item(self):
        """Check if this is a marketplace recipe"""
        return self.owner_type == 'marketplace'

    def validate_steps(self):
        """Validate steps array structure"""
        if not self.steps:
            return True, None

        if not isinstance(self.steps, list):
            return False, "steps must be an array"

        for idx, step in enumerate(self.steps):
            if not isinstance(step, dict):
                return False, f"Step {idx} must be an object"

            is_document_step = step.get("type") == PLAYBOOK_DOCUMENT_STEP
            required_fields = PLAYBOOK_DOCUMENT_STEP_FIELDS if is_document_step else PLAYBOOK_STEP_FIELDS
            for field in required_fields:
                if field not in step:
                    return False, f"Step {idx} missing required field: {field}"

        gate_problem = review_gate_problem(self.steps)  # PRD-298 §4.2: a review gate that could not work
        return (False, gate_problem) if gate_problem else (True, None)

    def validate_execution_config(self):
        """Validate execution_config structure"""
        if not self.execution_config:
            return True, None

        if not isinstance(self.execution_config, dict):
            return False, "execution_config must be an object"

        # Validate mode
        if 'mode' in self.execution_config:
            if self.execution_config['mode'] not in ['sequential', 'parallel']:
                return False, "mode must be 'sequential' or 'parallel'"

        # F242: the owner's "wait for me" on every run of the playbook
        if 'wait_for_me' in self.execution_config and not isinstance(self.execution_config['wait_for_me'], bool):
            return False, "wait_for_me must be true or false"

        # Validate numeric fields
        numeric_fields = ['max_retries', 'timeout_per_step', 'total_timeout', 'parallel_limit']
        for field in numeric_fields:
            if field in self.execution_config:
                if not isinstance(self.execution_config[field], (int, float)) or self.execution_config[field] < 0:
                    return False, f"{field} must be a non-negative number"

        return True, None

    def validate_schedule_config(self):
        """Validate schedule_config structure (the rules: core/playbook_schedule.py)."""
        problem = schedule_problem(self.schedule_config)
        return problem is None, problem

    # Relationship to executions
    recipe_executions = relationship('RecipeExecution', back_populates='recipe', cascade='all, delete-orphan')

    def to_dict(self):
        """Convert template to dictionary for API responses"""
        return {
            'id': self.id,
            'template_id': self.template_id,
            'name': self.name,
            'description': self.description,
            'workspace_id': str(self.workspace_id) if self.workspace_id else None,
            'owner_type': self.owner_type,
            'owner_id': self.owner_id,
            'cloned_from_id': self.cloned_from_id,
            'original_creator_id': self.original_creator_id,
            'created_by_user_id': self.created_by_user_id,
            'tags': self.tags or [],
            'template_definition': self.template_definition or {},
            'steps': steps_in_order(self.steps),
            'inputs': self.inputs,
            'outputs': self.outputs,
            'execution_config': self.execution_config,
            'schedule_config': self.schedule_config,
            'quality_score': self.quality_score,
            'learning_data': self.learning_data,
            'recommended_agents': self.recommended_agents or [],
            'required_tools': self.required_tools or [],
            'use_count': self.use_count,
            'success_rate': self.success_rate,
            'popularity': self.popularity,
            'average_rating': self.average_rating,
            'install_count': self.install_count,
            'is_public': self.is_public,
            'is_featured': self.is_featured,
            'is_system': self.is_system,
            'is_approved': self.is_approved,
            'is_marketplace_item': self.is_marketplace_item,
            'preview_image': self.preview_image,
            'documentation_url': self.documentation_url,
            'marketplace_category': self.marketplace_category,
            'marketplace_icon': self.marketplace_icon,
            'version': self.version,
            'lock_version': self.lock_version or 1,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'created_by': self.created_by,
            'last_used_at': self.last_used_at.isoformat() if self.last_used_at else None
        }


# ===================================================================
# PRD-63: Document Generation Module
# ===================================================================

# PRD-251 S1.2 (D4): social_image and social_video templates are compositions
# the media-render service renders; their ``blocks`` shape, and the two format
# names (SOCIAL_TEMPLATE_FORMATS, imported above), are core/social_templates.py.
# The prd251_wave1 migration moves the CHECK below to this list.
DOCUMENT_TEMPLATE_FORMATS = ("pdf", "docx", "xlsx") + SOCIAL_TEMPLATE_FORMATS


class DocumentTemplate(Base):
    """Document templates: PDF, DOCX and XLSX (PRD-63), and social image and video
    compositions (PRD-251 D4)."""
    __tablename__ = 'document_templates'

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=False, index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    format = Column(String(20), nullable=False)

    # Template content
    template_content = Column(Text, nullable=True)  # HTML/CSS for PDF templates
    template_file_path = Column(String(500), nullable=True)  # Path to .docx template file

    # Schema definition: what variables the template expects
    data_schema = Column(JSONB, nullable=False, default=dict, server_default='{}')

    # Sample data for preview
    sample_data = Column(JSONB, default=dict, server_default='{}')

    # PRD-167 S2: canonical block-tree body ({"version", "blocks": [...]}).
    # When present, this is the source of truth and renders to PDF/DOCX via the block
    # renderers; templates without blocks fall back to the legacy template_content path.
    # PRD-251 D4: a social template's composition instead —
    # {html, css, variables_schema, sizes, audio_plan}, checked on save.
    blocks = Column(JSONB, nullable=True)

    # Metadata
    category = Column(String(100), default='general', server_default='general')
    tags = Column(PG_ARRAY(String), default=list)
    thumbnail_url = Column(String(500), nullable=True)

    # Versioning
    version = Column(Integer, default=1, server_default='1')
    is_active = Column(Boolean, default=True, server_default='true')

    # Audit
    created_by = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=func.now(), server_default=func.now())
    updated_at = Column(DateTime, default=func.now(), server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        CheckConstraint(
            "format IN (" + ", ".join(f"'{fmt}'" for fmt in DOCUMENT_TEMPLATE_FORMATS) + ")",
            name='check_document_template_format',
        ),
        UniqueConstraint('workspace_id', 'name', 'version', name='uq_template_workspace_name_version'),
        {'extend_existing': True}
    )


class RecipeExecution(Base):
    """
    Tracks individual recipe executions.
    Each execution record stores input/output data, step-level results,
    current stage in the 9-stage workflow, and status.
    """
    __tablename__ = 'recipe_executions'

    id = Column(Integer, primary_key=True)
    execution_id = Column(String(255), unique=True, nullable=False, index=True)
    recipe_id = Column(Integer, ForeignKey('workflow_recipes.id', ondelete='CASCADE'), nullable=False, index=True)
    workspace_id = Column(UUID, ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=False, index=True)
    status = Column(String(50), nullable=False, default='pending', server_default='pending')
    input_data = Column(JSONB, nullable=True)
    output_data = Column(JSONB, nullable=True)
    step_results = Column(JSONB, nullable=True)
    current_stage = Column(Integer, nullable=True)
    current_step = Column(Integer, nullable=True)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime, default=func.now(), nullable=False)
    completed_at = Column(DateTime, nullable=True)
    triggered_by = Column(String(255), nullable=True)
    execution_metadata = Column(JSONB, nullable=True)
    attempt_count = Column(Integer, nullable=False, default=1, server_default='1')
    retry_of = Column(String(255), nullable=True)

    # Relationships
    recipe = relationship('WorkflowTemplate', back_populates='recipe_executions')

    def to_dict(self):
        """Convert execution to dictionary for API responses"""
        from core.utils.timestamps import utc_iso  # here: core.utils loads the settings and the logging
        return {
            'id': self.id,
            'execution_id': self.execution_id,
            'recipe_id': self.recipe_id,
            'workspace_id': str(self.workspace_id) if self.workspace_id else None,
            'status': self.status,
            'input_data': self.input_data,
            'output_data': self.output_data,
            'step_results': self.step_results,
            'current_stage': self.current_stage,
            'current_step': self.current_step,
            'error_message': self.error_message,
            'started_at': utc_iso(self.started_at),
            'completed_at': utc_iso(self.completed_at),
            'triggered_by': self.triggered_by,
            'execution_metadata': self.execution_metadata,
            'attempt_count': self.attempt_count,
            'retry_of': self.retry_of,
        }


# ===================================================================
# PRD-72: Board Tasks (Lightweight Task Board)
# ===================================================================

class BoardTask(Base):
    """
    Lightweight task board item. Tasks follow a Kanban lifecycle:
    inbox -> assigned -> in_progress -> review -> done.
    Agents pick up assigned tasks during heartbeats.
    """
    __tablename__ = 'board_tasks'

    id = Column(Integer, primary_key=True)
    workspace_id = Column(UUID, ForeignKey('workspaces.id', ondelete='CASCADE'), nullable=False, index=True)
    title = Column(String(500), nullable=False)
    description = Column(Text)
    raw_prompt = Column(Text)
    status = Column(String(20), nullable=False, default='inbox', server_default='inbox')
    priority = Column(String(10), nullable=False, default='medium', server_default='medium')
    review_mode = Column(String(10), nullable=False, default='auto', server_default='auto')
    assigned_agent_id = Column(Integer, ForeignKey('agents.id', ondelete='SET NULL'), nullable=True)
    # PRD-304 Wave 2: human owner, human reviewer, and optimistic concurrency version.
    owner_user_id = Column(Integer, ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    reviewer_user_id = Column(Integer, ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    lock_version = Column(Integer, nullable=False, default=1, server_default='1')
    created_by_type = Column(String(20), nullable=False, default='user', server_default='user')
    created_by_id = Column(String(255), nullable=True)
    parent_task_id = Column(Integer, ForeignKey('board_tasks.id', ondelete='SET NULL'), nullable=True)
    source_type = Column(String(30), nullable=False, default='user', server_default='user')
    source_id = Column(String(255), nullable=True)
    orchestration_run_id = Column(UUID(as_uuid=True), ForeignKey('orchestration_runs.id', ondelete='SET NULL'), nullable=True)
    orchestration_task_id = Column(UUID(as_uuid=True), ForeignKey('orchestration_tasks.id', ondelete='SET NULL'), nullable=True)
    tags = Column(JSONB, default=list)
    result = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    planning_data = Column(JSONB, nullable=True)
    sla_deadline = Column(DateTime(timezone=True), nullable=True)
    blocked_at = Column(DateTime(timezone=True), nullable=True)
    blocked_reason = Column(Text, nullable=True)
    attachment_ids = Column(JSONB, default=list, server_default='[]')  # PRD-127: ephemeral attachments
    # PRD-234 S1a: the session reference a ``runtime: cli`` ticket carries once a
    # CLI host claims it (host id, pre-assigned session id, attempt, provider,
    # live tool, transcript path, exit reason). NULL for every API-run ticket.
    runtime_ref = Column(JSONB, nullable=True)
    # PRD-161: dispatch lease — claim/lease/requeue so assigned work executes
    # exactly once. lease_until is the active claim's deadline (a worker holding
    # it past this is presumed crashed → the sweeper requeues); attempts is the
    # retry counter (Q41: 2 attempts then 'failed').
    lease_until = Column(DateTime(timezone=True), nullable=True)
    attempts = Column(Integer, nullable=False, default=0, server_default='0')
    # PRD-161 Q44: reviewer feedback carried into the next execution's context
    # when a task is rejected back to the same agent. Cleared once consumed.
    review_feedback = Column(Text, nullable=True)
    # PRD-161 S5: set once the SLA-breach notification has fired, so the sweeper
    # flags an overdue task exactly once instead of every tick.
    sla_breach_notified = Column(Boolean, nullable=False, default=False, server_default='false')
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    # PRD-252 R4: the ticket's number in its workspace (#0042), given on insert
    # (core/models/ticket_numbers.py). None for a mission step, which shows its
    # mission card's number and its step (#0051.3).
    workspace_seq = Column(Integer, nullable=True)

    __table_args__ = (
        Index('uq_board_tasks_workspace_seq', 'workspace_id', 'workspace_seq', unique=True,
              postgresql_where=text('workspace_seq IS NOT NULL')),
        # PRD-274 W1: an API run's Idempotency-Key files one ticket per workspace, even when two
        # requests race (api/agent_execute.py).
        Index('uq_board_tasks_api_idempotency', 'workspace_id', 'source_id', unique=True,
              postgresql_where=text("source_type = 'api' AND source_id IS NOT NULL")),
        # PRD-308 W3: at most one open investigation task per workspace + alert fingerprint.
        Index('uq_board_tasks_open_alert_fingerprint', 'workspace_id', 'source_id', unique=True,
              postgresql_where=text("source_type = 'alert' AND source_id IS NOT NULL "
                                    "AND status NOT IN ('done', 'cancelled', 'closed', 'failed')")),
        # The dispatch tick's reads across every workspace (services/board_dispatcher.py): tickets
        # to run, running or held, and late ones nobody was told about. The conditions are the queries' own.
        Index('ix_board_tasks_live', 'status', 'lease_until',
              postgresql_where=text("status IN ('assigned', 'in_progress', 'blocked')")),
        Index('ix_board_tasks_sla_due', 'sla_deadline', postgresql_where=text(
            "sla_deadline IS NOT NULL AND sla_breach_notified = false AND status NOT IN ('done', 'failed')")),
        {'extend_existing': True},
    )

    def to_dict(self):
        return {
            "id": self.id,
            "workspace_id": str(self.workspace_id) if self.workspace_id else None,
            "workspace_seq": self.workspace_seq,
            "title": self.title,
            "description": self.description,
            "raw_prompt": self.raw_prompt,
            "status": self.status,
            "priority": self.priority,
            "review_mode": self.review_mode,
            "assigned_agent_id": self.assigned_agent_id,
            "owner_user_id": self.owner_user_id,
            "reviewer_user_id": self.reviewer_user_id,
            "lock_version": self.lock_version or 1,
            "created_by_type": self.created_by_type,
            "created_by_id": self.created_by_id,
            "parent_task_id": self.parent_task_id,
            "source_type": self.source_type,
            "source_id": self.source_id,
            "orchestration_run_id": str(self.orchestration_run_id) if self.orchestration_run_id else None,
            "orchestration_task_id": str(self.orchestration_task_id) if self.orchestration_task_id else None,
            "tags": self.tags or [],
            "result": self.result,
            "error_message": self.error_message,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "planning_data": self.planning_data,
            "lease_until": self.lease_until.isoformat() if self.lease_until else None,
            "attempts": self.attempts or 0,
            "review_feedback": self.review_feedback,
            "sla_breach_notified": bool(self.sla_breach_notified),
            "sla_deadline": self.sla_deadline.isoformat() if self.sla_deadline else None,
            "blocked_at": self.blocked_at.isoformat() if self.blocked_at else None,
            "blocked_reason": self.blocked_reason,
            "attachment_ids": self.attachment_ids or [],  # PRD-127
            "runtime_ref": self.runtime_ref,  # PRD-234 S1a
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


# ---------------------------------------------------------------------------
# Blog Posts (PRD Blog Widget)
# ---------------------------------------------------------------------------

class BlogPost(BlogPostReviewColumns, Base):  # PRD-264 EUAI-08b: the review columns
    __tablename__ = "blog_posts"
    __table_args__ = (
        UniqueConstraint("workspace_id", "slug", name="uq_blog_posts_workspace_slug"),
        CheckConstraint(
            "status IN ('draft', 'scheduled', 'published', 'archived')",
            name="ck_blog_posts_status",
        ),
        {"extend_existing": True},
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    author_agent_id = Column(Integer, ForeignKey("agents.id", ondelete="SET NULL"), nullable=True)
    author_name = Column(String(255), nullable=False)
    title = Column(String(500), nullable=False)
    slug = Column(String(500), nullable=False)
    excerpt = Column(String(500), nullable=True)
    content = Column(Text, nullable=True)
    file_path = Column(String(500), nullable=True)
    cover_image_url = Column(String(1000), nullable=True)

    tags = Column(PG_ARRAY(Text), default=list)
    category = Column(String(100), nullable=True)
    status = Column(String(20), nullable=False, default="draft")

    published_at = Column(DateTime, nullable=True)
    scheduled_for = Column(DateTime, nullable=True)

    seo_title = Column(String(200), nullable=True)
    seo_description = Column(String(300), nullable=True)

    reading_time_minutes = Column(Integer, default=1)
    view_count = Column(Integer, default=0)

    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), nullable=False)

    def to_dict(self, include_content: bool = False):
        d = {
            "id": str(self.id),
            "workspace_id": str(self.workspace_id),
            "author_agent_id": self.author_agent_id,
            "author_name": self.author_name,
            "title": self.title,
            "slug": self.slug,
            "excerpt": self.excerpt,
            "file_path": self.file_path,
            "cover_image_url": self.cover_image_url,
            "tags": self.tags or [],
            "category": self.category,
            "status": self.status,
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "scheduled_for": self.scheduled_for.isoformat() if self.scheduled_for else None,
            "seo_title": self.seo_title,
            "seo_description": self.seo_description,
            "reading_time_minutes": self.reading_time_minutes,
            "view_count": self.view_count,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
        if include_content:
            d["content"] = self.content
        return d


class DigestFeedback(Base):
    """PRD-221 S10 — thumbs up/down on an Auto's Read digest.

    Keyed by the digest's ``state_hash`` (not a digest row — the digest is
    cache-only). One row per (workspace, person, state_hash): a second press
    updates it (services/digest_feedback.py). ``user_id`` is the users.id text.
    """

    __tablename__ = "digest_feedback"
    __table_args__ = (
        CheckConstraint("rating IN (-1, 1)", name="ck_digest_feedback_rating"),
        Index("ix_digest_feedback_workspace", "workspace_id"),
        {"extend_existing": True},
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(
        UUID(as_uuid=True),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id = Column(String(255), nullable=True)
    state_hash = Column(String(64), nullable=False)
    rating = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
