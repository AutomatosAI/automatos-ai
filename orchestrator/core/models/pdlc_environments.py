"""PRD-326 Wave 1 (US-102): PDLC app environments & promotion history models.

Stores ordered per-app promotion stages (``dev`` -> ``stg`` -> ``prod``) with
guardrail modes (``sandbox`` | ``allowlist`` | ``live``), non-secret deploy
bridge configuration (``gitops_pr`` | ``cluster_agent`` | ``custom_executor``),
and promotion history linked to workflow runs, releases, and ``ApprovalGrant`` rows.
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

from core.database.base import Base

ENV_PRESET_THREE_STAGE_K8S = "three_stage_k8s"
ENV_PRESET_SINGLE_STAGE = "single_stage"
ENV_PRESET_CUSTOM = "custom"
ENV_PRESETS = (
    ENV_PRESET_THREE_STAGE_K8S,
    ENV_PRESET_SINGLE_STAGE,
    ENV_PRESET_CUSTOM,
)

GUARDRAIL_SANDBOX = "sandbox"
GUARDRAIL_ALLOWLIST = "allowlist"
GUARDRAIL_LIVE = "live"
GUARDRAIL_MODES = (
    GUARDRAIL_SANDBOX,
    GUARDRAIL_ALLOWLIST,
    GUARDRAIL_LIVE,
)

BRIDGE_MODE_GITOPS_PR = "gitops_pr"
BRIDGE_MODE_CLUSTER_AGENT = "cluster_agent"
BRIDGE_MODE_CUSTOM_EXECUTOR = "custom_executor"
DEPLOY_BRIDGE_MODES = (
    BRIDGE_MODE_GITOPS_PR,
    BRIDGE_MODE_CLUSTER_AGENT,
    BRIDGE_MODE_CUSTOM_EXECUTOR,
)

ENV_STATUS_CONFIGURED = "configured"
ENV_STATUS_DEPLOYING = "deploying"
ENV_STATUS_LIVE = "live"
ENV_STATUS_DEGRADED = "degraded"
ENV_STATUS_FAILED = "failed"
ENV_STATUS_ARCHIVED = "archived"
ENV_STATUSES = (
    ENV_STATUS_CONFIGURED,
    ENV_STATUS_DEPLOYING,
    ENV_STATUS_LIVE,
    ENV_STATUS_DEGRADED,
    ENV_STATUS_FAILED,
    ENV_STATUS_ARCHIVED,
)

PROMOTION_STATUS_PENDING = "pending"
PROMOTION_STATUS_AWAITING_APPROVAL = "awaiting_approval"
PROMOTION_STATUS_PR_OPENED = "pr_opened"
PROMOTION_STATUS_DEPLOYING = "deploying"
PROMOTION_STATUS_VERIFYING = "verifying"
PROMOTION_STATUS_LIVE = "live"
PROMOTION_STATUS_FAILED = "failed"
PROMOTION_STATUS_ROLLED_BACK = "rolled_back"
PROMOTION_STATUSES = (
    PROMOTION_STATUS_PENDING,
    PROMOTION_STATUS_AWAITING_APPROVAL,
    PROMOTION_STATUS_PR_OPENED,
    PROMOTION_STATUS_DEPLOYING,
    PROMOTION_STATUS_VERIFYING,
    PROMOTION_STATUS_LIVE,
    PROMOTION_STATUS_FAILED,
    PROMOTION_STATUS_ROLLED_BACK,
)

_GUARDRAILS_SQL = ", ".join(f"'{g}'" for g in GUARDRAIL_MODES)
_BRIDGES_SQL = ", ".join(f"'{b}'" for b in DEPLOY_BRIDGE_MODES)
_PROMO_STATUSES_SQL = ", ".join(f"'{s}'" for s in PROMOTION_STATUSES)


class PdlcAppEnvironment(Base):
    """One ordered deployment stage (for example ``dev``, ``stg``, or ``prod``) for a PDLC app."""

    __tablename__ = "pdlc_app_environments"
    __table_args__ = (
        UniqueConstraint("workspace_id", "app_id", "env_name", name="uq_pdlc_app_envs_ws_app_name"),
        Index("ix_pdlc_app_environments_workspace_id", "workspace_id"),
        Index("ix_pdlc_app_environments_app_id", "app_id"),
        CheckConstraint(f"guardrail_mode IN ({_GUARDRAILS_SQL})", name="ck_pdlc_app_envs_guardrail_mode"),
        CheckConstraint(f"deploy_bridge_mode IN ({_BRIDGES_SQL})", name="ck_pdlc_app_envs_bridge_mode"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    app_id = Column(Uuid(as_uuid=True), ForeignKey("pdlc_apps.id", ondelete="CASCADE"), nullable=False)
    env_name = Column(String(32), nullable=False)
    stage_order = Column(Integer, nullable=False, default=1, server_default=text("1"))
    namespace = Column(String(120), nullable=False)
    guardrail_mode = Column(String(32), nullable=False, default=GUARDRAIL_SANDBOX, server_default=GUARDRAIL_SANDBOX)
    require_human_approval = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    replicas = Column(Integer, nullable=False, default=1, server_default=text("1"))
    deploy_bridge_mode = Column(
        String(32), nullable=False, default=BRIDGE_MODE_GITOPS_PR, server_default=BRIDGE_MODE_GITOPS_PR,
    )
    bridge_config = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    network_policy_egress_hosts = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    resource_quota = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    last_deployed_digest = Column(String(128), nullable=True)
    last_release_id = Column(Uuid(as_uuid=True), ForeignKey("pdlc_releases.id", ondelete="SET NULL"), nullable=True)
    status = Column(String(32), nullable=False, default=ENV_STATUS_CONFIGURED, server_default=ENV_STATUS_CONFIGURED)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class PdlcEnvironmentPromotion(Base):
    """Auditable promotion attempt of an attested image digest into a PDLC app environment."""

    __tablename__ = "pdlc_environment_promotions"
    __table_args__ = (
        Index("ix_pdlc_env_promotions_workspace_id", "workspace_id"),
        Index("ix_pdlc_env_promotions_app_id", "app_id"),
        Index("ix_pdlc_env_promotions_env_id", "environment_id"),
        Index("ix_pdlc_env_promotions_source_run_id", "source_run_id"),
        CheckConstraint(f"status IN ({_PROMO_STATUSES_SQL})", name="ck_pdlc_env_promotions_status"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    app_id = Column(Uuid(as_uuid=True), ForeignKey("pdlc_apps.id", ondelete="CASCADE"), nullable=False)
    environment_id = Column(
        Uuid(as_uuid=True), ForeignKey("pdlc_app_environments.id", ondelete="CASCADE"), nullable=False,
    )
    source_run_id = Column(
        Uuid(as_uuid=True), ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True,
    )
    release_id = Column(
        Uuid(as_uuid=True), ForeignKey("pdlc_releases.id", ondelete="SET NULL"), nullable=True,
    )
    blueprint_id = Column(Uuid(as_uuid=True), nullable=True)
    image_digest = Column(String(128), nullable=False)
    commit_sha = Column(String(64), nullable=False)
    approval_grant_id = Column(
        Integer, ForeignKey("approval_grants.id", ondelete="SET NULL"), nullable=True,
    )
    gitops_pr_url = Column(String(512), nullable=True)
    gitops_pr_number = Column(Integer, nullable=True)
    cluster_job_id = Column(Uuid(as_uuid=True), nullable=True)
    status = Column(
        String(32), nullable=False, default=PROMOTION_STATUS_PENDING, server_default=PROMOTION_STATUS_PENDING,
    )
    health_summary = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    promoted_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
