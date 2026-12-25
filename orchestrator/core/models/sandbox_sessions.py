"""Durable ledger of ephemeral coding sandbox sessions (PRD-296 Wave 2 · S2.1)."""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Index, Integer, String, Uuid
from sqlalchemy.sql import func

from core.database.base import Base

STATUS_PROVISIONING = "provisioning"
STATUS_ACTIVE = "active"
STATUS_DESTROYING = "destroying"
STATUS_DESTROYED = "destroyed"
STATUS_EXPIRED = "expired"
STATUS_FAILED = "failed"

OWNER_KIND_AGENT = "agent"
OWNER_KIND_WORKFLOW_CHECK = "workflow_check"
OWNER_KIND_APP_BASELINE = "app_baseline"
OWNER_KIND_WORKFLOW_AGENT = "workflow_agent"
NON_AGENT_OWNER_KINDS = (
    OWNER_KIND_WORKFLOW_CHECK,
    OWNER_KIND_APP_BASELINE,
    OWNER_KIND_WORKFLOW_AGENT,
)
ALLOWED_OWNER_KINDS = (
    OWNER_KIND_AGENT,
    OWNER_KIND_WORKFLOW_CHECK,
    OWNER_KIND_APP_BASELINE,
    OWNER_KIND_WORKFLOW_AGENT,
)


class SandboxSession(Base):
    """One ephemeral coding sandbox session tracked for quotas, auditing, and reaping."""

    __tablename__ = "sandbox_sessions"
    __table_args__ = (
        Index("ix_sandbox_sessions_workspace_status", "workspace_id", "status"),
        Index("ix_sandbox_sessions_expires", "status", "expires_at"),
        Index("ix_sandbox_sessions_workflow_run", "workflow_run_id"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    task_id = Column(String(128), nullable=False)
    agent_id = Column(Integer, nullable=True)
    user_id = Column(String(128), nullable=True)
    driver = Column(String(64), nullable=False)
    external_ref = Column(String(255), nullable=True)
    status = Column(String(32), nullable=False, default=STATUS_ACTIVE)
    git_grant_id = Column(String(64), nullable=True)
    credential_id = Column(Integer, nullable=True)
    allow_write = Column(Boolean, nullable=False, default=True)
    repo = Column(String(255), nullable=True)
    branch_prefix = Column(String(255), nullable=True)
    image_ref = Column(String(255), nullable=False)
    egress_mode = Column(String(32), nullable=False, default="proxy_only")
    source_ip = Column(String(64), nullable=True)
    workflow_run_id = Column(Uuid(as_uuid=True), nullable=True)
    owner_kind = Column(String(32), nullable=False, default=OWNER_KIND_AGENT, server_default=OWNER_KIND_AGENT)
    active_exec_job_id = Column(String(80), nullable=True)
    checked_commit = Column(String(40), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    expires_at = Column(DateTime(timezone=True), nullable=False)
    destroyed_at = Column(DateTime(timezone=True), nullable=True)
