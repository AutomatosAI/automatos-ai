"""PRD-326 Wave 2B (US-204): Outbound-pulling Cluster Agent & signed job models.

Persists registered private-cluster agents (``pdlc_cluster_agents``) with
single-use bootstrap token hashes, rotating poll credential hashes, Ed25519 PoP
public keys, X25519 secret-encryption public keys, namespace and managed-secret
allowlists, and short-lived signed jobs (``pdlc_cluster_jobs``).

Hard security invariants:
- NEVER persists plaintext ``bootstrap_token`` or ``poll_credential`` (SHA-256 hashes only).
- ``signed_envelope`` ciphertext MUST be purged immediately upon ``completed_at`` / ``expired``.
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

from core.database.base import Base

CLUSTER_STATUS_PENDING_REGISTRATION = "pending_registration"
CLUSTER_STATUS_ONLINE = "online"
CLUSTER_STATUS_DEGRADED = "degraded"
CLUSTER_STATUS_OFFLINE = "offline"
CLUSTER_STATUS_REVOKED = "revoked"
CLUSTER_STATUSES = (
    CLUSTER_STATUS_PENDING_REGISTRATION,
    CLUSTER_STATUS_ONLINE,
    CLUSTER_STATUS_DEGRADED,
    CLUSTER_STATUS_OFFLINE,
    CLUSTER_STATUS_REVOKED,
)

CLUSTER_JOB_TYPE_DEPLOY = "deploy"
CLUSTER_JOB_TYPE_SYNC_SECRET = "sync_secret"
CLUSTER_JOB_TYPE_ROLLBACK = "rollback"
CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK = "ephemeral_sandbox_check"
CLUSTER_JOB_TYPES = (
    CLUSTER_JOB_TYPE_DEPLOY,
    CLUSTER_JOB_TYPE_SYNC_SECRET,
    CLUSTER_JOB_TYPE_ROLLBACK,
    CLUSTER_JOB_TYPE_EPHEMERAL_SANDBOX_CHECK,
)

CLUSTER_JOB_STATUS_QUEUED = "queued"
CLUSTER_JOB_STATUS_LEASED = "leased"
CLUSTER_JOB_STATUS_RUNNING = "running"
CLUSTER_JOB_STATUS_SUCCEEDED = "succeeded"
CLUSTER_JOB_STATUS_FAILED = "failed"
CLUSTER_JOB_STATUS_ROLLED_BACK = "rolled_back"
CLUSTER_JOB_STATUS_EXPIRED = "expired"
CLUSTER_JOB_STATUSES = (
    CLUSTER_JOB_STATUS_QUEUED,
    CLUSTER_JOB_STATUS_LEASED,
    CLUSTER_JOB_STATUS_RUNNING,
    CLUSTER_JOB_STATUS_SUCCEEDED,
    CLUSTER_JOB_STATUS_FAILED,
    CLUSTER_JOB_STATUS_ROLLED_BACK,
    CLUSTER_JOB_STATUS_EXPIRED,
)
CLUSTER_JOB_TERMINAL_STATUSES = frozenset({
    CLUSTER_JOB_STATUS_SUCCEEDED,
    CLUSTER_JOB_STATUS_FAILED,
    CLUSTER_JOB_STATUS_ROLLED_BACK,
    CLUSTER_JOB_STATUS_EXPIRED,
})

_CLUSTER_STATUSES_SQL = ", ".join(f"'{s}'" for s in CLUSTER_STATUSES)
_JOB_TYPES_SQL = ", ".join(f"'{t}'" for t in CLUSTER_JOB_TYPES)
_JOB_STATUSES_SQL = ", ".join(f"'{s}'" for s in CLUSTER_JOB_STATUSES)


class PdlcClusterAgent(Base):
    """Outbound-pulling private Kubernetes/k3s Cluster Agent registered to a workspace."""

    __tablename__ = "pdlc_cluster_agents"
    __table_args__ = (
        UniqueConstraint("workspace_id", "cluster_slug", name="uq_pdlc_cluster_agents_ws_slug"),
        Index("ix_pdlc_cluster_agents_workspace_id", "workspace_id"),
        CheckConstraint(f"status IN ({_CLUSTER_STATUSES_SQL})", name="ck_pdlc_cluster_agents_status"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(120), nullable=False)
    cluster_slug = Column(String(120), nullable=False)
    allowed_namespaces = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    sandbox_namespace = Column(String(120), nullable=True)
    managed_secret_names = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    key_id = Column(String(64), nullable=False, default="", server_default="")
    agent_public_key_ed25519 = Column(Text, nullable=False, default="", server_default="")
    secret_encryption_public_key_x25519 = Column(Text, nullable=False, default="", server_default="")
    bootstrap_token_hash = Column(String(64), nullable=True, unique=True)
    bootstrap_token_expires_at = Column(DateTime(timezone=True), nullable=True)
    bootstrap_token_consumed_at = Column(DateTime(timezone=True), nullable=True)
    poll_credential_hash = Column(String(64), nullable=True, unique=True)
    poll_credential_expires_at = Column(DateTime(timezone=True), nullable=True)
    status = Column(
        String(32),
        nullable=False,
        default=CLUSTER_STATUS_PENDING_REGISTRATION,
        server_default=CLUSTER_STATUS_PENDING_REGISTRATION,
    )
    agent_version = Column(String(32), nullable=True)
    last_heartbeat_at = Column(DateTime(timezone=True), nullable=True)
    capabilities = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    created_by = Column(Integer, nullable=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class PdlcClusterJob(Base):
    """Short-lived signed control-plane job polled by a Cluster Agent."""

    __tablename__ = "pdlc_cluster_jobs"
    __table_args__ = (
        Index("ix_pdlc_cluster_jobs_workspace_id", "workspace_id"),
        Index("ix_pdlc_cluster_jobs_cluster_agent_id", "cluster_agent_id"),
        Index("ix_pdlc_cluster_jobs_promotion_id", "promotion_id"),
        Index("ix_pdlc_cluster_jobs_agent_status", "cluster_agent_id", "status"),
        CheckConstraint(f"job_type IN ({_JOB_TYPES_SQL})", name="ck_pdlc_cluster_jobs_job_type"),
        CheckConstraint(f"status IN ({_JOB_STATUSES_SQL})", name="ck_pdlc_cluster_jobs_status"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    cluster_agent_id = Column(
        Uuid(as_uuid=True), ForeignKey("pdlc_cluster_agents.id", ondelete="CASCADE"), nullable=False,
    )
    promotion_id = Column(
        Uuid(as_uuid=True), ForeignKey("pdlc_environment_promotions.id", ondelete="SET NULL"), nullable=True,
    )
    job_type = Column(String(32), nullable=False)
    target_namespace = Column(String(120), nullable=False)
    key_id = Column(String(64), nullable=False)
    nonce = Column(String(64), nullable=False, unique=True)
    signed_envelope = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    status = Column(
        String(32),
        nullable=False,
        default=CLUSTER_JOB_STATUS_QUEUED,
        server_default=CLUSTER_JOB_STATUS_QUEUED,
    )
    leased_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    result_summary = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
