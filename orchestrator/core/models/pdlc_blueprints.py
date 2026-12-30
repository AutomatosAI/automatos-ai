"""PRD-326 Wave 2A (US-201): Cross-island Automation Blueprint model.

Persists sanitized ``automation_blueprint@1`` artifacts linking a PDLC app,
locked ``living_spec@1`` Deliverable, workflow run, companion deterministic
``PRD-324`` workflows, non-secret HMAC fingerprint metadata, and the unified
pre-prod ``ApprovalGrant`` (``SUBJECT_PDLC_BLUEPRINT``).

Hard security invariant: NEVER stores plaintext HMAC secrets or raw email
allowlists in any column.
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, String, Text, Uuid, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

from core.database.base import Base

BLUEPRINT_STATUS_DRAFT = "draft"
BLUEPRINT_STATUS_STAGED = "staged"
BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL = "awaiting_prod_approval"
BLUEPRINT_STATUS_ACTIVE = "active"
BLUEPRINT_STATUS_SUPERSEDED = "superseded"
BLUEPRINT_STATUS_FAILED = "failed"
BLUEPRINT_STATUSES = (
    BLUEPRINT_STATUS_DRAFT,
    BLUEPRINT_STATUS_STAGED,
    BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL,
    BLUEPRINT_STATUS_ACTIVE,
    BLUEPRINT_STATUS_SUPERSEDED,
    BLUEPRINT_STATUS_FAILED,
)

SECRET_DELIVERY_EXTERNAL_SECRETS = "external_secrets"
SECRET_DELIVERY_SEALED_SECRETS = "sealed_secrets"
SECRET_DELIVERY_CLUSTER_AGENT = "cluster_agent"
SECRET_DELIVERY_MODES = (
    SECRET_DELIVERY_EXTERNAL_SECRETS,
    SECRET_DELIVERY_SEALED_SECRETS,
    SECRET_DELIVERY_CLUSTER_AGENT,
)

_STATUSES_SQL = ", ".join(f"'{s}'" for s in BLUEPRINT_STATUSES)


class PdlcAutomationBlueprint(Base):
    """Sanitized cross-island automation blueprint for a PDLC app change."""

    __tablename__ = "pdlc_automation_blueprints"
    __table_args__ = (
        Index("ix_pdlc_automation_blueprints_workspace_id", "workspace_id"),
        Index("ix_pdlc_automation_blueprints_app_id", "app_id"),
        Index("ix_pdlc_automation_blueprints_source_run_id", "source_run_id"),
        CheckConstraint(f"status IN ({_STATUSES_SQL})", name="ck_pdlc_automation_blueprints_status"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    app_id = Column(Uuid(as_uuid=True), ForeignKey("pdlc_apps.id", ondelete="CASCADE"), nullable=False)
    spec_deliverable_id = Column(Uuid(as_uuid=True), nullable=True)
    source_run_id = Column(Uuid(as_uuid=True), ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True)
    trigger_event = Column(String(120), nullable=False)
    webhook_profile = Column(String(32), nullable=False, default="ddef_hmac", server_default="ddef_hmac")
    blueprint_yaml = Column(Text, nullable=False)
    companion_workflow_ids = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    secret_metadata = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    prod_approval_grant_id = Column(Integer, ForeignKey("approval_grants.id", ondelete="SET NULL"), nullable=True)
    digest_sha256 = Column(String(64), nullable=False)
    status = Column(
        String(32), nullable=False, default=BLUEPRINT_STATUS_DRAFT, server_default=BLUEPRINT_STATUS_DRAFT,
    )
    created_by = Column(Integer, nullable=True)
    staged_by = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
