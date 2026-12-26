"""PDLC Release and Incident Link models (PRD-321 Wave 3: release provenance & after-release traceability)."""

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
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

from core.database.base import Base

RELEASE_STATUS_PENDING = "pending"
RELEASE_STATUS_VERIFYING = "verifying"
RELEASE_STATUS_AWAITING_APPROVAL = "awaiting_approval"
RELEASE_STATUS_RELEASING = "releasing"
RELEASE_STATUS_RELEASED = "released"
RELEASE_STATUS_WATCHING = "watching"
RELEASE_STATUS_FAILED = "failed"
RELEASE_STATUS_ROLLED_BACK = "rolled_back"
PDLC_RELEASE_STATUSES = (
    RELEASE_STATUS_PENDING,
    RELEASE_STATUS_VERIFYING,
    RELEASE_STATUS_AWAITING_APPROVAL,
    RELEASE_STATUS_RELEASING,
    RELEASE_STATUS_RELEASED,
    RELEASE_STATUS_WATCHING,
    RELEASE_STATUS_FAILED,
    RELEASE_STATUS_ROLLED_BACK,
)
_RELEASE_STATUSES_SQL = ", ".join(f"'{s}'" for s in PDLC_RELEASE_STATUSES)

INCIDENT_LINK_KIND_AUTO = "auto"
INCIDENT_LINK_KIND_MANUAL = "manual"
PDLC_INCIDENT_LINK_KINDS = (
    INCIDENT_LINK_KIND_AUTO,
    INCIDENT_LINK_KIND_MANUAL,
)
_INCIDENT_LINK_KINDS_SQL = ", ".join(f"'{k}'" for k in PDLC_INCIDENT_LINK_KINDS)


class PdlcRelease(Base):
    """One verified artifact release for a PDLC app, linked to its source change run and signed proposals."""

    __tablename__ = "pdlc_releases"
    __table_args__ = (
        CheckConstraint(f"status IN ({_RELEASE_STATUSES_SQL})", name="ck_pdlc_releases_status"),
        Index("ix_pdlc_releases_ws_app_created", "workspace_id", "app_id", "created_at"),
        Index("ix_pdlc_releases_ws_source_run", "workspace_id", "source_run_id"),
        Index("ix_pdlc_releases_ws_release_run", "workspace_id", "release_run_id"),
        Index("ix_pdlc_releases_ws_change_proposal", "workspace_id", "change_proposal_id"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    app_id = Column(Uuid(as_uuid=True), ForeignKey("pdlc_apps.id", ondelete="CASCADE"), nullable=False)
    source_run_id = Column(Uuid(as_uuid=True), ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True)
    release_run_id = Column(Uuid(as_uuid=True), ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True)
    change_proposal_id = Column(Uuid(as_uuid=True), ForeignKey("change_proposals.id", ondelete="SET NULL"), nullable=True)
    rollback_proposal_id = Column(Uuid(as_uuid=True), ForeignKey("change_proposals.id", ondelete="SET NULL"), nullable=True)
    commit_sha = Column(String(64), nullable=False)
    image_digest = Column(String(128), nullable=False)
    image_ref = Column(String(500), nullable=True)
    provenance_verified = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    provenance_summary = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    status = Column(
        String(32),
        nullable=False,
        default=RELEASE_STATUS_PENDING,
        server_default=RELEASE_STATUS_PENDING,
    )
    released_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    released_at = Column(DateTime(timezone=True), nullable=True)
    rolled_back_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class PdlcIncidentLink(Base):
    """Links a PDLC release to an incident room or board ticket (auto-matched or manual)."""

    __tablename__ = "pdlc_incident_links"
    __table_args__ = (
        CheckConstraint(f"link_kind IN ({_INCIDENT_LINK_KINDS_SQL})", name="ck_pdlc_incident_links_kind"),
        CheckConstraint(
            "incident_room_id IS NOT NULL OR incident_task_id IS NOT NULL",
            name="ck_pdlc_incident_links_target",
        ),
        Index(
            "uq_pdlc_incident_links_ws_release_room",
            "workspace_id",
            "release_id",
            "incident_room_id",
            unique=True,
            postgresql_where=text("incident_room_id IS NOT NULL"),
        ),
        Index(
            "uq_pdlc_incident_links_ws_release_task",
            "workspace_id",
            "release_id",
            "incident_task_id",
            unique=True,
            postgresql_where=text("incident_task_id IS NOT NULL"),
        ),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    release_id = Column(Uuid(as_uuid=True), ForeignKey("pdlc_releases.id", ondelete="CASCADE"), nullable=False)
    source_run_id = Column(Uuid(as_uuid=True), ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True)
    incident_room_id = Column(Uuid(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=True)
    incident_task_id = Column(Integer, ForeignKey("board_tasks.id", ondelete="CASCADE"), nullable=True)
    link_kind = Column(
        String(16),
        nullable=False,
        default=INCIDENT_LINK_KIND_MANUAL,
        server_default=INCIDENT_LINK_KIND_MANUAL,
    )
    match_reason = Column(String(500), nullable=True)
    linked_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
