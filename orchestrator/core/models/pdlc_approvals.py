"""PDLC approval policy and workspace GitHub account links (PRD-321 US-107)."""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.sql import func

from core.database.base import Base

APPROVAL_POLICY_SEPARATE = "separate"
APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE = "separate_when_sensitive"
APPROVAL_POLICY_FLEXIBLE = "flexible"
PDLC_APPROVAL_POLICIES = (
    APPROVAL_POLICY_SEPARATE,
    APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE,
    APPROVAL_POLICY_FLEXIBLE,
)

_POLICIES_SQL = ", ".join(f"'{p}'" for p in PDLC_APPROVAL_POLICIES)


class PdlcApprovalSetting(Base):
    """Per-workspace PDLC approval separation policy (PRD-321 §4.4, D2/D3)."""

    __tablename__ = "pdlc_approval_settings"
    __table_args__ = (
        CheckConstraint(f"policy IN ({_POLICIES_SQL})", name="ck_pdlc_approval_settings_policy"),
        {"extend_existing": True},
    )

    workspace_id = Column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True,
    )
    policy = Column(String(32), nullable=False)
    updated_by = Column(Integer, nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class UserGithubLink(Base):
    """Links an Automatos workspace member to their own GitHub login (PRD-321 US-107)."""

    __tablename__ = "user_github_links"
    __table_args__ = (
        UniqueConstraint("workspace_id", "user_id", name="uq_user_github_links_workspace_user"),
        UniqueConstraint("workspace_id", "github_login", name="uq_user_github_links_workspace_login"),
        Index("ix_user_github_links_workspace_id", "workspace_id"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    github_login = Column(String(100), nullable=False)
    github_user_id = Column(BigInteger, nullable=True)
    verified_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
