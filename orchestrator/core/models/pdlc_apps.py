"""PDLC Apps model: connected repositories/folders and their test/check posture (PRD-321 US-101)."""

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
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

from core.database.base import Base

PDLC_LEVEL_CONNECTED = "connected"
PDLC_LEVEL_CHECKABLE = "checkable"
PDLC_LEVEL_TRACEABLE = "traceable"
PDLC_LEVEL_RELEASABLE = "releasable"
PDLC_APP_LEVELS = (
    PDLC_LEVEL_CONNECTED,
    PDLC_LEVEL_CHECKABLE,
    PDLC_LEVEL_TRACEABLE,
    PDLC_LEVEL_RELEASABLE,
)
DEFAULT_TIMEOUT_SECONDS = 600
MAX_TIMEOUT_SECONDS = 3600

_LEVELS_SQL = ", ".join(f"'{lvl}'" for lvl in PDLC_APP_LEVELS)


class PdlcApp(Base):
    """One app (a repository and folder) tracked for PDLC checks, risk, and release."""

    __tablename__ = "pdlc_apps"
    __table_args__ = (
        UniqueConstraint("workspace_id", "repository", "folder", name="uq_pdlc_apps_workspace_repo_folder"),
        Index("ix_pdlc_apps_workspace_id", "workspace_id"),
        CheckConstraint(f"level IN ({_LEVELS_SQL})", name="ck_pdlc_apps_level"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(120), nullable=False)
    repository = Column(String(200), nullable=False)
    folder = Column(String(200), nullable=False, default=".", server_default=".")
    default_branch = Column(String(120), nullable=False, default="main", server_default="main")
    setup_command = Column(Text, nullable=True)
    check_command = Column(Text, nullable=True)
    junit_report_path = Column(String(300), nullable=True)
    sandbox_image = Column(String(300), nullable=True)
    timeout_seconds = Column(Integer, nullable=False, default=DEFAULT_TIMEOUT_SECONDS, server_default=text("600"))
    owner_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    level = Column(String(32), nullable=False, default=PDLC_LEVEL_CONNECTED, server_default=PDLC_LEVEL_CONNECTED)
    allow_forks = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    package_mirror_url = Column(String(500), nullable=True)
    allow_public_registries = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    merge_enabled = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    container_build_enabled = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    dockerfile_path = Column(String(300), nullable=True)
    container_build_context = Column(String(300), nullable=True)
    container_build_command = Column(String(500), nullable=True)
    sensitive_paths = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    main_baseline = Column(JSONB, nullable=True)
    detected_config = Column(JSONB, nullable=True)
    created_by = Column(Integer, nullable=True)
    updated_by = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
