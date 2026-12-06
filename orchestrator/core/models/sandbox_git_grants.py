"""Durable short-lived Git Branch-Guard Proxy grants (PRD-296 Wave 1 · S1.1).

Each row stores ONLY the SHA-256 hash of an opaque ``gtok_*`` token bound to a single
workspace, task, optional sandbox session, active ``github_app`` credential, exact
``owner/repo``, and a task-bound delimiter-terminated ``allowed_branch_prefix``.
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Index, Integer, String, Uuid
from sqlalchemy.sql import func

from core.database.base import Base


class SandboxGitGrant(Base):
    """One short-lived opaque ``gtok_*`` grant for the host-side Git Branch-Guard Proxy."""

    __tablename__ = "sandbox_git_grants"
    __table_args__ = (
        Index("ix_sandbox_git_grants_workspace_task", "workspace_id", "task_id"),
        Index("ix_sandbox_git_grants_session", "session_id"),
        Index("ix_sandbox_git_grants_expires", "expires_at"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    task_id = Column(String(128), nullable=False)
    session_id = Column(String(128), nullable=True)
    credential_id = Column(Integer, ForeignKey("credentials.id", ondelete="CASCADE"), nullable=False)
    token_hash = Column(String(64), nullable=False, unique=True)
    repo = Column(String(255), nullable=False)
    allowed_branch_prefix = Column(String(255), nullable=False)
    allow_write = Column(Boolean, nullable=False, default=True)
    allow_delete = Column(Boolean, nullable=False, default=False)
    bound_source_ip = Column(String(64), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
