"""PRD-328 Wave 2: Persisted ATIF v2.0 trajectory metadata index model."""
from __future__ import annotations

from uuid import uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    false,
    func,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID

from core.database.base import Base


class TrajectoryRecord(Base):
    """Metadata index row for a persisted redacted ATIF v2.0 `.atif.jsonl` trajectory."""

    __tablename__ = "trajectories"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(
        PGUUID(as_uuid=True),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_kind = Column(String(32), nullable=False)
    source_id = Column(String(128), nullable=True)
    source_runtime = Column(String(64), nullable=False, default="automatos", server_default="automatos")
    status = Column(String(32), nullable=False, default="completed", server_default="completed")
    title = Column(String(255), nullable=False, default="", server_default="")
    otel_trace_id = Column(String(64), nullable=True)
    trajectory_sha256 = Column(String(64), nullable=False)
    storage_key = Column(String(512), nullable=True)
    inline_jsonl = Column(Text, nullable=True)
    blob_digests = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    step_count = Column(Integer, nullable=False, default=0, server_default="0")
    action_count = Column(Integer, nullable=False, default=0, server_default="0")
    failed_action_count = Column(Integer, nullable=False, default=0, server_default="0")
    canonical_action_count = Column(Integer, nullable=False, default=0, server_default="0")
    input_tokens = Column(BigInteger, nullable=False, default=0, server_default="0")
    output_tokens = Column(BigInteger, nullable=False, default=0, server_default="0")
    estimated_cost_usd = Column(Float, nullable=False, default=0.0, server_default="0")
    interrupted_actions = Column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    pii_redacted = Column(Boolean, nullable=False, default=True, server_default=true())
    created_by = Column(PGUUID(as_uuid=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    expires_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_trajectories_workspace_created", "workspace_id", "created_at"),
        Index("ix_trajectories_workspace_source", "workspace_id", "source_kind", "source_id"),
        Index("ix_trajectories_expires_at", "expires_at"),
        Index("ix_trajectories_created_by", "created_by"),
    )


# Silence unused import warning when only true() is referenced
_ = false
