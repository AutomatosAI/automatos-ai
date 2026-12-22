"""PRD-313 US-401: how far each reader of the feed got, for the line above the log. The reader keeps its own cursor, and
nothing is given or left out because of what is here."""
from __future__ import annotations

from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func

from core.database.base import Base


class AuditFeedReader(Base):
    __tablename__ = "audit_feed_readers"

    api_key_id = Column(UUID(as_uuid=True), ForeignKey("sdk_api_keys.id", ondelete="CASCADE"), primary_key=True)
    workspace_id = Column(UUID(as_uuid=True), nullable=False)
    seal = Column(Integer, nullable=False)  # 0 before the first
    row_id = Column(Integer, nullable=True)  # how far into the seal, or none for all of it
    read_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (Index("ix_audit_feed_readers_workspace", "workspace_id"),)


__all__ = ["AuditFeedReader"]
