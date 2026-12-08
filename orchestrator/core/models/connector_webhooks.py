"""Durable inbound connector webhook events table (PRD-295 Wave 2 · S2.4).

Persisted atomically in Postgres alongside a PRD-276 ``connectors.process_webhook`` job BEFORE
returning ``202 Accepted`` so delivery retries are never dropped and Redis cache maintenance
never causes 503s.
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint, Uuid
from sqlalchemy.sql import func

from core.database.base import Base

STATUS_ACCEPTED = "accepted"
STATUS_PROCESSED = "processed"
STATUS_FAILED = "failed"


class ConnectorWebhookEvent(Base):
    """One accepted external webhook or reconciled/polled connector event."""

    __tablename__ = "connector_webhook_events"
    __table_args__ = (
        UniqueConstraint("connection_id", "delivery_id", name="uq_connector_webhook_connection_delivery"),
        Index("ix_connector_webhook_workspace_status", "workspace_id", "status"),
        {"extend_existing": True},
    )

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    connection_id = Column(Integer, ForeignKey("credentials.id", ondelete="CASCADE"), nullable=False)
    delivery_id = Column(String(255), nullable=False)
    provider = Column(String(64), nullable=False, default="github")
    event_type = Column(String(128), nullable=False, default="unknown")
    status = Column(String(32), nullable=False, default=STATUS_ACCEPTED)
    payload_json = Column(JSON, nullable=False)
    signal_json = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    received_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    processed_at = Column(DateTime(timezone=True), nullable=True)
