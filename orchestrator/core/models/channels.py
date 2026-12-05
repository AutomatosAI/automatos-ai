"""
Channel Connection Model (PRD-55 US-019)
==========================================
Stores per-workspace channel connections (Telegram, Slack, Discord, etc.)
with encrypted credentials and optional default agent routing.
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import Boolean, Column, DateTime, Integer, String
from sqlalchemy.dialects.postgresql import JSON, UUID as PGUUID
from sqlalchemy.sql import func

from core.database.base import Base
from core.models.secret_set import SecretSetColumns


class ChannelConnection(SecretSetColumns, Base):
    """A workspace's connection to one messaging platform.

    PRD-293 US-210: ``set_at`` and ``set_by`` (``SecretSetColumns``) say when a person last set the
    channel's credentials (its ``config``) and who. US-209: ``last_test_at`` and ``last_test_ok`` are the
    time and outcome of the last Test (``POST /api/channels/{id}/test``); empty until one runs.
    """

    __tablename__ = "channel_connections"
    __table_args__ = {"extend_existing": True}

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), nullable=False, index=True)
    platform = Column(String(50), nullable=False)  # telegram, slack, discord
    # Credentials + settings. PRD-225 US-006 adds ``trigger_mode``
    # ('strict' | 'communication_only' | 'allow_all', default strict) here —
    # the ingress trust gate reads it; no new column (services/ingress_gate.py).
    config = Column(JSON, server_default="{}")
    # A plain string default is rendered as a quoted literal: the word alone, never its quotes.
    status = Column(String(20), server_default="inactive")  # active, inactive, error
    # PRD-008-A.4: per-channel connectivity mode ('webhook' | 'polling')
    # and the URL the platform POSTs inbound traffic to (when in
    # webhook mode). ``last_verified`` is updated whenever the driver's
    # verify() returns ok; ``last_error`` carries the most recent
    # failure reason so the dashboard can surface it without log diving.
    mode = Column(String(20), nullable=False, server_default="webhook")
    webhook_url = Column(String, nullable=True)
    last_verified = Column(DateTime(timezone=True), nullable=True)
    last_error = Column(String, nullable=True)
    metadata_ = Column("metadata", JSON, server_default="{}")
    default_agent_id = Column(Integer, nullable=True)  # US-027: default routing
    message_count = Column(Integer, server_default="0")
    last_activity_at = Column(DateTime, nullable=True)
    last_test_at = Column(DateTime(timezone=True), nullable=True)
    last_test_ok = Column(Boolean, nullable=True)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())

    def __repr__(self) -> str:
        return (
            f"<ChannelConnection id={self.id} platform={self.platform!r} "
            f"workspace={self.workspace_id} status={self.status!r}>"
        )
