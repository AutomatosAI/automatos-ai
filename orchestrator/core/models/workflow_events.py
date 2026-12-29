"""PRD-324 Wave 3: durable event bridge outbox, mid-flow signal waiters/buffer, and signed signal endpoints.

All four tables carry ``ON DELETE CASCADE`` on ``workspace_id`` and are classified ``not_moved`` in
``services/workspace_move/table_map.py``. The Alembic revision ``prd324_w3_event_bridge_20261229``
declares the same schema.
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
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.sql import func

from core.database.base import Base

OUTBOX_PENDING = "pending"
OUTBOX_PROCESSED = "processed"
OUTBOX_DEAD_LETTER = "dead_letter"
OUTBOX_STATES = (OUTBOX_PENDING, OUTBOX_PROCESSED, OUTBOX_DEAD_LETTER)

WAITER_WAITING = "waiting"
WAITER_CLAIMED = "claimed"
WAITER_DELIVERED = "delivered"
WAITER_STATES = (WAITER_WAITING, WAITER_CLAIMED, WAITER_DELIVERED)

_OUTBOX_CHECK = f"status IN ({', '.join(repr(s) for s in OUTBOX_STATES)})"
_WAITER_CHECK = f"status IN ({', '.join(repr(s) for s in WAITER_STATES)})"


class WorkflowEventOutbox(Base):
    """Durable Postgres outbox for normalized ``WorkflowEvent`` envelopes (SKIP LOCKED drainers)."""

    __tablename__ = "workflow_event_outbox"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    source = Column(String(32), nullable=False)
    connection_key = Column(String(128), nullable=True)
    event_type = Column(String(255), nullable=False)
    delivery_id = Column(String(255), nullable=False)
    correlation_key = Column(String(200), nullable=True)
    severity = Column(String(32), nullable=True)
    payload = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    received_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    status = Column(String(24), nullable=False, default=OUTBOX_PENDING, server_default=OUTBOX_PENDING)
    attempts = Column(Integer, nullable=False, default=0, server_default="0")
    next_attempt_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    last_error = Column(Text, nullable=True)
    processed_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("workspace_id", "source", "delivery_id", name="uq_workflow_event_outbox_dedup"),
        CheckConstraint(_OUTBOX_CHECK, name="ck_workflow_event_outbox_status"),
        Index(
            "ix_workflow_event_outbox_pending",
            "next_attempt_at",
            postgresql_where=text("status = 'pending'"),
        ),
        Index("ix_workflow_event_outbox_ws_event", "workspace_id", "event_type"),
        Index("ix_workflow_event_outbox_expires", "expires_at", postgresql_where=text("expires_at IS NOT NULL")),
    )


class WorkflowSignalWaiter(Base):
    """Active/claimed/delivered waiter row for a mid-flow ``wait_for_signal`` step."""

    __tablename__ = "workflow_signal_waiters"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    run_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_runs.id", ondelete="CASCADE"), nullable=False)
    step_id = Column(String(160), nullable=False)
    source = Column(String(32), nullable=False)
    event_type = Column(String(255), nullable=False)
    correlation_key = Column(String(200), nullable=False)
    status = Column(String(24), nullable=False, default=WAITER_WAITING, server_default=WAITER_WAITING)
    payload = Column(JSONB(none_as_null=True), nullable=True)
    claimed_at = Column(DateTime(timezone=True), nullable=True)
    delivered_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("run_id", "step_id", name="uq_workflow_signal_waiters_run_step"),
        CheckConstraint(_WAITER_CHECK, name="ck_workflow_signal_waiters_status"),
        Index(
            "ix_workflow_signal_waiters_match",
            "workspace_id",
            "event_type",
            "correlation_key",
            "created_at",
            postgresql_where=text("status = 'waiting'"),
        ),
        Index(
            "ix_workflow_signal_waiters_claimed",
            "claimed_at",
            postgresql_where=text("status = 'claimed'"),
        ),
        Index(
            "ix_workflow_signal_waiters_expires",
            "expires_at",
            postgresql_where=text("status = 'waiting'"),
        ),
    )


class WorkflowSignalBuffer(Base):
    """TTL-capped early-arrival signal buffer (max 500 active rows per workspace)."""

    __tablename__ = "workflow_signal_buffer"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    source = Column(String(32), nullable=False)
    event_type = Column(String(255), nullable=False)
    correlation_key = Column(String(200), nullable=False)
    delivery_id = Column(String(255), nullable=True)
    payload = Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    received_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    consumed_at = Column(DateTime(timezone=True), nullable=True)
    consumed_by_run_id = Column(PGUUID(as_uuid=True), ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index(
            "ix_workflow_signal_buffer_match",
            "workspace_id",
            "event_type",
            "correlation_key",
            "received_at",
            postgresql_where=text("consumed_at IS NULL"),
        ),
        Index(
            "ix_workflow_signal_buffer_ws_expires",
            "workspace_id",
            "expires_at",
            postgresql_where=text("consumed_at IS NULL"),
        ),
    )


class WorkflowSignalEndpoint(Base):
    """Admin-provisioned signed callback endpoint for custom mid-flow ``wait_for_signal`` senders."""

    __tablename__ = "workflow_signal_endpoints"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    event_type = Column(String(255), nullable=False)
    signature_profile = Column(String(32), nullable=False, default="standard_webhooks", server_default="standard_webhooks")
    secret_encrypted = Column(Text, nullable=True)
    correlation_key_path = Column(String(255), nullable=True)
    correlation_key_header = Column(String(128), nullable=True)
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    disabled_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index(
            "ix_workflow_signal_endpoints_ws_event",
            "workspace_id",
            "event_type",
            postgresql_where=text("disabled_at IS NULL"),
        ),
    )


__all__ = [
    "OUTBOX_DEAD_LETTER",
    "OUTBOX_PENDING",
    "OUTBOX_PROCESSED",
    "OUTBOX_STATES",
    "WAITER_CLAIMED",
    "WAITER_DELIVERED",
    "WAITER_STATES",
    "WAITER_WAITING",
    "WorkflowEventOutbox",
    "WorkflowSignalBuffer",
    "WorkflowSignalEndpoint",
    "WorkflowSignalWaiter",
]
