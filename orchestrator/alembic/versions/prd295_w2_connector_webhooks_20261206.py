"""PRD-295 Wave 2 (S2.4): add durable ``connector_webhook_events`` table.

Creates ``connector_webhook_events`` with ``UNIQUE(connection_id, delivery_id)`` so
``POST /api/connectors/webhook`` and the zero-ingress poller persist accepted deliveries
and enqueue PRD-276 processing jobs atomically in one Postgres transaction without Redis.

Idempotent: safe on databases already initialized by ``create_all`` and safe to re-run.

Revision ID: prd295_w2_connector_webhooks_20261206
Revises: prd294_w3_harness_target_slug_20261205
Create Date: 2026-12-06
"""

from __future__ import annotations

from alembic import op

revision = "prd295_w2_connector_webhooks_20261206"
down_revision = "prd294_w3_harness_target_slug_20261205"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS connector_webhook_events (
            id UUID PRIMARY KEY,
            workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            connection_id INTEGER NOT NULL REFERENCES credentials(id) ON DELETE CASCADE,
            delivery_id VARCHAR(255) NOT NULL,
            provider VARCHAR(64) NOT NULL DEFAULT 'github',
            event_type VARCHAR(128) NOT NULL DEFAULT 'unknown',
            status VARCHAR(32) NOT NULL DEFAULT 'accepted',
            payload_json JSONB NOT NULL,
            signal_json JSONB,
            error_message TEXT,
            received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            processed_at TIMESTAMPTZ,
            CONSTRAINT uq_connector_webhook_connection_delivery UNIQUE (connection_id, delivery_id)
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_connector_webhook_workspace_status
        ON connector_webhook_events (workspace_id, status)
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS connector_webhook_events")
