"""PRD-324 Wave 2: managed SaaS webhook profiles, grace-window rotation, and delivery audit receipts.

Adds ``signature_profile``, ``previous_secret_encrypted``, ``previous_secret_expires_at``, and
``event_filter`` on ``workflow_starts``, and creates ``workflow_webhook_deliveries`` with
``ON DELETE CASCADE`` on ``workspace_id`` and TTL/dedup indexes.

Revision ID: prd324_w2_saas_webhooks_20261229
Revises: track_d_multi_account_composio_bindings_20261227
Create Date: 2026-12-29
"""
from __future__ import annotations

from alembic import op

revision = "prd324_w2_saas_webhooks_20261229"
down_revision = "track_d_multi_account_composio_bindings_20261227"
branch_labels = None
depends_on = None

_ALTER_STARTS = (
    "ALTER TABLE workflow_starts ADD COLUMN IF NOT EXISTS signature_profile VARCHAR(32) NOT NULL DEFAULT 'standard_webhooks'",
    "ALTER TABLE workflow_starts ADD COLUMN IF NOT EXISTS previous_secret_encrypted TEXT",
    "ALTER TABLE workflow_starts ADD COLUMN IF NOT EXISTS previous_secret_expires_at TIMESTAMPTZ",
    "ALTER TABLE workflow_starts ADD COLUMN IF NOT EXISTS event_filter JSONB",
)

_CREATE_DELIVERIES = """
CREATE TABLE IF NOT EXISTS workflow_webhook_deliveries (
    id UUID PRIMARY KEY,
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    definition_id UUID NOT NULL REFERENCES workflow_definitions(id) ON DELETE CASCADE,
    start_id UUID REFERENCES workflow_starts(id) ON DELETE SET NULL,
    received_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    signature_profile VARCHAR(32) NOT NULL DEFAULT 'standard_webhooks',
    delivery_key TEXT,
    payload_sha256 VARCHAR(64),
    outcome VARCHAR(32) NOT NULL,
    http_status INTEGER NOT NULL,
    run_id UUID REFERENCES workflow_runs(id) ON DELETE SET NULL,
    error TEXT,
    payload_preview JSONB,
    replay_payload_encrypted TEXT,
    replayed_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ NOT NULL
)
"""

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_workflow_webhook_deliveries_ws_def_received "
    "ON workflow_webhook_deliveries (workspace_id, definition_id, received_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_workflow_webhook_deliveries_dedup "
    "ON workflow_webhook_deliveries (workspace_id, start_id, payload_sha256, received_at DESC) "
    "WHERE payload_sha256 IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS ix_workflow_webhook_deliveries_expires "
    "ON workflow_webhook_deliveries (expires_at)",
)

_DROP_COLUMNS = (
    "event_filter",
    "previous_secret_expires_at",
    "previous_secret_encrypted",
    "signature_profile",
)


def upgrade() -> None:
    for statement in (*_ALTER_STARTS, _CREATE_DELIVERIES, *_INDEXES):
        op.execute(statement)


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS workflow_webhook_deliveries")
    for col in _DROP_COLUMNS:
        op.execute(f"ALTER TABLE workflow_starts DROP COLUMN IF EXISTS {col}")
