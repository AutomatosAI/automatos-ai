"""PRD-324 Wave 3: unified event bridge outbox, signal waiters/buffer/endpoints, and Stage 1 alert indexes.

Creates ``workflow_event_outbox``, ``workflow_signal_waiters``, ``workflow_signal_buffer``, and
``workflow_signal_endpoints`` with ``ON DELETE CASCADE`` on ``workspace_id``.

Stage 1 expand/contract on ``infrastructure_alerts``: adds partial unique indexes
``(workspace_id, fingerprint, starts_at) WHERE workspace_id IS NOT NULL`` and
``(fingerprint, starts_at) WHERE workspace_id IS NULL`` via ``CONCURRENTLY`` while keeping the
legacy ``UNIQUE(fingerprint, starts_at)`` constraint intact. Also adds a ``CONCURRENTLY``
composite index on ``composio_actions_cache(app_name, lower(action_slug))``.

Revision ID: prd324_w3_event_bridge_20261229
Revises: prd324_w2_saas_webhooks_20261229
Create Date: 2026-12-29
"""
from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "prd324_w3_event_bridge_20261229"
down_revision = "prd324_w2_saas_webhooks_20261229"
branch_labels = None
depends_on = None

_CREATE_TABLES = (
    """
    CREATE TABLE IF NOT EXISTS workflow_event_outbox (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        source VARCHAR(32) NOT NULL,
        connection_key VARCHAR(128),
        event_type VARCHAR(255) NOT NULL,
        delivery_id VARCHAR(255) NOT NULL,
        correlation_key VARCHAR(200),
        severity VARCHAR(32),
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        received_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        status VARCHAR(24) NOT NULL DEFAULT 'pending',
        attempts INTEGER NOT NULL DEFAULT 0,
        next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_error TEXT,
        processed_at TIMESTAMPTZ,
        expires_at TIMESTAMPTZ,
        CONSTRAINT uq_workflow_event_outbox_dedup UNIQUE (workspace_id, source, delivery_id),
        CONSTRAINT ck_workflow_event_outbox_status CHECK (status IN ('pending', 'processed', 'dead_letter'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_signal_waiters (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        run_id UUID NOT NULL REFERENCES workflow_runs(id) ON DELETE CASCADE,
        step_id VARCHAR(160) NOT NULL,
        source VARCHAR(32) NOT NULL,
        event_type VARCHAR(255) NOT NULL,
        correlation_key VARCHAR(200) NOT NULL,
        status VARCHAR(24) NOT NULL DEFAULT 'waiting',
        payload JSONB,
        claimed_at TIMESTAMPTZ,
        delivered_at TIMESTAMPTZ,
        expires_at TIMESTAMPTZ NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT uq_workflow_signal_waiters_run_step UNIQUE (run_id, step_id),
        CONSTRAINT ck_workflow_signal_waiters_status CHECK (status IN ('waiting', 'claimed', 'delivered'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_signal_buffer (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        source VARCHAR(32) NOT NULL,
        event_type VARCHAR(255) NOT NULL,
        correlation_key VARCHAR(200) NOT NULL,
        delivery_id VARCHAR(255),
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        received_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        consumed_at TIMESTAMPTZ,
        consumed_by_run_id UUID REFERENCES workflow_runs(id) ON DELETE SET NULL,
        expires_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_signal_endpoints (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        event_type VARCHAR(255) NOT NULL,
        signature_profile VARCHAR(32) NOT NULL DEFAULT 'standard_webhooks',
        secret_encrypted TEXT,
        correlation_key_path VARCHAR(255),
        correlation_key_header VARCHAR(128),
        created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        disabled_at TIMESTAMPTZ
    )
    """,
)

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_workflow_event_outbox_pending "
    "ON workflow_event_outbox (next_attempt_at) WHERE status = 'pending'",
    "CREATE INDEX IF NOT EXISTS ix_workflow_event_outbox_ws_event "
    "ON workflow_event_outbox (workspace_id, event_type)",
    "CREATE INDEX IF NOT EXISTS ix_workflow_event_outbox_expires "
    "ON workflow_event_outbox (expires_at) WHERE expires_at IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS ix_workflow_signal_waiters_match "
    "ON workflow_signal_waiters (workspace_id, event_type, correlation_key, created_at) WHERE status = 'waiting'",
    "CREATE INDEX IF NOT EXISTS ix_workflow_signal_waiters_claimed "
    "ON workflow_signal_waiters (claimed_at) WHERE status = 'claimed'",
    "CREATE INDEX IF NOT EXISTS ix_workflow_signal_waiters_expires "
    "ON workflow_signal_waiters (expires_at) WHERE status = 'waiting'",
    "CREATE INDEX IF NOT EXISTS ix_workflow_signal_buffer_match "
    "ON workflow_signal_buffer (workspace_id, event_type, correlation_key, received_at) WHERE consumed_at IS NULL",
    "CREATE INDEX IF NOT EXISTS ix_workflow_signal_buffer_ws_expires "
    "ON workflow_signal_buffer (workspace_id, expires_at) WHERE consumed_at IS NULL",
    "CREATE INDEX IF NOT EXISTS ix_workflow_signal_endpoints_ws_event "
    "ON workflow_signal_endpoints (workspace_id, event_type) WHERE disabled_at IS NULL",
)

_DROP_TABLES = (
    "workflow_signal_endpoints",
    "workflow_signal_buffer",
    "workflow_signal_waiters",
    "workflow_event_outbox",
)

_CONCURRENT_INDEXES = (
    (
        "infrastructure_alerts",
        "uq_infra_alerts_workspace_fp_starts",
        "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_infra_alerts_workspace_fp_starts "
        "ON infrastructure_alerts (workspace_id, fingerprint, starts_at) WHERE workspace_id IS NOT NULL",
    ),
    (
        "infrastructure_alerts",
        "uq_infra_alerts_global_fp_starts",
        "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_infra_alerts_global_fp_starts "
        "ON infrastructure_alerts (fingerprint, starts_at) WHERE workspace_id IS NULL",
    ),
    (
        "composio_actions_cache",
        "ix_composio_actions_cache_app_lower_slug",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_composio_actions_cache_app_lower_slug "
        "ON composio_actions_cache (app_name, lower(action_slug))",
    ),
)


def _table_exists(conn, table_name: str) -> bool:
    return bool(conn.execute(text("SELECT to_regclass(:name) IS NOT NULL"), {"name": table_name}).scalar())


def _drop_if_invalid(conn, index_name: str) -> None:
    invalid = conn.execute(
        text(
            "SELECT 1 FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid "
            "WHERE c.relname = :idx AND NOT i.indisvalid"
        ),
        {"idx": index_name},
    ).scalar()
    if invalid:
        conn.execute(text(f"DROP INDEX CONCURRENTLY IF EXISTS {index_name}"))


def upgrade() -> None:
    for statement in (*_CREATE_TABLES, *_INDEXES):
        op.execute(statement)
    conn = op.get_bind()
    present = {tbl for tbl, _, _ in _CONCURRENT_INDEXES if _table_exists(conn, tbl)}
    with op.get_context().autocommit_block():
        ac_conn = op.get_bind()
        for tbl, idx_name, ddl in _CONCURRENT_INDEXES:
            if tbl in present:
                _drop_if_invalid(ac_conn, idx_name)
                ac_conn.execute(text(ddl))


def downgrade() -> None:
    with op.get_context().autocommit_block():
        ac_conn = op.get_bind()
        for _, idx_name, _ in reversed(_CONCURRENT_INDEXES):
            ac_conn.execute(text(f"DROP INDEX CONCURRENTLY IF EXISTS {idx_name}"))
    for tbl in _DROP_TABLES:
        op.execute(f"DROP TABLE IF EXISTS {tbl}")
