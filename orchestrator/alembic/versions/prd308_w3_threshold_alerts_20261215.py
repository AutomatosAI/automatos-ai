"""PRD-308 Wave 3: feed threshold alert state columns, workspace-scoped alerts, and open alert task dedupe index.

Revision ID: prd308_w3_threshold_alerts_20261215
Revises: prd308_w1_telemetry_20261215
Create Date: 2026-12-15
"""
from __future__ import annotations

from alembic import op

revision = "prd308_w3_threshold_alerts_20261215"
down_revision = "prd308_w1_telemetry_20261215"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        """
        ALTER TABLE dashboard_feed_values
            ADD COLUMN IF NOT EXISTS alert_status VARCHAR(16),
            ADD COLUMN IF NOT EXISTS alert_pending_since TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS alert_active_fired_at TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS alert_cooldown_until TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS alert_clean_ticks INTEGER NOT NULL DEFAULT 0,
            ADD COLUMN IF NOT EXISTS alert_active_task_id INTEGER
                REFERENCES board_tasks(id) ON DELETE SET NULL,
            ADD COLUMN IF NOT EXISTS alert_active_room_id UUID
                REFERENCES chats(id) ON DELETE SET NULL
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS infrastructure_alerts (
            id SERIAL PRIMARY KEY,
            fingerprint VARCHAR(64) NOT NULL,
            alertname VARCHAR(255) NOT NULL,
            severity VARCHAR(32) NOT NULL DEFAULT 'unknown',
            status VARCHAR(32) NOT NULL DEFAULT 'firing',
            service VARCHAR(255),
            instance VARCHAR(255),
            labels JSONB NOT NULL DEFAULT '{}',
            annotations JSONB NOT NULL DEFAULT '{}',
            starts_at TIMESTAMPTZ,
            ends_at TIMESTAMPTZ,
            generator_url TEXT,
            receiver VARCHAR(255),
            raw_payload JSONB,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            resolved_at TIMESTAMPTZ,
            UNIQUE(fingerprint, starts_at)
        )
        """
    )
    op.execute(
        """
        ALTER TABLE infrastructure_alerts
            ADD COLUMN IF NOT EXISTS workspace_id UUID
                REFERENCES workspaces(id) ON DELETE CASCADE
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_infra_alerts_fingerprint ON infrastructure_alerts(fingerprint)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_infra_alerts_status ON infrastructure_alerts(status)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_infra_alerts_severity ON infrastructure_alerts(severity)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_infra_alerts_alertname ON infrastructure_alerts(alertname)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_infra_alerts_created ON infrastructure_alerts(created_at DESC)")
    with op.get_context().autocommit_block():
        op.execute(
            """
            DO $$
            DECLARE idx TEXT;
            BEGIN
                FOR idx IN
                    SELECT c.relname
                    FROM pg_index i
                    JOIN pg_class c ON c.oid = i.indexrelid
                    WHERE NOT i.indisvalid
                      AND c.relname IN (
                          'idx_infra_alerts_workspace_status_created',
                          'uq_board_tasks_open_alert_fingerprint'
                      )
                LOOP
                    EXECUTE 'DROP INDEX CONCURRENTLY IF EXISTS ' || quote_ident(idx);
                END LOOP;
            END $$;
            """
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_infra_alerts_workspace_status_created "
            "ON infrastructure_alerts (workspace_id, status, created_at DESC)"
        )
        op.execute(
            "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_board_tasks_open_alert_fingerprint "
            "ON board_tasks (workspace_id, source_id) "
            "WHERE source_type = 'alert' AND source_id IS NOT NULL "
            "AND status NOT IN ('done', 'cancelled', 'closed', 'failed')"
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS uq_board_tasks_open_alert_fingerprint")
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS idx_infra_alerts_workspace_status_created")
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute("ALTER TABLE infrastructure_alerts DROP COLUMN IF EXISTS workspace_id")
    op.execute(
        """
        ALTER TABLE dashboard_feed_values
            DROP COLUMN IF EXISTS alert_active_room_id,
            DROP COLUMN IF EXISTS alert_active_task_id,
            DROP COLUMN IF EXISTS alert_clean_ticks,
            DROP COLUMN IF EXISTS alert_cooldown_until,
            DROP COLUMN IF EXISTS alert_active_fired_at,
            DROP COLUMN IF EXISTS alert_pending_since,
            DROP COLUMN IF EXISTS alert_status
        """
    )
