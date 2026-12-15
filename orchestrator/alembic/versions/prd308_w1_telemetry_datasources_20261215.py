"""PRD-308 Wave 1: telemetry_datasources table and dashboard_feed_values partitioning columns.

Adds:
* ``telemetry_datasources``: workspace-scoped read-only TSDB/log connections with encrypted
  credentials and mandatory tenant label/values.
* ``dashboard_feed_values.feed_kind`` (default ``'tool'``) and ``has_alert_rule`` (default ``false``),
  plus composite index ``ix_dashboard_feed_values_kind_next_run (feed_kind, next_run_at)`` so the
  tool-feed scheduler and the fast telemetry ticker claim strictly disjoint feed rows.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "prd308_w1_telemetry_20261215"
down_revision: Union[str, Sequence[str], None] = "prd304_w2_multiplayer_teams_20261214"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS telemetry_datasources (
            id UUID PRIMARY KEY,
            workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            name VARCHAR(120) NOT NULL,
            engine VARCHAR(32) NOT NULL,
            base_url TEXT NOT NULL,
            auth_mode VARCHAR(32) NOT NULL DEFAULT 'none',
            credential_encrypted TEXT NULL,
            tenant_label VARCHAR(64) NOT NULL,
            tenant_values JSONB NOT NULL,
            min_interval_seconds INTEGER NULL,
            is_enabled BOOLEAN NOT NULL DEFAULT true,
            created_by INTEGER NULL REFERENCES users(id) ON DELETE SET NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT uq_telemetry_datasources_workspace_name UNIQUE (workspace_id, name)
        );
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_telemetry_datasources_workspace
            ON telemetry_datasources (workspace_id);
        """
    )

    op.execute("SET LOCAL lock_timeout = '10s';")
    op.execute(
        """
        ALTER TABLE dashboard_feed_values
            ADD COLUMN IF NOT EXISTS feed_kind VARCHAR(16) NOT NULL DEFAULT 'tool';
        """
    )
    op.execute(
        """
        ALTER TABLE dashboard_feed_values
            ADD COLUMN IF NOT EXISTS has_alert_rule BOOLEAN NOT NULL DEFAULT false;
        """
    )
    op.execute("SET LOCAL lock_timeout TO DEFAULT;")

    with op.get_context().autocommit_block():
        op.execute(
            """
            DO $$
            BEGIN
                IF EXISTS (
                    SELECT 1 FROM pg_class c
                    JOIN pg_index i ON i.indexrelid = c.oid
                    WHERE c.relname = 'ix_dashboard_feed_values_kind_next_run'
                      AND NOT i.indisvalid
                ) THEN
                    DROP INDEX IF EXISTS ix_dashboard_feed_values_kind_next_run;
                END IF;
            END $$;
            """
        )
        op.execute(
            """
            CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_dashboard_feed_values_kind_next_run
                ON dashboard_feed_values (feed_kind, next_run_at);
            """
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_dashboard_feed_values_kind_next_run;")

    op.execute("SET LOCAL lock_timeout = '10s';")
    op.execute("ALTER TABLE dashboard_feed_values DROP COLUMN IF EXISTS has_alert_rule;")
    op.execute("ALTER TABLE dashboard_feed_values DROP COLUMN IF EXISTS feed_kind;")
    op.execute("SET LOCAL lock_timeout TO DEFAULT;")

    op.execute("DROP TABLE IF EXISTS telemetry_datasources;")
