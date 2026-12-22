"""PRD-296 Wave 2 (S2.1): add ``sandbox_sessions`` table for ephemeral coding sandboxes.

Idempotent: safe on databases already initialized by ``create_all`` and safe to re-run.

Revision ID: prd296_w2_sandbox_sessions_20261206
Revises: prd296_w1_sandbox_git_grants_20261206
Create Date: 2026-12-06
"""

from __future__ import annotations

from alembic import op

revision = "prd296_w2_sandbox_sessions_20261206"
down_revision = "prd296_w1_sandbox_git_grants_20261206"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS sandbox_sessions (
            id UUID PRIMARY KEY,
            workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            task_id VARCHAR(128) NOT NULL,
            agent_id INTEGER,
            user_id VARCHAR(128),
            driver VARCHAR(64) NOT NULL,
            external_ref VARCHAR(255),
            status VARCHAR(32) NOT NULL DEFAULT 'active',
            git_grant_id VARCHAR(64),
            credential_id INTEGER,
            allow_write BOOLEAN NOT NULL DEFAULT TRUE,
            repo VARCHAR(255),
            branch_prefix VARCHAR(255),
            image_ref VARCHAR(255) NOT NULL,
            egress_mode VARCHAR(32) NOT NULL DEFAULT 'proxy_only',
            source_ip VARCHAR(64),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            expires_at TIMESTAMPTZ NOT NULL,
            destroyed_at TIMESTAMPTZ
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_sandbox_sessions_workspace_status
        ON sandbox_sessions (workspace_id, status)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_sandbox_sessions_expires
        ON sandbox_sessions (status, expires_at)
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS sandbox_sessions")