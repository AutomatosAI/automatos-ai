"""PRD-296 Wave 1 (S1.1): add ``sandbox_git_grants`` table for Zero-Token Git Branch-Guard Proxy.

Stores hashed opaque ``gtok_*`` grants bound to workspace, task, optional sandbox session,
single ``owner/repo``, and task-bound branch prefix.

Idempotent: safe on databases already initialized by ``create_all`` and safe to re-run.

Revision ID: prd296_w1_sandbox_git_grants_20261206
Revises: prd295_w2_connector_webhooks_20261206
Create Date: 2026-12-06
"""

from __future__ import annotations

from alembic import op

revision = "prd296_w1_sandbox_git_grants_20261206"
down_revision = "prd295_w2_connector_webhooks_20261206"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS sandbox_git_grants (
            id UUID PRIMARY KEY,
            workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            task_id VARCHAR(128) NOT NULL,
            session_id VARCHAR(128),
            credential_id INTEGER NOT NULL REFERENCES credentials(id) ON DELETE CASCADE,
            token_hash VARCHAR(64) NOT NULL UNIQUE,
            repo VARCHAR(255) NOT NULL,
            allowed_branch_prefix VARCHAR(255) NOT NULL,
            allow_write BOOLEAN NOT NULL DEFAULT TRUE,
            allow_delete BOOLEAN NOT NULL DEFAULT FALSE,
            bound_source_ip VARCHAR(64),
            expires_at TIMESTAMPTZ NOT NULL,
            revoked_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_sandbox_git_grants_workspace_task
        ON sandbox_git_grants (workspace_id, task_id)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_sandbox_git_grants_session
        ON sandbox_git_grants (session_id)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_sandbox_git_grants_expires
        ON sandbox_git_grants (expires_at)
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS sandbox_git_grants")
