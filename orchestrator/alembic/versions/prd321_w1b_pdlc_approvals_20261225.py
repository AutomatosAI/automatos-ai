"""PRD-321 Wave 1B: PDLC approval policy settings, user GitHub links, and async check tracking columns.

The names match ``core.models.pdlc_approvals`` and ``core.models.sandbox_sessions``.
``IF NOT EXISTS`` keeps the upgrade a no-op on a database ``create_all`` built
from the models.

Revision ID: prd321_w1b_pdlc_approvals_20261225
Revises: prd321_w1_pdlc_apps_20261225
Create Date: 2026-12-25
"""
from __future__ import annotations

from alembic import op

revision = "prd321_w1b_pdlc_approvals_20261225"
down_revision = "prd321_w1_pdlc_apps_20261225"
branch_labels = None
depends_on = None

_UP = (
    """
    CREATE TABLE IF NOT EXISTS pdlc_approval_settings (
        workspace_id UUID PRIMARY KEY REFERENCES workspaces(id) ON DELETE CASCADE,
        policy VARCHAR(32) NOT NULL,
        updated_by INTEGER,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT ck_pdlc_approval_settings_policy CHECK (
            policy IN ('separate', 'separate_when_sensitive', 'flexible')
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS user_github_links (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        github_login VARCHAR(100) NOT NULL,
        github_user_id BIGINT,
        verified_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT uq_user_github_links_workspace_user UNIQUE (workspace_id, user_id),
        CONSTRAINT uq_user_github_links_workspace_login UNIQUE (workspace_id, github_login)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_user_github_links_workspace_id ON user_github_links (workspace_id)",
    "ALTER TABLE sandbox_sessions ADD COLUMN IF NOT EXISTS active_exec_job_id VARCHAR(80)",
    "ALTER TABLE sandbox_sessions ADD COLUMN IF NOT EXISTS checked_commit VARCHAR(40)",
)


def upgrade() -> None:
    for statement in _UP:
        op.execute(statement)


def downgrade() -> None:
    op.execute("ALTER TABLE sandbox_sessions DROP COLUMN IF EXISTS checked_commit")
    op.execute("ALTER TABLE sandbox_sessions DROP COLUMN IF EXISTS active_exec_job_id")
    op.execute("DROP INDEX IF EXISTS ix_user_github_links_workspace_id")
    op.execute("DROP TABLE IF EXISTS user_github_links")
    op.execute("DROP TABLE IF EXISTS pdlc_approval_settings")
