"""PRD-321 Wave 1A: PDLC apps table and run-owned sandbox session columns.

The names match ``core.models.pdlc_apps`` and ``core.models.sandbox_sessions``.
``IF NOT EXISTS`` keeps the upgrade a no-op on a database ``create_all`` built
from the models.

Revision ID: prd321_w1_pdlc_apps_20261225
Revises: hot_reads_indexes_20261224
Create Date: 2026-12-25
"""
from __future__ import annotations

from alembic import op

revision = "prd321_w1_pdlc_apps_20261225"
down_revision = "hot_reads_indexes_20261224"
branch_labels = None
depends_on = None

_UP = (
    """
    CREATE TABLE IF NOT EXISTS pdlc_apps (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        name VARCHAR(120) NOT NULL,
        repository VARCHAR(200) NOT NULL,
        folder VARCHAR(200) NOT NULL DEFAULT '.',
        default_branch VARCHAR(120) NOT NULL DEFAULT 'main',
        setup_command TEXT,
        check_command TEXT,
        junit_report_path VARCHAR(300),
        sandbox_image VARCHAR(300),
        timeout_seconds INTEGER NOT NULL DEFAULT 600,
        owner_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
        level VARCHAR(32) NOT NULL DEFAULT 'connected',
        allow_forks BOOLEAN NOT NULL DEFAULT false,
        package_mirror_url VARCHAR(500),
        allow_public_registries BOOLEAN NOT NULL DEFAULT false,
        sensitive_paths JSONB NOT NULL DEFAULT '[]'::jsonb,
        main_baseline JSONB,
        detected_config JSONB,
        created_by INTEGER,
        updated_by INTEGER,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT uq_pdlc_apps_workspace_repo_folder UNIQUE (workspace_id, repository, folder),
        CONSTRAINT ck_pdlc_apps_level CHECK (level IN ('connected', 'checkable', 'traceable', 'releasable'))
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_pdlc_apps_workspace_id ON pdlc_apps (workspace_id)",
    "ALTER TABLE sandbox_sessions ADD COLUMN IF NOT EXISTS workflow_run_id UUID",
    "ALTER TABLE sandbox_sessions ADD COLUMN IF NOT EXISTS owner_kind VARCHAR(32) NOT NULL DEFAULT 'agent'",
    "CREATE INDEX IF NOT EXISTS ix_sandbox_sessions_workflow_run ON sandbox_sessions (workflow_run_id)",
)


def upgrade() -> None:
    for statement in _UP:
        op.execute(statement)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_sandbox_sessions_workflow_run")
    op.execute("ALTER TABLE sandbox_sessions DROP COLUMN IF EXISTS owner_kind")
    op.execute("ALTER TABLE sandbox_sessions DROP COLUMN IF EXISTS workflow_run_id")
    op.execute("DROP TABLE IF EXISTS pdlc_apps")
