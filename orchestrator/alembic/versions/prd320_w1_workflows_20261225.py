"""PRD-320 Wave 1: workflows, their versions, and the record of each run.

Three new tables and nothing else: no existing table or row changes. The names match
``core.models.workflow_definitions``. ``IF NOT EXISTS`` keeps the upgrade a no-op on a database ``create_all`` built
from the models, which then gains only a missing index.

Revision ID: prd320_w1_workflows_20261225
Revises: prd317_prompt_version_aim_20261223
Create Date: 2026-12-25
"""
from __future__ import annotations

from alembic import op

revision = "prd320_w1_workflows_20261225"
down_revision = "prd317_prompt_version_aim_20261223"
branch_labels = None
depends_on = None

_TABLES = (
    """
    CREATE TABLE IF NOT EXISTS workflow_definitions (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        name VARCHAR(63) NOT NULL,
        title TEXT NOT NULL,
        latest_version INTEGER NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        archived_at TIMESTAMPTZ,
        CONSTRAINT uq_workflow_definitions_workspace_name UNIQUE (workspace_id, name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_versions (
        definition_id UUID NOT NULL REFERENCES workflow_definitions(id) ON DELETE CASCADE,
        version INTEGER NOT NULL,
        source TEXT NOT NULL,
        digest VARCHAR(64) NOT NULL,
        note TEXT,
        saved_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        saved_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (definition_id, version)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_runs (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        definition_id UUID NOT NULL REFERENCES workflow_definitions(id) ON DELETE CASCADE,
        version INTEGER NOT NULL,
        mission_id UUID REFERENCES orchestration_runs(id) ON DELETE SET NULL,
        title TEXT NOT NULL,
        about TEXT NOT NULL,
        facts JSONB NOT NULL,
        agents JSONB NOT NULL DEFAULT '{}'::jsonb,
        state VARCHAR(16) NOT NULL DEFAULT 'running',
        started_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        ended_at TIMESTAMPTZ,
        waits JSONB NOT NULL DEFAULT '[]'::jsonb,
        waiting_since TIMESTAMPTZ,
        look_again_at TIMESTAMPTZ,
        outcome TEXT,
        record JSONB NOT NULL DEFAULT '{}'::jsonb,
        CONSTRAINT ck_workflow_runs_state CHECK (state IN ('running', 'paused', 'finished', 'failed', 'stopped'))
    )
    """,
)
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_workflow_runs_latest ON workflow_runs (workspace_id, definition_id, started_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_workflow_runs_due ON workflow_runs (look_again_at) WHERE look_again_at IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS ix_workflow_runs_open ON workflow_runs (workspace_id, waiting_since) "
    "WHERE state IN ('running', 'paused')",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_workflow_runs_mission ON workflow_runs (mission_id)",
)


def upgrade() -> None:
    for statement in (*_TABLES, *_INDEXES):
        op.execute(statement)


def downgrade() -> None:
    # Each table's indexes and constraints go with it.
    for table in ("workflow_runs", "workflow_versions", "workflow_definitions"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
