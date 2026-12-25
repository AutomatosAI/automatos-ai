"""PRD-320 Wave 4: what starts a workflow by itself, and where a file came from.

The names match ``core.models.workflow_definitions``. ``IF NOT EXISTS`` keeps the upgrade a no-op on a database ``create_all`` built from
the models.

Revision ID: prd320_w4_starts_20261225
Revises: prd320_w3_approvals_20261225
Create Date: 2026-12-25
"""
from __future__ import annotations

from alembic import op

revision = "prd320_w4_starts_20261225"
down_revision = "prd320_w3_approvals_20261225"
branch_labels = None
depends_on = None

_UP = (
    """
    CREATE TABLE IF NOT EXISTS workflow_starts (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        definition_id UUID NOT NULL REFERENCES workflow_definitions(id) ON DELETE CASCADE,
        sort VARCHAR(16) NOT NULL,
        version INTEGER NOT NULL,
        turned_on_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        turned_on_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        turned_off_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        turned_off_at TIMESTAMPTZ,
        looked_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        look_again_at TIMESTAMPTZ,
        seen JSONB NOT NULL DEFAULT '{}'::jsonb,
        secret_encrypted TEXT,
        problem TEXT,
        problem_at TIMESTAMPTZ,
        stopped BOOLEAN NOT NULL DEFAULT false
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_workflow_starts_on ON workflow_starts (definition_id) WHERE turned_off_at IS NULL",
    "CREATE INDEX IF NOT EXISTS ix_workflow_starts_due ON workflow_starts (look_again_at) "
    "WHERE turned_off_at IS NULL AND look_again_at IS NOT NULL",
    "ALTER TABLE workflow_definitions ADD COLUMN IF NOT EXISTS module_id VARCHAR(100)",
    "ALTER TABLE workflow_versions ADD COLUMN IF NOT EXISTS came_from JSONB",
    "ALTER TABLE workflow_runs ADD COLUMN IF NOT EXISTS start_id UUID REFERENCES workflow_starts(id) ON DELETE SET NULL",
    "ALTER TABLE workflow_runs ADD COLUMN IF NOT EXISTS start_key TEXT",
    "ALTER TABLE workflow_runs ADD COLUMN IF NOT EXISTS because JSONB",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_workflow_runs_start_key ON workflow_runs (definition_id, start_key) WHERE start_key IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS ix_workflow_runs_start ON workflow_runs (start_id, started_at DESC) WHERE start_id IS NOT NULL",
    # A card named the one person who asked for the run. A run that started by itself has several, so an open card is written in that form.
    """
    UPDATE approval_grants
    SET details = (details - 'asker') || jsonb_build_object(
        'askers', CASE WHEN details->>'asker' IS NULL THEN '[]'::jsonb ELSE jsonb_build_array(details->'asker') END)
    WHERE subject_type = 'workflow_step' AND details ? 'asker'
    """,
)
_ONE_ASKER = """
    UPDATE approval_grants SET details = (details - 'askers') || jsonb_build_object('asker', details->'askers'->0)
    WHERE subject_type = 'workflow_step' AND details ? 'askers'
"""


def upgrade() -> None:
    for statement in _UP:
        op.execute(statement)


def downgrade() -> None:
    op.execute(_ONE_ASKER)
    for table, column in (("workflow_runs", "because"), ("workflow_runs", "start_key"), ("workflow_runs", "start_id"),
                          ("workflow_versions", "came_from"), ("workflow_definitions", "module_id")):
        op.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS {column}")
    op.execute("DROP TABLE IF EXISTS workflow_starts")
