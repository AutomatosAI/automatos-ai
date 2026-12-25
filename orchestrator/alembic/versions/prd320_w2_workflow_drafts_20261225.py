"""PRD-320 Wave 2: drafts of workflows.

One new table and nothing else. The names match ``core.models.workflow_definitions``. ``IF NOT EXISTS`` keeps the upgrade a
no-op on a database ``create_all`` built from the models, which then gains only what is missing.

Revision ID: prd320_w2_workflow_drafts_20261225
Revises: prd320_w1_workflows_20261225
Create Date: 2026-12-25
"""
from __future__ import annotations

from alembic import op

revision = "prd320_w2_workflow_drafts_20261225"
down_revision = "prd320_w1_workflows_20261225"
branch_labels = None
depends_on = None

_TABLE = """
    CREATE TABLE IF NOT EXISTS workflow_drafts (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        definition_id UUID REFERENCES workflow_definitions(id) ON DELETE CASCADE,
        based_on INTEGER,
        title TEXT NOT NULL,
        source TEXT NOT NULL,
        note TEXT,
        by_auto BOOLEAN NOT NULL,
        made_for INTEGER REFERENCES users(id) ON DELETE SET NULL,
        state VARCHAR(16) NOT NULL DEFAULT 'open',
        replaced_by UUID REFERENCES workflow_drafts(id) ON DELETE SET NULL,
        saved_version INTEGER,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        closed_at TIMESTAMPTZ,
        CONSTRAINT ck_workflow_drafts_state CHECK (state IN ('open', 'saved', 'thrown_away', 'replaced')),
        CONSTRAINT ck_workflow_drafts_based_on CHECK ((definition_id IS NULL) = (based_on IS NULL))
    )
"""
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_workflow_drafts_latest ON workflow_drafts (workspace_id, created_at DESC)",
    # A draft that goes is looked for here, in each that it replaced.
    "CREATE INDEX IF NOT EXISTS ix_workflow_drafts_replaced_by ON workflow_drafts (replaced_by) WHERE replaced_by IS NOT NULL",
)


def upgrade() -> None:
    op.execute(_TABLE)
    for index in _INDEXES:
        op.execute(index)


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS workflow_drafts")
