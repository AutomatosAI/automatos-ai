"""PRD-320 Wave 3: groups, standing rules, and a second person for a version.

The names match ``core.models.person_groups`` and ``core.models.workflow_definitions``. ``IF NOT EXISTS`` keeps the upgrade a no-op
on a database ``create_all`` built from the models, which then gains only what is missing.

Revision ID: prd320_w3_approvals_20261225
Revises: prd320_w2_workflow_drafts_20261225
Create Date: 2026-12-25
"""
from __future__ import annotations

from alembic import op

revision = "prd320_w3_approvals_20261225"
down_revision = "prd320_w2_workflow_drafts_20261225"
branch_labels = None
depends_on = None

_TABLES = (
    """
    CREATE TABLE IF NOT EXISTS person_groups (
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        issuer VARCHAR(512) NOT NULL,
        names JSONB NOT NULL,
        sent BOOLEAN NOT NULL,
        read_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (user_id, issuer)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_standing_rules (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        name VARCHAR(63) NOT NULL,
        check_name TEXT NOT NULL,
        only_for JSONB NOT NULL,
        reason TEXT NOT NULL,
        ends_at TIMESTAMPTZ NOT NULL,
        turned_on_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        turned_on_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        turned_off_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
        turned_off_at TIMESTAMPTZ
    )
    """,
)
_INDEXES = (
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_workflow_standing_rules_on ON workflow_standing_rules (workspace_id, name) "
    "WHERE turned_off_at IS NULL",
)
_COLUMNS = (
    "ALTER TABLE workflow_versions ADD COLUMN IF NOT EXISTS writers JSONB NOT NULL DEFAULT '[]'::jsonb",
    "ALTER TABLE workflow_versions ADD COLUMN IF NOT EXISTS follows_changes BOOLEAN NOT NULL DEFAULT false",
    "ALTER TABLE workflow_versions ADD COLUMN IF NOT EXISTS yeses JSONB NOT NULL DEFAULT '[]'::jsonb",
    "ALTER TABLE workflow_drafts ADD COLUMN IF NOT EXISTS writers JSONB NOT NULL DEFAULT '[]'::jsonb",
    "ALTER TABLE workflow_versions ADD COLUMN IF NOT EXISTS confirmed_by INTEGER REFERENCES users(id) ON DELETE SET NULL",
    "ALTER TABLE workflow_versions ADD COLUMN IF NOT EXISTS confirmed_at TIMESTAMPTZ",
)


def upgrade() -> None:
    for statement in (*_TABLES, *_INDEXES, *_COLUMNS):
        op.execute(statement)


def downgrade() -> None:
    op.execute("ALTER TABLE workflow_drafts DROP COLUMN IF EXISTS writers")
    for column in ("confirmed_at", "confirmed_by", "yeses", "follows_changes", "writers"):
        op.execute(f"ALTER TABLE workflow_versions DROP COLUMN IF EXISTS {column}")
    op.execute("DROP TABLE IF EXISTS workflow_standing_rules")
    op.execute("DROP TABLE IF EXISTS person_groups")
