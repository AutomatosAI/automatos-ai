"""PRD-297 Wave 3 (US-301, §5.6): add ``workspace_room_kind_crews`` table.

Stores each workspace's chosen crew for a module room kind, plus a snapshot of the module's
suggested crew at save time so a newer package can flag that the suggestion changed without
overwriting the workspace's choice.

Idempotent: safe on databases already initialized by ``create_all`` and safe to re-run.

Revision ID: prd297_w3_room_kind_crews_20261210
Revises: prd296_w2_sandbox_sessions_20261206
Create Date: 2026-12-10
"""
from __future__ import annotations

from alembic import op

revision = "prd297_w3_room_kind_crews_20261210"
down_revision = "prd296_w2_sandbox_sessions_20261206"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS workspace_room_kind_crews (
            id UUID PRIMARY KEY,
            workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            room_kind VARCHAR(64) NOT NULL,
            agent_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
            include_auto BOOLEAN NOT NULL DEFAULT true,
            suggested_agents JSONB NOT NULL DEFAULT '[]'::jsonb,
            suggested_auto BOOLEAN,
            updated_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT uq_workspace_room_kind_crews_ws_kind UNIQUE (workspace_id, room_kind)
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_workspace_room_kind_crews_workspace
        ON workspace_room_kind_crews (workspace_id)
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS workspace_room_kind_crews")
