"""PRD-316 Wave 1: changes a person signs, the keys they sign with, and the Executors that apply them.

Three new tables and nothing else: no existing table or row changes. The names match
``core.models.change_proposals``. ``IF NOT EXISTS`` keeps the upgrade a no-op on a database ``create_all`` built
from the models, which then gains only a missing index.

Revision ID: prd316_w1_signed_changes_20261222
Revises: prd307_w1_workspace_budgets_20261222
Create Date: 2026-12-22
"""
from __future__ import annotations

from alembic import op

revision = "prd316_w1_signed_changes_20261222"
down_revision = "prd307_w1_workspace_budgets_20261222"
branch_labels = None
depends_on = None

_TABLES = (
    """
    CREATE TABLE IF NOT EXISTS change_proposals (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        task_id INTEGER REFERENCES board_tasks(id) ON DELETE SET NULL,
        executor_id VARCHAR(256) NOT NULL,
        state VARCHAR(24) NOT NULL,
        asked JSONB NOT NULL,
        asked_by_user INTEGER REFERENCES users(id) ON DELETE SET NULL,
        asked_by_agent INTEGER,
        document TEXT,
        document_hash VARCHAR(71),
        risk VARCHAR(8),
        approval_grant_id INTEGER REFERENCES approval_grants(id) ON DELETE SET NULL,
        payload TEXT,
        signatures JSONB NOT NULL DEFAULT '[]'::jsonb,
        approval_ends_at BIGINT,
        collected_at TIMESTAMPTZ,
        outcome_code VARCHAR(64),
        outcome_detail TEXT,
        history JSONB NOT NULL DEFAULT '[]'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS approver_keys (
        id UUID PRIMARY KEY,
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        keyid VARCHAR(64) NOT NULL,
        credential_id TEXT NOT NULL,
        public_key TEXT NOT NULL,
        name VARCHAR(80) NOT NULL,
        synced BOOLEAN NOT NULL DEFAULT false,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_used_at TIMESTAMPTZ,
        removed_at TIMESTAMPTZ,
        CONSTRAINT uq_approver_keys_workspace_keyid UNIQUE (workspace_id, keyid)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS change_executors (
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        executor_id VARCHAR(256) NOT NULL,
        api_key_id UUID REFERENCES sdk_api_keys(id) ON DELETE SET NULL,
        hello JSONB NOT NULL DEFAULT '{}'::jsonb,
        hello_digest VARCHAR(71),
        last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (workspace_id, executor_id)
    )
    """,
)
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_change_proposals_task ON change_proposals (workspace_id, task_id)",
    "CREATE INDEX IF NOT EXISTS ix_change_proposals_work ON change_proposals (workspace_id, executor_id, state)",
    "CREATE INDEX IF NOT EXISTS ix_change_proposals_grant ON change_proposals (approval_grant_id)",
    "CREATE INDEX IF NOT EXISTS ix_approver_keys_person ON approver_keys (workspace_id, user_id)",
)


def upgrade() -> None:
    for statement in (*_TABLES, *_INDEXES):
        op.execute(statement)


def downgrade() -> None:
    # Each table's indexes and constraints go with it.
    for table in ("change_executors", "approver_keys", "change_proposals"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
