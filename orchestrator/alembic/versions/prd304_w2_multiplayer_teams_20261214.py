"""PRD-304 Wave 2: multi-player Kanban owners/reviewers, optimistic lock_version, and deliverable creator.

Additive, zero-downtime migration:
- ``board_tasks``: nullable ``owner_user_id`` & ``reviewer_user_id`` (FK -> users.id ON DELETE SET NULL),
  ``lock_version INTEGER NOT NULL DEFAULT 1``, and partial workspace indexes.
- ``workflow_recipes``: ``lock_version INTEGER NOT NULL DEFAULT 1``.
- ``skills``: ``lock_version INTEGER NOT NULL DEFAULT 1`` (distinct from semantic ``skill_version``).
- ``deliverables``: nullable ``created_by_user_id`` (FK -> users.id ON DELETE SET NULL).
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "prd304_w2_multiplayer_teams_20261214"
down_revision = "prd303_end_users_in_rooms_20261213"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"
_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_BOARD_TASK_INDEXES = (
    (
        "ix_board_tasks_workspace_owner",
        "ON board_tasks (workspace_id, owner_user_id) WHERE owner_user_id IS NOT NULL",
    ),
    (
        "ix_board_tasks_workspace_reviewer",
        "ON board_tasks (workspace_id, reviewer_user_id) WHERE reviewer_user_id IS NOT NULL",
    ),
)


def _concurrent_index(name: str, definition: str) -> None:
    invalid = op.get_bind().execute(
        sa.text(
            "SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = :name AND NOT i.indisvalid"
        ),
        {"name": name},
    ).first()
    if invalid:
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name};")
    op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} {definition};")


def upgrade() -> None:
    op.execute(_SET_LOCK_TIMEOUT)
    op.execute(
        """
        ALTER TABLE board_tasks
            ADD COLUMN IF NOT EXISTS owner_user_id INTEGER NULL REFERENCES users(id) ON DELETE SET NULL,
            ADD COLUMN IF NOT EXISTS reviewer_user_id INTEGER NULL REFERENCES users(id) ON DELETE SET NULL,
            ADD COLUMN IF NOT EXISTS lock_version INTEGER NOT NULL DEFAULT 1;
        """
    )
    op.execute(
        """
        ALTER TABLE workflow_recipes
            ADD COLUMN IF NOT EXISTS lock_version INTEGER NOT NULL DEFAULT 1;
        """
    )
    op.execute(
        """
        ALTER TABLE skills
            ADD COLUMN IF NOT EXISTS lock_version INTEGER NOT NULL DEFAULT 1;
        """
    )
    op.execute(
        """
        ALTER TABLE deliverables
            ADD COLUMN IF NOT EXISTS created_by_user_id INTEGER NULL REFERENCES users(id) ON DELETE SET NULL;
        """
    )
    op.execute(_DEFAULT_LOCK_TIMEOUT)
    with op.get_context().autocommit_block():
        for name, definition in _BOARD_TASK_INDEXES:
            _concurrent_index(name, definition)


def downgrade() -> None:
    op.execute(_SET_LOCK_TIMEOUT)
    op.execute("ALTER TABLE deliverables DROP COLUMN IF EXISTS created_by_user_id;")
    op.execute("ALTER TABLE skills DROP COLUMN IF EXISTS lock_version;")
    op.execute("ALTER TABLE workflow_recipes DROP COLUMN IF EXISTS lock_version;")
    op.execute("DROP INDEX IF EXISTS ix_board_tasks_workspace_reviewer;")
    op.execute("DROP INDEX IF EXISTS ix_board_tasks_workspace_owner;")
    op.execute(
        """
        ALTER TABLE board_tasks
            DROP COLUMN IF EXISTS lock_version,
            DROP COLUMN IF EXISTS reviewer_user_id,
            DROP COLUMN IF EXISTS owner_user_id;
        """
    )
    op.execute(_DEFAULT_LOCK_TIMEOUT)
