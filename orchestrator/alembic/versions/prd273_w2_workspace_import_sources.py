"""PRD-273 W2: idempotent workspace import mapping (``workspace_import_sources``).

The ONE migration of wave 2 (import).

* ``workspace_import_sources``: maps each imported row's ``(workspace_id, source_workspace_id,
  table_name, source_row_id)`` to ``target_row_id`` on this install (§5.4 step 5), so importing
  the same workspace file again updates the previously imported rows instead of duplicating them.
* The workspace foreign key is ``ON DELETE CASCADE`` (a purged workspace takes its import map).

``core/models/workspace_move.py`` (``WorkspaceImportSource``) declares the same shape;
``tests/test_prd273_w2_migration.py`` holds the two together.

Create_all-first safe: ``CREATE TABLE IF NOT EXISTS`` and ``CREATE INDEX IF NOT EXISTS``.

Revision ID: prd273_w2_workspace_import_sources
Revises: prd300_w2_module_pages_a2ui_20261211
Create Date: 2026-12-12
"""

from alembic import op


revision = "prd273_w2_workspace_import_sources"
down_revision = "prd300_w2_module_pages_a2ui_20261211"
branch_labels = None
depends_on = None

_TABLES = (
    ("workspace_import_sources", """
CREATE TABLE IF NOT EXISTS workspace_import_sources (
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    source_workspace_id UUID NOT NULL,
    table_name VARCHAR(128) NOT NULL,
    source_row_id VARCHAR(128) NOT NULL,
    target_row_id VARCHAR(128) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    PRIMARY KEY (workspace_id, source_workspace_id, table_name, source_row_id)
);
"""),
)

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_workspace_import_sources_lookup ON workspace_import_sources "
    "(workspace_id, source_workspace_id, table_name);",
)

_DOWNGRADE = (
    "DROP TABLE IF EXISTS workspace_import_sources;",
)


def upgrade() -> None:
    for _table, statement in _TABLES:
        op.execute(statement)
    for statement in _INDEXES:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
