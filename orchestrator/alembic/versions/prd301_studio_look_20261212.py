"""Studio's own look for a workspace: two new columns (12 Dec 2026).

PRD-301 (Studio's own look, US-104, D12): ``theme_workspace_settings.studio_look`` holds the workspace's Studio
look (a full ``automatos-studio-look/v1`` look; NULL is plain Studio) and ``studio_look_locks`` the groups a
manager locked (``{"colours", "fonts", "shape"}``; NULL is no lock). Both nullable JSONB with no default, so every
existing row reads NULL (plain Studio, nothing locked) and no row is rewritten. A person's own look needs no
column: it is a ``theme_looks`` row under the reserved theme id ``automatos/studio``.

``core/models/themes.py`` (``ThemeWorkspaceSettings``) declares the same columns;
``tests/test_prd261_theme_models.py`` and ``tests/test_prd301_studio_look_storage.py`` hold them together.

Safe over a database ``create_all`` already built: each column is added only when the table lacks it (a DO
block asking ``pg_attribute``, as ``prd270_w1_cloud_sync`` does), so running it twice changes nothing; it
alters and deletes no data. ``lock_timeout`` bounds the wait for the table's lock. The downgrade drops the two
columns.

Revision ID: prd301_studio_look_20261212
Revises: prd300_w2_module_pages_a2ui_20261211
Create Date: 2026-12-12
"""
from alembic import op

revision = "prd301_studio_look_20261212"
down_revision = "prd300_w2_module_pages_a2ui_20261211"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"
_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

# theme_workspace_settings.studio_look and studio_look_locks, each added only when the table lacks it.
_ADD_STUDIO_LOOK = """
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_attribute
        WHERE attrelid = 'theme_workspace_settings'::regclass AND attname = 'studio_look' AND NOT attisdropped
    ) THEN
        ALTER TABLE theme_workspace_settings ADD COLUMN studio_look JSONB;
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_attribute
        WHERE attrelid = 'theme_workspace_settings'::regclass AND attname = 'studio_look_locks' AND NOT attisdropped
    ) THEN
        ALTER TABLE theme_workspace_settings ADD COLUMN studio_look_locks JSONB;
    END IF;
END $$;
"""

_DROP_STUDIO_LOOK = (
    "ALTER TABLE theme_workspace_settings DROP COLUMN IF EXISTS studio_look_locks;",
    "ALTER TABLE theme_workspace_settings DROP COLUMN IF EXISTS studio_look;",
)


def upgrade() -> None:
    for statement in (_SET_LOCK_TIMEOUT, _ADD_STUDIO_LOOK, _DEFAULT_LOCK_TIMEOUT):
        op.execute(statement)


def downgrade() -> None:
    for statement in (_SET_LOCK_TIMEOUT, *_DROP_STUDIO_LOOK, _DEFAULT_LOCK_TIMEOUT):
        op.execute(statement)
