"""The module host's tables: the modules the install knows, and each workspace's choice (2 Dec 2026).

PRD-288, the module host, Wave 1 (§9.2). Two new tables and one new column:

* ``module_packages``: one row for each module the install knows, keyed by its id. It holds the
  module's version, its manifest, the text of its files (path to text, empty until the operator adds
  them), whether every file the manifest lists is stored, the signing key that verified it, whether
  the operator has confirmed its services run, and who added it. Install-wide: it has no workspace.
  ``added_by`` is SET NULL when that person goes.
* ``workspace_modules``: one row for a workspace and a module, keyed by both. It holds on or off, who
  switched it on and when, when it was switched off, and the board ticket of an open install request
  (SET NULL when the ticket goes). ON DELETE CASCADE with the workspace. It has no foreign key to
  ``module_packages``: a workspace's row outlives a removed package.
* ``sdk_api_keys.module_id``: a nullable text column, empty for every key that exists, and its index.
  It marks a module's key.

``core/models/module_host.py`` and ``core/models/sdk_api_keys.py`` declare the same shapes;
``tests/test_prd288_w1_migration.py`` holds them together.

Create_all-first safe: each table is ``CREATE TABLE IF NOT EXISTS``, the column ``ADD COLUMN IF NOT
EXISTS`` and the index ``CREATE INDEX IF NOT EXISTS``, so a database ``create_all`` built is left as it
is, and running it twice changes nothing. It writes no row and changes no existing value. The
downgrade drops the index, the column and both tables.

Revision ID: prd288_w1_module_host_20261202
Revises: prd285_w4_models_per_workspace_20261202
Create Date: 2026-12-02
"""
from alembic import op

revision = "prd288_w1_module_host_20261202"
down_revision = "prd285_w4_models_per_workspace_20261202"
branch_labels = None
depends_on = None

_PACKAGES = """
CREATE TABLE IF NOT EXISTS module_packages (
    module_id VARCHAR(64) PRIMARY KEY,
    version VARCHAR(32) NOT NULL,
    manifest JSONB NOT NULL,
    files JSONB NOT NULL DEFAULT '{}'::jsonb,
    all_files_stored BOOLEAN NOT NULL DEFAULT false,
    signed_key_id VARCHAR(64),
    services_confirmed BOOLEAN NOT NULL DEFAULT false,
    added_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
);
"""

_WORKSPACE_MODULES = """
CREATE TABLE IF NOT EXISTS workspace_modules (
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    module_id VARCHAR(64) NOT NULL,
    is_on BOOLEAN NOT NULL DEFAULT false,
    switched_on_at TIMESTAMP WITH TIME ZONE,
    switched_on_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    switched_off_at TIMESTAMP WITH TIME ZONE,
    install_request_task_id INTEGER REFERENCES board_tasks(id) ON DELETE SET NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    PRIMARY KEY (workspace_id, module_id)
);
"""

_KEY_COLUMN = "ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS module_id VARCHAR(64);"
# As core/models/sdk_api_keys.py declares it (index=True on module_id).
_KEY_INDEX = "CREATE INDEX IF NOT EXISTS ix_sdk_api_keys_module_id ON sdk_api_keys (module_id);"

_UPGRADE = (_PACKAGES, _WORKSPACE_MODULES, _KEY_COLUMN, _KEY_INDEX)
_DOWNGRADE = (
    "DROP INDEX IF EXISTS ix_sdk_api_keys_module_id;",
    "ALTER TABLE sdk_api_keys DROP COLUMN IF EXISTS module_id;",
    "DROP TABLE IF EXISTS workspace_modules;",
    "DROP TABLE IF EXISTS module_packages;",
)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
