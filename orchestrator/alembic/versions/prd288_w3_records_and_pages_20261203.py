"""Module records and page versions: two new tables and one new column (3 Dec 2026).

PRD-288, the module host, Wave 3 (§11.2, §11.6):

* ``module_records``: one row for each record a module keeps in a workspace, for every module. It holds the
  record's id, the workspace (ON DELETE CASCADE, so erasing a workspace removes its records), the module's id,
  the type's name, the record's data as JSON, who made and who last changed it (a person, SET NULL when that
  person goes, or the module's key by its id) and when. One index serves a type's list in a workspace.
* ``page_documents``: one row for each version a workspace saves of a module's described page: the whole
  document, the digest of the default it was made from, its status, a note, who saved it and who decided it
  (each SET NULL when that person goes), and when. ON DELETE CASCADE with the workspace. One index serves a
  page's history; two unique partial indexes keep at most one shown and at most one waiting row per page.
* ``workspace_modules.records_exported_at``: a nullable time, empty for every row that exists. When the last
  export of the module's records in that workspace finished (D39).
* ``workspace_modules.records_export_started_at``: a nullable time, empty for every row that exists. When the
  export under way started: the server keeps it, so the stamp above is never taken from a client's cursor.

``core/models/module_host.py`` declares the same shapes; ``tests/test_prd288_w3_migration.py`` holds them
together.

Safe over a database the models already built: each table and index is made only when it is missing and
each column is added only when it is missing, so running it twice changes nothing. It writes no row and
changes no existing value. The downgrade removes both columns and both tables.

Revision ID: prd288_w3_records_and_pages_20261203
Revises: messages_chat_created_index_20261203
Create Date: 2026-12-03
"""
from alembic import op

revision = "prd288_w3_records_and_pages_20261203"
down_revision = "messages_chat_created_index_20261203"
branch_labels = None
depends_on = None

_RECORDS = """
CREATE TABLE IF NOT EXISTS module_records (
    id UUID PRIMARY KEY,
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    module_id VARCHAR(64) NOT NULL,
    type VARCHAR(32) NOT NULL,
    data JSONB NOT NULL,
    created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_by_key VARCHAR(64),
    updated_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    updated_by_key VARCHAR(64),
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
);
"""

_RECORDS_INDEX = (
    "CREATE INDEX IF NOT EXISTS ix_module_records_workspace_module_type_created "
    "ON module_records (workspace_id, module_id, type, created_at);"
)

_PAGES = """
CREATE TABLE IF NOT EXISTS page_documents (
    id UUID PRIMARY KEY,
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    owner_kind VARCHAR(16) NOT NULL,
    owner_id VARCHAR(64) NOT NULL,
    page_id VARCHAR(32) NOT NULL,
    document JSONB NOT NULL,
    default_digest VARCHAR(64) NOT NULL,
    status VARCHAR(16) NOT NULL,
    note VARCHAR(500),
    created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    decided_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    decided_at TIMESTAMP WITH TIME ZONE
);
"""

_PAGES_INDEX = (
    "CREATE INDEX IF NOT EXISTS ix_page_documents_owner_page_created "
    "ON page_documents (workspace_id, owner_kind, owner_id, page_id, created_at);"
)
# As core/models/module_host.py declares them: at most one shown and one waiting version of a page.
_ONE_SHOWN = (
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_page_documents_one_shown "
    "ON page_documents (workspace_id, owner_kind, owner_id, page_id) WHERE status = 'shown';"
)
_ONE_WAITING = (
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_page_documents_one_waiting "
    "ON page_documents (workspace_id, owner_kind, owner_id, page_id) WHERE status = 'waiting';"
)

_EXPORTED_COLUMN = "ALTER TABLE workspace_modules ADD COLUMN IF NOT EXISTS records_exported_at TIMESTAMP WITH TIME ZONE;"

_STARTED_COLUMN = (
    "ALTER TABLE workspace_modules ADD COLUMN IF NOT EXISTS records_export_started_at TIMESTAMP WITH TIME ZONE;"
)

_UPGRADE = (_RECORDS, _RECORDS_INDEX, _PAGES, _PAGES_INDEX, _ONE_SHOWN, _ONE_WAITING, _EXPORTED_COLUMN, _STARTED_COLUMN)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in (
        "ALTER TABLE workspace_modules DROP COLUMN IF EXISTS records_export_started_at;",
        "ALTER TABLE workspace_modules DROP COLUMN IF EXISTS records_exported_at;",
        "DROP TABLE IF EXISTS page_documents;",
        "DROP TABLE IF EXISTS module_records;",
    ):
        op.execute(statement)
