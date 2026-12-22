"""Dashboards and their stored feed values: two new tables (10 Dec 2026).

PRD-300, dashboards, Wave 1 (§5.4, §5.7):

* ``dashboards``: one row for each dashboard of a workspace: its id, the workspace (ON DELETE CASCADE, so erasing
  a workspace removes its dashboards), its title, the sentence it was made from, its audience, whether Auto made
  it, who made and who last changed it (each SET NULL when that person goes) and when. One index serves a
  workspace's list, newest change first. Its versions are rows of ``page_documents``, which is not changed.
* ``dashboard_feed_values``: one row for each tool feed of a dashboard's shown version, keyed by the dashboard
  (ON DELETE CASCADE) and the feed's key: the workspace (ON DELETE CASCADE), the digest of the definition it ran,
  its state, the shaped data of its last good run, a sentence for its last failure, when it ran, how long it took,
  how many runs failed in a row, and when it runs next. One index finds the feeds that are due, one a
  workspace's feeds.

``core/models/dashboards.py`` declares the same shapes; ``tests/test_prd300_w1_dashboards_migration.py`` holds them
together.

Safe over a database the models already built: each table and index is made only when it is missing, so running
it twice changes nothing. It writes no row and changes no existing value. The downgrade removes both tables.

Revision ID: prd300_w1_dashboards_20261210
Revises: rooms_member_last_read_at_20261210
Create Date: 2026-12-10
"""
from alembic import op

revision = "prd300_w1_dashboards_20261210"
down_revision = "rooms_member_last_read_at_20261210"
branch_labels = None
depends_on = None

_DASHBOARDS = """
CREATE TABLE IF NOT EXISTS dashboards (
    id UUID PRIMARY KEY,
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    title VARCHAR(120) NOT NULL,
    described_as TEXT,
    audience VARCHAR(16) NOT NULL,
    made_by_auto BOOLEAN NOT NULL,
    created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    updated_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
);
"""

_DASHBOARDS_INDEX = (
    "CREATE INDEX IF NOT EXISTS ix_dashboards_workspace_updated ON dashboards (workspace_id, updated_at);"
)

_FEED_VALUES = """
CREATE TABLE IF NOT EXISTS dashboard_feed_values (
    dashboard_id UUID NOT NULL REFERENCES dashboards(id) ON DELETE CASCADE,
    feed_key VARCHAR(32) NOT NULL,
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    definition_digest VARCHAR(64) NOT NULL,
    status VARCHAR(16) NOT NULL,
    data JSONB,
    error VARCHAR(500),
    fetched_at TIMESTAMP WITH TIME ZONE,
    duration_ms INTEGER,
    failures INTEGER NOT NULL,
    next_run_at TIMESTAMP WITH TIME ZONE,
    PRIMARY KEY (dashboard_id, feed_key)
);
"""

_FEED_VALUES_NEXT_RUN = (
    "CREATE INDEX IF NOT EXISTS ix_dashboard_feed_values_next_run ON dashboard_feed_values (next_run_at);"
)
_FEED_VALUES_WORKSPACE = (
    "CREATE INDEX IF NOT EXISTS ix_dashboard_feed_values_workspace ON dashboard_feed_values (workspace_id);"
)

_UPGRADE = (_DASHBOARDS, _DASHBOARDS_INDEX, _FEED_VALUES, _FEED_VALUES_NEXT_RUN, _FEED_VALUES_WORKSPACE)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in (
        "DROP TABLE IF EXISTS dashboard_feed_values;",
        "DROP TABLE IF EXISTS dashboards;",
    ):
        op.execute(statement)
