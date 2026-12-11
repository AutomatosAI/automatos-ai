"""When a dashboard's tool feed last ran: one new column (11 Dec 2026).

PRD-300, dashboards, Wave 2 (§5.13, US-201): ``dashboard_feed_values.tried_at``, a nullable time with its zone. The
timer sets it on every run of a feed, whether the run worked or not, so a tile can say when its feed was last
tried beside when it last fetched good data (``fetched_at``). A row a feed has never run for holds none.

``core/models/dashboards.py`` declares the same column; ``tests/test_prd300_w2_feed_tried_at_migration.py`` holds
them together.

Safe over a database the models already built: the column is added only when it is missing, so running it twice
changes nothing. It writes no row and changes no existing value; ``lock_timeout`` bounds the wait for the table's
lock. The downgrade removes the column.

Revision ID: prd300_w2_feed_tried_at_20261211
Revises: agents_slug_per_workspace_20261211
Create Date: 2026-12-11
"""
from alembic import op

revision = "prd300_w2_feed_tried_at_20261211"
down_revision = "agents_slug_per_workspace_20261211"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"
_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
_ADD_TRIED_AT = "ALTER TABLE dashboard_feed_values ADD COLUMN IF NOT EXISTS tried_at TIMESTAMP WITH TIME ZONE;"


def upgrade() -> None:
    for statement in (_SET_LOCK_TIMEOUT, _ADD_TRIED_AT, _DEFAULT_LOCK_TIMEOUT):
        op.execute(statement)


def downgrade() -> None:
    for statement in (
        _SET_LOCK_TIMEOUT,
        "ALTER TABLE dashboard_feed_values DROP COLUMN IF EXISTS tried_at;",
        _DEFAULT_LOCK_TIMEOUT,
    ):
        op.execute(statement)
