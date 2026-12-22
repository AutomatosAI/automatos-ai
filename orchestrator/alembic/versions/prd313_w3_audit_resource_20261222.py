"""PRD-313 US-301: an index for the history of one thing, such as who changed this agent.

Built without locking the table, so it runs outside a transaction. Changes no row, and is safe to run again.
"""
import sqlalchemy as sa
from alembic import op

revision = "prd313_w3_audit_resource_20261222"
down_revision = "prd313_w2_audit_seals_20261222"
branch_labels = None
depends_on = None

_INDEX = "ix_audit_logs_resource"


def upgrade() -> None:
    with op.get_context().autocommit_block():
        cut_short = op.get_bind().execute(sa.text(
            "SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = :name AND NOT i.indisvalid"), {"name": _INDEX}).first()
        if cut_short:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_INDEX}")
        op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_INDEX} ON audit_logs "
                   "(workspace_id, resource_type, resource_id, created_at) WHERE resource_id IS NOT NULL")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_INDEX}")
