"""PRD-313 US-401: how far each reader of the audit log's feed got.

One new table. Changes no row, and is safe to run again.
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd313_w4_feed_readers_20261222"
down_revision = "prd313_w3_legal_holds_20261222"
branch_labels = None
depends_on = None

_TABLE = "audit_feed_readers"


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table(_TABLE):  # a database that create_all built has it
        return
    uuid = postgresql.UUID(as_uuid=True)
    op.create_table(
        _TABLE,
        sa.Column("api_key_id", uuid, sa.ForeignKey("sdk_api_keys.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("workspace_id", uuid, nullable=False),
        sa.Column("seal", sa.Integer(), nullable=False),
        sa.Column("row_id", sa.Integer(), nullable=True),
        sa.Column("read_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_audit_feed_readers_workspace", _TABLE, ["workspace_id"])


def downgrade() -> None:
    op.execute(f"DROP TABLE IF EXISTS {_TABLE}")
