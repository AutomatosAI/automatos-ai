"""PRD-313 US-303: legal holds, the erasures that wait for them, and a workspace's own retention window.

Three new tables. Changes no row, and is safe to run again.
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd313_w3_legal_holds_20261222"
down_revision = "prd313_w3_audit_resource_20261222"
branch_labels = None
depends_on = None

_TABLES = ("legal_holds", "waiting_erasures", "audit_windows")


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table(_TABLES[0]):  # a database that create_all built has all three
        return
    uuid = postgresql.UUID(as_uuid=True)
    op.create_table(
        "legal_holds",
        sa.Column("id", uuid, primary_key=True),
        sa.Column("workspace_id", uuid, nullable=False),
        sa.Column("covers", sa.String(20), nullable=False),
        sa.Column("person", sa.String(255), nullable=True),
        sa.Column("account_id", sa.Integer(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("placed_by", sa.Integer(), nullable=True),
        sa.Column("by_operator", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("placed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("lifted_by", sa.Integer(), nullable=True),
        sa.Column("lifted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("covers IN ('workspace', 'person')", name="ck_legal_holds_covers"),
        sa.CheckConstraint("covers = 'workspace' OR person IS NOT NULL OR lifted_at IS NOT NULL", name="ck_legal_holds_person"),
    )
    op.create_index("ix_legal_holds_workspace", "legal_holds", ["workspace_id"])
    op.create_index("ix_legal_holds_in_force", "legal_holds", ["workspace_id"], postgresql_where=sa.text("lifted_at IS NULL"))
    op.create_table(
        "waiting_erasures",
        sa.Column("id", uuid, primary_key=True),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("workspace_id", uuid, nullable=True),
        sa.Column("subjects", postgresql.JSONB(), nullable=False),
        sa.Column("reference", sa.String(32), nullable=False),
        sa.Column("requested_by", sa.String(255), nullable=False),
        sa.Column("asked_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("tried_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.execute("CREATE UNIQUE INDEX ux_waiting_erasures_what ON waiting_erasures "
               "(kind, coalesce(workspace_id, '00000000-0000-0000-0000-000000000000'::uuid), md5(subjects::text), "
               "(CASE WHEN kind = 'audit_rows' THEN reference ELSE '' END))")
    op.create_table(
        "audit_windows",
        sa.Column("workspace_id", uuid, primary_key=True),
        sa.Column("days", sa.Integer(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("set_by", sa.Integer(), nullable=True),
        sa.Column("set_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )


def downgrade() -> None:
    for table in _TABLES:
        op.execute(f"DROP TABLE IF EXISTS {table}")
