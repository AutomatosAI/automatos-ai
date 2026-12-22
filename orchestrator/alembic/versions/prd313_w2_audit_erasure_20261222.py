"""PRD-313 US-201: the audit log stands on its own.

* Its foreign keys to ``workspaces`` and ``users`` go. A delete there changed or removed audit rows by itself; now
  ``services.audit_erasure`` does what an erasure asks for, and checks daily for one it missed.
* ``actor_erased`` and ``content_erased``: that a person's right to erasure emptied a part of a row.
* ``audit_receipts``: what is kept when rows go.

Safe to run again, and on a database that ``create_all`` made. ``downgrade`` puts the foreign keys back, so it first
does to rows of a missing workspace or person what they would have done. The receipts go with their table.
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd313_w2_audit_erasure_20261222"
down_revision = "prd311_w1_allow_agent_read_20261216"
branch_labels = None
depends_on = None

_PARTS = ("actor_erased", "content_erased")


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    inspector = sa.inspect(op.get_bind())
    for key in inspector.get_foreign_keys("audit_logs"):
        op.drop_constraint(key["name"], "audit_logs", type_="foreignkey")
    for part in _PARTS:
        op.execute(f"ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS {part} BOOLEAN NOT NULL DEFAULT false")
    if not inspector.has_table("audit_receipts"):
        op.create_table(
            "audit_receipts",
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
            sa.Column("kind", sa.String(30), nullable=False),
            sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=True),
            sa.Column("body", postgresql.JSONB(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        )
        op.create_index("ix_audit_receipts_workspace_id", "audit_receipts", ["workspace_id"])
    op.execute("SET LOCAL lock_timeout TO DEFAULT")


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute("DROP TABLE IF EXISTS audit_receipts")
    for part in _PARTS:
        op.execute(f"ALTER TABLE audit_logs DROP COLUMN IF EXISTS {part}")
    op.execute("DELETE FROM audit_logs a WHERE workspace_id IS NOT NULL "
               "AND NOT EXISTS (SELECT 1 FROM workspaces w WHERE w.id = a.workspace_id)")
    op.execute("UPDATE audit_logs a SET user_id = NULL WHERE user_id IS NOT NULL "
               "AND NOT EXISTS (SELECT 1 FROM users u WHERE u.id = a.user_id)")
    op.create_foreign_key("audit_logs_workspace_id_fkey", "audit_logs", "workspaces", ["workspace_id"], ["id"], ondelete="CASCADE")
    op.create_foreign_key("audit_logs_user_id_fkey", "audit_logs", "users", ["user_id"], ["id"], ondelete="SET NULL")
    op.execute("SET LOCAL lock_timeout TO DEFAULT")
