"""Throwaway built-in module prd288.tables-alpha, revision 1: its items table.

Revision ID: alpha_0001
Revises:
"""
from alembic import op
import sqlalchemy as sa

revision = "alpha_0001"
down_revision = None
branch_labels = None
depends_on = None

TABLE = "m_prd288__tables_alpha__items"


def upgrade() -> None:
    """Make the items table, with a workspace_id column."""
    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("workspace_id", sa.Uuid, nullable=False),
        sa.Column("name", sa.String(100), nullable=False),
    )


def downgrade() -> None:
    """Drop the items table."""
    op.drop_table(TABLE)
