"""Throwaway built-in module prd288.tables-beta, revision 1: its notes table.

Revision ID: beta_0001
Revises:
"""
from alembic import op
import sqlalchemy as sa

revision = "beta_0001"
down_revision = None
branch_labels = None
depends_on = None

TABLE = "m_prd288__tables_beta__notes"


def upgrade() -> None:
    """Make the notes table."""
    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("body", sa.Text, nullable=False),
    )


def downgrade() -> None:
    """Drop the notes table."""
    op.drop_table(TABLE)
