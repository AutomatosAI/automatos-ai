"""Throwaway built-in module prd288.tables-alpha, revision 2: the items table gains a note.

Revision ID: alpha_0002
Revises: alpha_0001
"""
from alembic import op
import sqlalchemy as sa

revision = "alpha_0002"
down_revision = "alpha_0001"
branch_labels = None
depends_on = None

TABLE = "m_prd288__tables_alpha__items"


def upgrade() -> None:
    """Add the note column."""
    op.add_column(TABLE, sa.Column("note", sa.Text, nullable=True))


def downgrade() -> None:
    """Drop the note column."""
    op.drop_column(TABLE, "note")
