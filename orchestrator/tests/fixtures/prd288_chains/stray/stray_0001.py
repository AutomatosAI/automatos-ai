"""Throwaway built-in module prd288.tables-stray, revision 1: a table off the module's prefix, which the chain
environment refuses (the run is rolled back).

Revision ID: stray_0001
Revises:
"""
from alembic import op
import sqlalchemy as sa

revision = "stray_0001"
down_revision = None
branch_labels = None
depends_on = None

TABLE = "prd288_stray_not_prefixed"


def upgrade() -> None:
    """Make a table whose name does not start with m_prd288__tables_stray__."""
    op.create_table(TABLE, sa.Column("id", sa.Integer, primary_key=True))


def downgrade() -> None:
    """Drop it."""
    op.drop_table(TABLE)
