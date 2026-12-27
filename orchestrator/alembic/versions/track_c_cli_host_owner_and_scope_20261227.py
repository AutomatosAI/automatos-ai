"""Track C (IDEA-067): add owner_user_id and access_scope to cli_hosts for SaaS remote cli-host isolation.

Revision ID: track_c_cli_host_owner_and_scope_20261227
Revises: prd321_w3_pdlc_release_and_after_20261226
Create Date: 2026-12-27 12:40:00
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "track_c_cli_host_owner_and_scope_20261227"
down_revision = "prd321_w3_pdlc_release_and_after_20261226"
branch_labels = None
depends_on = None


def _has_column(table: str, column: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    return any(col["name"] == column for col in inspector.get_columns(table))


def _has_index(table: str, index_name: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    return any(idx["name"] == index_name for idx in inspector.get_indexes(table))


def upgrade() -> None:
    if not _has_column("cli_hosts", "owner_user_id"):
        op.add_column(
            "cli_hosts",
            sa.Column(
                "owner_user_id",
                sa.Integer(),
                sa.ForeignKey("users.id", ondelete="SET NULL"),
                nullable=True,
            ),
        )
    if not _has_column("cli_hosts", "access_scope"):
        op.add_column(
            "cli_hosts",
            sa.Column("access_scope", sa.String(length=24), nullable=False, server_default="private"),
        )
    if not _has_index("cli_hosts", "ix_cli_hosts_owner_user_id"):
        op.create_index("ix_cli_hosts_owner_user_id", "cli_hosts", ["owner_user_id"])


def downgrade() -> None:
    if _has_index("cli_hosts", "ix_cli_hosts_owner_user_id"):
        op.drop_index("ix_cli_hosts_owner_user_id", table_name="cli_hosts")
    if _has_column("cli_hosts", "access_scope"):
        op.drop_column("cli_hosts", "access_scope")
    if _has_column("cli_hosts", "owner_user_id"):
        op.drop_column("cli_hosts", "owner_user_id")
