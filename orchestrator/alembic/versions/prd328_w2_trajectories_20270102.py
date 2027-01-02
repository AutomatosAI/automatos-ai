"""PRD-328 Wave 2: create ``trajectories`` metadata index table.

Idempotent under ``create_all``: checks inspector table and index existence before
creating or dropping objects.

Revision ID: prd328_w2_trajectories_20270102
Revises: prd326_w2b_cluster_agents_20261230
Create Date: 2027-01-02
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd328_w2_trajectories_20270102"
down_revision = "prd326_w2b_cluster_agents_20261230"
branch_labels = None
depends_on = None

_TABLE = "trajectories"
_INDEXES = (
    ("ix_trajectories_workspace_created", ["workspace_id", "created_at"]),
    ("ix_trajectories_workspace_source", ["workspace_id", "source_kind", "source_id"]),
    ("ix_trajectories_expires_at", ["expires_at"]),
    ("ix_trajectories_created_by", ["created_by"]),
)


def _has_table(inspector: sa.Inspector, table_name: str) -> bool:
    return table_name in set(inspector.get_table_names())


def _existing_indexes(inspector: sa.Inspector, table_name: str) -> set[str]:
    return {idx["name"] for idx in inspector.get_indexes(table_name) if idx.get("name")}


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not _has_table(inspector, _TABLE):
        op.create_table(
            _TABLE,
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
            sa.Column(
                "workspace_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("source_kind", sa.String(32), nullable=False),
            sa.Column("source_id", sa.String(128), nullable=True),
            sa.Column("source_runtime", sa.String(64), nullable=False, server_default="automatos"),
            sa.Column("status", sa.String(32), nullable=False, server_default="completed"),
            sa.Column("title", sa.String(255), nullable=False, server_default=""),
            sa.Column("otel_trace_id", sa.String(64), nullable=True),
            sa.Column("trajectory_sha256", sa.String(64), nullable=False),
            sa.Column("storage_key", sa.String(512), nullable=True),
            sa.Column("inline_jsonl", sa.Text(), nullable=True),
            sa.Column("blob_digests", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("step_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("action_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("failed_action_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("canonical_action_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
            sa.Column("output_tokens", sa.BigInteger(), nullable=False, server_default="0"),
            sa.Column("estimated_cost_usd", sa.Float(), nullable=False, server_default="0"),
            sa.Column("interrupted_actions", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("pii_redacted", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        )
        inspector = sa.inspect(bind)

    existing = _existing_indexes(inspector, _TABLE)
    for name, cols in _INDEXES:
        if name not in existing:
            op.create_index(name, _TABLE, cols, unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not _has_table(inspector, _TABLE):
        return
    existing = _existing_indexes(inspector, _TABLE)
    for name, _cols in reversed(_INDEXES):
        if name in existing:
            op.drop_index(name, table_name=_TABLE)
    op.drop_table(_TABLE)
