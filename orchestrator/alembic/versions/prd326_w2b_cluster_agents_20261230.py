"""PRD-326 Wave 2B: create ``pdlc_cluster_agents`` and ``pdlc_cluster_jobs`` tables.

Idempotent under ``create_all``: checks inspector table and index existence before
creating or dropping objects.

Revision ID: prd326_w2b_cluster_agents_20261230
Revises: prd326_w2a_automation_blueprints_20261230
Create Date: 2026-12-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd326_w2b_cluster_agents_20261230"
down_revision = "prd326_w2a_automation_blueprints_20261230"
branch_labels = None
depends_on = None

_AGENTS_TABLE = "pdlc_cluster_agents"
_JOBS_TABLE = "pdlc_cluster_jobs"

_AGENT_STATUS_CHECK = "status IN ('pending_registration', 'online', 'degraded', 'offline', 'revoked')"
_JOB_TYPE_CHECK = "job_type IN ('deploy', 'sync_secret', 'rollback', 'ephemeral_sandbox_check')"
_JOB_STATUS_CHECK = "status IN ('queued', 'leased', 'running', 'succeeded', 'failed', 'rolled_back', 'expired')"

_AGENT_INDEXES = (
    ("ix_pdlc_cluster_agents_workspace_id", ["workspace_id"], False),
)
_JOB_INDEXES = (
    ("ix_pdlc_cluster_jobs_workspace_id", ["workspace_id"], False),
    ("ix_pdlc_cluster_jobs_cluster_agent_id", ["cluster_agent_id"], False),
    ("ix_pdlc_cluster_jobs_promotion_id", ["promotion_id"], False),
    ("ix_pdlc_cluster_jobs_agent_status", ["cluster_agent_id", "status"], False),
)


def _has_table(inspector: sa.Inspector, table_name: str) -> bool:
    return table_name in inspector.get_table_names()


def _index_names(inspector: sa.Inspector, table_name: str) -> set[str]:
    if not _has_table(inspector, table_name):
        return set()
    return {str(idx.get("name") or "") for idx in inspector.get_indexes(table_name)}


def _create_agents_table() -> None:
    op.create_table(
        _AGENTS_TABLE,
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("workspace_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("cluster_slug", sa.String(length=120), nullable=False),
        sa.Column("allowed_namespaces", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("sandbox_namespace", sa.String(length=120), nullable=True),
        sa.Column("managed_secret_names", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("key_id", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("agent_public_key_ed25519", sa.Text(), nullable=False, server_default=""),
        sa.Column("secret_encryption_public_key_x25519", sa.Text(), nullable=False, server_default=""),
        sa.Column("bootstrap_token_hash", sa.String(length=64), nullable=True, unique=True),
        sa.Column("bootstrap_token_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("bootstrap_token_consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("poll_credential_hash", sa.String(length=64), nullable=True, unique=True),
        sa.Column("poll_credential_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending_registration"),
        sa.Column("agent_version", sa.String(length=32), nullable=True),
        sa.Column("last_heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("capabilities", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("created_by", sa.Integer(), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("workspace_id", "cluster_slug", name="uq_pdlc_cluster_agents_ws_slug"),
        sa.CheckConstraint(_AGENT_STATUS_CHECK, name="ck_pdlc_cluster_agents_status"),
    )


def _create_jobs_table() -> None:
    op.create_table(
        _JOBS_TABLE,
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("workspace_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("cluster_agent_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_cluster_agents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("promotion_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_environment_promotions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("job_type", sa.String(length=32), nullable=False),
        sa.Column("target_namespace", sa.String(length=120), nullable=False),
        sa.Column("key_id", sa.String(length=64), nullable=False),
        sa.Column("nonce", sa.String(length=64), nullable=False, unique=True),
        sa.Column("signed_envelope", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="queued"),
        sa.Column("leased_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("result_summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(_JOB_TYPE_CHECK, name="ck_pdlc_cluster_jobs_job_type"),
        sa.CheckConstraint(_JOB_STATUS_CHECK, name="ck_pdlc_cluster_jobs_status"),
    )


def _ensure_indexes(inspector: sa.Inspector, table_name: str, indexes: tuple) -> None:
    existing = _index_names(inspector, table_name)
    for name, cols, unique in indexes:
        if name not in existing:
            op.create_index(name, table_name, cols, unique=unique)


def _drop_table_and_indexes(inspector: sa.Inspector, table_name: str, indexes: tuple) -> None:
    if not _has_table(inspector, table_name):
        return
    existing = _index_names(inspector, table_name)
    for name, _, _ in reversed(indexes):
        if name in existing:
            op.drop_index(name, table_name=table_name)
    op.drop_table(table_name)


def upgrade() -> None:
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    if not _has_table(inspector, _AGENTS_TABLE):
        _create_agents_table()
    if not _has_table(inspector, _JOBS_TABLE):
        _create_jobs_table()
    inspector = sa.inspect(conn)
    _ensure_indexes(inspector, _AGENTS_TABLE, _AGENT_INDEXES)
    _ensure_indexes(inspector, _JOBS_TABLE, _JOB_INDEXES)


def downgrade() -> None:
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    _drop_table_and_indexes(inspector, _JOBS_TABLE, _JOB_INDEXES)
    _drop_table_and_indexes(inspector, _AGENTS_TABLE, _AGENT_INDEXES)
