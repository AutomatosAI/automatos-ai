"""PRD-326 Wave 2A: create ``pdlc_automation_blueprints`` table.

Idempotent under ``create_all``: checks inspector table, column, and index
existence before creating or dropping objects.

Revision ID: prd326_w2a_automation_blueprints_20261230
Revises: prd326_w1_pdlc_envs_and_gitops_20261230
Create Date: 2026-12-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd326_w2a_automation_blueprints_20261230"
down_revision = "prd326_w1_pdlc_envs_and_gitops_20261230"
branch_labels = None
depends_on = None

_TABLE = "pdlc_automation_blueprints"
_STATUS_CHECK = "status IN ('draft', 'staged', 'awaiting_prod_approval', 'active', 'superseded', 'failed')"
_INDEXES = (
    ("ix_pdlc_automation_blueprints_workspace_id", "workspace_id"),
    ("ix_pdlc_automation_blueprints_app_id", "app_id"),
    ("ix_pdlc_automation_blueprints_source_run_id", "source_run_id"),
)


def _has_table(inspector: sa.Inspector, table_name: str) -> bool:
    return table_name in inspector.get_table_names()


def _column_names(inspector: sa.Inspector, table_name: str) -> set[str]:
    if not _has_table(inspector, table_name):
        return set()
    return {str(col.get("name") or "") for col in inspector.get_columns(table_name)}


def _index_names(inspector: sa.Inspector, table_name: str) -> set[str]:
    if not _has_table(inspector, table_name):
        return set()
    return {str(idx.get("name") or "") for idx in inspector.get_indexes(table_name)}


def _create_table() -> None:
    op.create_table(
        _TABLE,
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("workspace_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("app_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_apps.id", ondelete="CASCADE"), nullable=False),
        sa.Column("spec_deliverable_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("source_run_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True),
        sa.Column("trigger_event", sa.String(length=120), nullable=False),
        sa.Column("webhook_profile", sa.String(length=32), nullable=False, server_default="ddef_hmac"),
        sa.Column("blueprint_yaml", sa.Text(), nullable=False),
        sa.Column("companion_workflow_ids", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("secret_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("prod_approval_grant_id", sa.Integer(), sa.ForeignKey("approval_grants.id", ondelete="SET NULL"), nullable=True),
        sa.Column("digest_sha256", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="draft"),
        sa.Column("created_by", sa.Integer(), nullable=True),
        sa.Column("staged_by", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(_STATUS_CHECK, name="ck_pdlc_automation_blueprints_status"),
    )


def _ensure_missing_columns(inspector: sa.Inspector) -> None:
    cols = _column_names(inspector, _TABLE)
    if "staged_by" not in cols:
        op.add_column(_TABLE, sa.Column("staged_by", sa.Integer(), nullable=True))


def _ensure_indexes(inspector: sa.Inspector) -> None:
    existing = _index_names(inspector, _TABLE)
    for name, col in _INDEXES:
        if name not in existing:
            op.create_index(name, _TABLE, [col], unique=False)


def upgrade() -> None:
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    if not _has_table(inspector, _TABLE):
        _create_table()
    else:
        _ensure_missing_columns(inspector)
    inspector = sa.inspect(conn)
    _ensure_indexes(inspector)


def downgrade() -> None:
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    if not _has_table(inspector, _TABLE):
        return
    existing = _index_names(inspector, _TABLE)
    for name, _ in reversed(_INDEXES):
        if name in existing:
            op.drop_index(name, table_name=_TABLE)
    op.drop_table(_TABLE)
