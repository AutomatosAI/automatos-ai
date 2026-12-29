"""PRD-325 Wave 3: create ``pdlc_compound_learnings`` table and partial unique index.

Idempotent under ``create_all``: checks inspector table and index existence before
creating or dropping objects.

Revision ID: prd325_w3_compound_learnings_20261229
Revises: prd324_w3_stage2_drop_legacy_alerts_unique_20261229
Create Date: 2026-12-29
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd325_w3_compound_learnings_20261229"
down_revision = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"
branch_labels = None
depends_on = None

_TABLE = "pdlc_compound_learnings"
_UQ_FP_INDEX = "uq_pdlc_compound_workspace_fp"
_IX_WS = "ix_pdlc_compound_learnings_workspace_id"
_IX_FP = "ix_pdlc_compound_learnings_fingerprint"
_IX_WS_STATUS = "ix_pdlc_compound_ws_status"

_KINDS_CHECK = "kind IN ('invariant', 'pitfall', 'test_case', 'spec_delta')"
_STATUS_CHECK = "status IN ('pending', 'patch_proposed', 'merged', 'applied_to_memory', 'rejected', 'superseded')"


def _has_table(inspector: sa.Inspector, table_name: str) -> bool:
    return table_name in inspector.get_table_names()


def _index_names(inspector: sa.Inspector, table_name: str) -> set[str]:
    if not _has_table(inspector, table_name):
        return set()
    return {str(idx.get("name") or "") for idx in inspector.get_indexes(table_name)}


def _create_table() -> None:
    op.create_table(
        _TABLE,
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("workspace_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("app_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_apps.id", ondelete="SET NULL"), nullable=True),
        sa.Column("source_run_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("fingerprint", sa.String(length=64), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("title", sa.String(length=240), nullable=False),
        sa.Column("statement", sa.Text(), nullable=False),
        sa.Column("target_artifact", sa.String(length=255), nullable=False),
        sa.Column("provenance", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("evidence_summary", sa.Text(), nullable=False),
        sa.Column("test_evidence_path", sa.String(length=512), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("stage_b1_decision", sa.String(length=32), nullable=False),
        sa.Column("stage_b2_nli", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("decision", sa.String(length=32), nullable=False),
        sa.Column("reason_code", sa.String(length=64), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("conflicting_rule_ids", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("duplicate_of_rule_id", sa.String(length=128), nullable=True),
        sa.Column("stale_paths", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("supersede_approval_grant_id", sa.Integer(), sa.ForeignKey("approval_grants.id", ondelete="SET NULL"), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
        sa.Column("proposed_pr_url", sa.String(length=512), nullable=True),
        sa.Column("patch_diff_sha256", sa.String(length=64), nullable=True),
        sa.Column("academy_drill", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_by_user_id", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(_KINDS_CHECK, name="ck_pdlc_compound_learnings_kind"),
        sa.CheckConstraint(_STATUS_CHECK, name="ck_pdlc_compound_learnings_status"),
    )


def _ensure_indexes(existing: set[str]) -> None:
    if _IX_WS not in existing:
        op.create_index(_IX_WS, _TABLE, ["workspace_id"], unique=False)
    if _IX_FP not in existing:
        op.create_index(_IX_FP, _TABLE, ["fingerprint"], unique=False)
    if _IX_WS_STATUS not in existing:
        op.create_index(_IX_WS_STATUS, _TABLE, ["workspace_id", "status"], unique=False)
    if _UQ_FP_INDEX not in existing:
        op.create_index(
            _UQ_FP_INDEX,
            _TABLE,
            ["workspace_id", "fingerprint"],
            unique=True,
            postgresql_where=sa.text("status NOT IN ('rejected', 'superseded')"),
        )


def upgrade() -> None:
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    if not _has_table(inspector, _TABLE):
        _create_table()
        inspector = sa.inspect(conn)
    _ensure_indexes(existing=_index_names(inspector, _TABLE))


def downgrade() -> None:
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    if not _has_table(inspector, _TABLE):
        return
    existing = _index_names(inspector, _TABLE)
    for idx_name in (_UQ_FP_INDEX, _IX_WS_STATUS, _IX_FP, _IX_WS):
        if idx_name in existing:
            op.drop_index(idx_name, table_name=_TABLE)
    op.drop_table(_TABLE)
