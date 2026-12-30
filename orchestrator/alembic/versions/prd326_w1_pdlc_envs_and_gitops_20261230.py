"""PRD-326 Wave 1: create ``pdlc_app_environments`` and ``pdlc_environment_promotions`` tables
and add additive ``env_preset`` / ``deploy_bridge_mode`` columns on ``pdlc_apps``.

Idempotent under ``create_all``: checks inspector table, column, and index existence
before creating or dropping objects.

Revision ID: prd326_w1_pdlc_envs_and_gitops_20261230
Revises: prd325_w3_compound_learnings_20261229
Create Date: 2026-12-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd326_w1_pdlc_envs_and_gitops_20261230"
down_revision = "prd325_w3_compound_learnings_20261229"
branch_labels = None
depends_on = None

_APPS_TABLE = "pdlc_apps"
_ENVS_TABLE = "pdlc_app_environments"
_PROMOS_TABLE = "pdlc_environment_promotions"

_GUARDRAILS_CHECK = "guardrail_mode IN ('sandbox', 'allowlist', 'live')"
_BRIDGES_CHECK = "deploy_bridge_mode IN ('gitops_pr', 'cluster_agent', 'custom_executor')"
_PROMO_STATUS_CHECK = (
    "status IN ('pending', 'awaiting_approval', 'pr_opened', 'deploying', "
    "'verifying', 'live', 'failed', 'rolled_back')"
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


def _create_environments_table() -> None:
    op.create_table(
        _ENVS_TABLE,
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("workspace_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("app_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_apps.id", ondelete="CASCADE"), nullable=False),
        sa.Column("env_name", sa.String(length=32), nullable=False),
        sa.Column("stage_order", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("namespace", sa.String(length=120), nullable=False),
        sa.Column("guardrail_mode", sa.String(length=32), nullable=False, server_default="sandbox"),
        sa.Column("require_human_approval", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("replicas", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("deploy_bridge_mode", sa.String(length=32), nullable=False, server_default="gitops_pr"),
        sa.Column("bridge_config", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("network_policy_egress_hosts", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("resource_quota", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("last_deployed_digest", sa.String(length=128), nullable=True),
        sa.Column("last_release_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_releases.id", ondelete="SET NULL"), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="configured"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("workspace_id", "app_id", "env_name", name="uq_pdlc_app_envs_ws_app_name"),
        sa.CheckConstraint(_GUARDRAILS_CHECK, name="ck_pdlc_app_envs_guardrail_mode"),
        sa.CheckConstraint(_BRIDGES_CHECK, name="ck_pdlc_app_envs_bridge_mode"),
    )


def _create_promotions_table() -> None:
    op.create_table(
        _PROMOS_TABLE,
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("workspace_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("app_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_apps.id", ondelete="CASCADE"), nullable=False),
        sa.Column("environment_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_app_environments.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source_run_id", sa.Uuid(as_uuid=True), sa.ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True),
        sa.Column("release_id", sa.Uuid(as_uuid=True), sa.ForeignKey("pdlc_releases.id", ondelete="SET NULL"), nullable=True),
        sa.Column("blueprint_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("image_digest", sa.String(length=128), nullable=False),
        sa.Column("commit_sha", sa.String(length=64), nullable=False),
        sa.Column("approval_grant_id", sa.Integer(), sa.ForeignKey("approval_grants.id", ondelete="SET NULL"), nullable=True),
        sa.Column("gitops_pr_url", sa.String(length=512), nullable=True),
        sa.Column("gitops_pr_number", sa.Integer(), nullable=True),
        sa.Column("cluster_job_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
        sa.Column("health_summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("promoted_by", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(_PROMO_STATUS_CHECK, name="ck_pdlc_env_promotions_status"),
    )


def _ensure_app_columns(inspector: sa.Inspector) -> None:
    if not _has_table(inspector, _APPS_TABLE):
        return
    cols = _column_names(inspector, _APPS_TABLE)
    if "env_preset" not in cols:
        op.add_column(
            _APPS_TABLE,
            sa.Column("env_preset", sa.String(length=32), nullable=True, server_default="three_stage_k8s"),
        )
    if "deploy_bridge_mode" not in cols:
        op.add_column(
            _APPS_TABLE,
            sa.Column("deploy_bridge_mode", sa.String(length=32), nullable=True, server_default="gitops_pr"),
        )


def _ensure_indexes(inspector: sa.Inspector) -> None:
    env_indexes = _index_names(inspector, _ENVS_TABLE)
    if "ix_pdlc_app_environments_workspace_id" not in env_indexes:
        op.create_index("ix_pdlc_app_environments_workspace_id", _ENVS_TABLE, ["workspace_id"], unique=False)
    if "ix_pdlc_app_environments_app_id" not in env_indexes:
        op.create_index("ix_pdlc_app_environments_app_id", _ENVS_TABLE, ["app_id"], unique=False)

    promo_indexes = _index_names(inspector, _PROMOS_TABLE)
    for name, col in (
        ("ix_pdlc_env_promotions_workspace_id", "workspace_id"),
        ("ix_pdlc_env_promotions_app_id", "app_id"),
        ("ix_pdlc_env_promotions_env_id", "environment_id"),
        ("ix_pdlc_env_promotions_source_run_id", "source_run_id"),
    ):
        if name not in promo_indexes:
            op.create_index(name, _PROMOS_TABLE, [col], unique=False)


def upgrade() -> None:
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    _ensure_app_columns(inspector)
    if not _has_table(inspector, _ENVS_TABLE):
        _create_environments_table()
    if not _has_table(inspector, _PROMOS_TABLE):
        _create_promotions_table()
    inspector = sa.inspect(conn)
    _ensure_indexes(inspector)


def downgrade() -> None:
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    if _has_table(inspector, _PROMOS_TABLE):
        existing = _index_names(inspector, _PROMOS_TABLE)
        for name in (
            "ix_pdlc_env_promotions_source_run_id",
            "ix_pdlc_env_promotions_env_id",
            "ix_pdlc_env_promotions_app_id",
            "ix_pdlc_env_promotions_workspace_id",
        ):
            if name in existing:
                op.drop_index(name, table_name=_PROMOS_TABLE)
        op.drop_table(_PROMOS_TABLE)

    if _has_table(inspector, _ENVS_TABLE):
        existing = _index_names(inspector, _ENVS_TABLE)
        for name in ("ix_pdlc_app_environments_app_id", "ix_pdlc_app_environments_workspace_id"):
            if name in existing:
                op.drop_index(name, table_name=_ENVS_TABLE)
        op.drop_table(_ENVS_TABLE)

    if _has_table(inspector, _APPS_TABLE):
        cols = _column_names(inspector, _APPS_TABLE)
        if "deploy_bridge_mode" in cols:
            op.drop_column(_APPS_TABLE, "deploy_bridge_mode")
        if "env_preset" in cols:
            op.drop_column(_APPS_TABLE, "env_preset")
