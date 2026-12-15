"""PRD-309 Wave 1: External secret sources on credentials + GDPR-retaining credential audit logs.

Revision ID: prd309_w1_credential_sources_20261215
Revises: prd308_w3_threshold_alerts_20261215
Create Date: 2026-12-15
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "prd309_w1_credential_sources_20261215"
down_revision = "prd308_w3_threshold_alerts_20261215"
branch_labels = None
depends_on = None


def _replace_audit_fk(inspector: sa.Inspector, *, name: str, ondelete: str) -> None:
    for fk in inspector.get_foreign_keys("credential_audit_logs"):
        if fk.get("constrained_columns") == ["credential_id"] and fk.get("referred_table") == "credentials":
            if fk.get("name"):
                op.drop_constraint(fk["name"], "credential_audit_logs", type_="foreignkey")
    op.create_foreign_key(
        name,
        "credential_audit_logs",
        "credentials",
        ["credential_id"],
        ["id"],
        ondelete=ondelete,
    )


def _upgrade_credentials(inspector: sa.Inspector) -> None:
    cred_cols = {c["name"] for c in inspector.get_columns("credentials")}
    if "source_kind" not in cred_cols:
        op.add_column(
            "credentials",
            sa.Column("source_kind", sa.String(length=32), nullable=False, server_default="internal_encrypted"),
        )
    if "external_source_config" not in cred_cols:
        op.add_column(
            "credentials",
            sa.Column("external_source_config", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        )
    op.alter_column("credentials", "encrypted_data", existing_type=sa.Text(), nullable=True)
    existing_checks = {ck["name"] for ck in inspector.get_check_constraints("credentials")}
    if "ck_credentials_source_kind_storage" not in existing_checks:
        op.create_check_constraint(
            "ck_credentials_source_kind_storage",
            "credentials",
            "(source_kind = 'internal_encrypted' AND encrypted_data IS NOT NULL) "
            "OR (source_kind <> 'internal_encrypted' AND encrypted_data IS NULL AND external_source_config IS NOT NULL)",
        )


def _upgrade_audit_logs(inspector: sa.Inspector) -> None:
    audit_cols = {c["name"] for c in inspector.get_columns("credential_audit_logs")}
    if "workspace_id" not in audit_cols:
        op.add_column("credential_audit_logs", sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=True))
    if "actor_hash" not in audit_cols:
        op.add_column("credential_audit_logs", sa.Column("actor_hash", sa.String(length=64), nullable=True))
    op.alter_column("credential_audit_logs", "credential_id", existing_type=sa.Integer(), nullable=True)
    op.execute(
        sa.text(
            "UPDATE credential_audit_logs cal "
            "SET workspace_id = c.workspace_id "
            "FROM credentials c "
            "WHERE cal.credential_id = c.id AND cal.workspace_id IS NULL"
        )
    )
    _replace_audit_fk(inspector, name="fk_credential_audit_logs_credential_id_set_null", ondelete="SET NULL")
    existing_indexes = {ix["name"] for ix in inspector.get_indexes("credential_audit_logs")}
    if "ix_credential_audit_logs_workspace_id" not in existing_indexes:
        op.create_index("ix_credential_audit_logs_workspace_id", "credential_audit_logs", ["workspace_id"])
    if "ix_credential_audit_logs_workspace_created" not in existing_indexes:
        op.create_index(
            "ix_credential_audit_logs_workspace_created",
            "credential_audit_logs",
            ["workspace_id", "created_at"],
        )


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    _upgrade_credentials(inspector)
    _upgrade_audit_logs(inspector)


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    existing_indexes = {ix["name"] for ix in inspector.get_indexes("credential_audit_logs")}
    for name in ("ix_credential_audit_logs_workspace_created", "ix_credential_audit_logs_workspace_id"):
        if name in existing_indexes:
            op.drop_index(name, table_name="credential_audit_logs")
    _replace_audit_fk(inspector, name="credential_audit_logs_credential_id_fkey", ondelete="CASCADE")
    audit_cols = {c["name"] for c in inspector.get_columns("credential_audit_logs")}
    for col in ("actor_hash", "workspace_id"):
        if col in audit_cols:
            op.drop_column("credential_audit_logs", col)
    existing_checks = {ck["name"] for ck in inspector.get_check_constraints("credentials")}
    if "ck_credentials_source_kind_storage" in existing_checks:
        op.drop_constraint("ck_credentials_source_kind_storage", "credentials", type_="check")
    cred_cols = {c["name"] for c in inspector.get_columns("credentials")}
    for col in ("external_source_config", "source_kind"):
        if col in cred_cols:
            op.drop_column("credentials", col)
