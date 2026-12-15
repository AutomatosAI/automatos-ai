"""PRD-309 Wave 2: bind telemetry_datasources to Credential Store via nullable credential_id FK.

Expand-only migration:
- Adds nullable ``credential_id`` (INTEGER NULL REFERENCES credentials(id) ON DELETE SET NULL)
  on ``telemetry_datasources`` alongside existing ``credential_encrypted`` for zero-downtime
  backward compatibility.
- Adds index ``ix_telemetry_datasources_credential``.
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "prd309_w2_datasource_credential_id_20261215"
down_revision = "prd309_w1_credential_sources_20261215"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table("telemetry_datasources"):
        return
    cols = {c["name"] for c in inspector.get_columns("telemetry_datasources")}
    if "credential_id" not in cols:
        op.add_column(
            "telemetry_datasources",
            sa.Column(
                "credential_id",
                sa.Integer(),
                sa.ForeignKey("credentials.id", ondelete="SET NULL"),
                nullable=True,
            ),
        )
    indexes = {idx["name"] for idx in inspector.get_indexes("telemetry_datasources")}
    if "ix_telemetry_datasources_credential" not in indexes:
        op.create_index(
            "ix_telemetry_datasources_credential",
            "telemetry_datasources",
            ["credential_id"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table("telemetry_datasources"):
        return
    indexes = {idx["name"] for idx in inspector.get_indexes("telemetry_datasources")}
    if "ix_telemetry_datasources_credential" in indexes:
        op.drop_index("ix_telemetry_datasources_credential", table_name="telemetry_datasources")
    cols = {c["name"] for c in inspector.get_columns("telemetry_datasources")}
    if "credential_id" in cols:
        op.drop_column("telemetry_datasources", "credential_id")
