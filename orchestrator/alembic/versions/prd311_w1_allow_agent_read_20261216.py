"""PRD-311 Wave 1: add allow_agent_read DPO toggle to telemetry_datasources.

Expand-only migration:
- Adds non-null ``allow_agent_read`` (BOOLEAN NOT NULL DEFAULT FALSE) on ``telemetry_datasources``
  so pre-existing Enterprise rows preserve PRD-308/309 D7 zero-raw-values posture on upgrade.
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "prd311_w1_allow_agent_read_20261216"
down_revision = "prd309_w2_datasource_credential_id_20261215"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table("telemetry_datasources"):
        return
    cols = {c["name"] for c in inspector.get_columns("telemetry_datasources")}
    if "allow_agent_read" not in cols:
        op.add_column(
            "telemetry_datasources",
            sa.Column(
                "allow_agent_read",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            ),
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table("telemetry_datasources"):
        return
    cols = {c["name"] for c in inspector.get_columns("telemetry_datasources")}
    if "allow_agent_read" in cols:
        op.drop_column("telemetry_datasources", "allow_agent_read")
