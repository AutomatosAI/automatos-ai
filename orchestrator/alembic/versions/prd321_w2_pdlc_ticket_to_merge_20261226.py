"""PRD-321 Wave 2: rootless container build (D5) and workflow PR merge opt-in (D6) columns on ``pdlc_apps``.

Checks column existence via ``sa.inspect(bind)`` so upgrade and downgrade are
idempotent on both fresh ``create_all`` databases and Alembic-migrated databases.

Revision ID: prd321_w2_pdlc_ticket_to_merge_20261226
Revises: prd321_w1b_pdlc_approvals_20261225
Create Date: 2026-12-26
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "prd321_w2_pdlc_ticket_to_merge_20261226"
down_revision = "prd321_w1b_pdlc_approvals_20261225"
branch_labels = None
depends_on = None

_TABLE = "pdlc_apps"
_COLUMNS = (
    ("merge_enabled", sa.Boolean(), False, sa.text("false")),
    ("container_build_enabled", sa.Boolean(), False, sa.text("false")),
    ("dockerfile_path", sa.String(300), True, None),
    ("container_build_context", sa.String(300), True, None),
    ("container_build_command", sa.String(500), True, None),
)


def _existing_columns() -> set[str]:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if _TABLE not in inspector.get_table_names():
        return set()
    return {col["name"] for col in inspector.get_columns(_TABLE)}


def upgrade() -> None:
    existing = _existing_columns()
    for name, col_type, nullable, server_default in _COLUMNS:
        if name not in existing:
            op.add_column(
                _TABLE,
                sa.Column(name, col_type, nullable=nullable, server_default=server_default),
            )


def downgrade() -> None:
    existing = _existing_columns()
    for name, _, _, _ in reversed(_COLUMNS):
        if name in existing:
            op.drop_column(_TABLE, name)
