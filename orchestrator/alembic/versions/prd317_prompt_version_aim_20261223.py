"""HARNESS's aim on a prompt version (23 Dec 2026).

PRD-317 §4 (D1), §5.3: one nullable JSONB column ``aim`` on ``system_prompt_versions`` holding what HARNESS
wrote before its draft: ``{"problem": "<one line>", "predicted": ["<case_id>", ...]}``. Legacy rows and
person-authored versions keep NULL; clearing a HARNESS note (US-105) sets ``change_note`` and ``aim`` to NULL.

``core/models/system_prompts.py`` declares the same column. Create_all-first safe: ``ADD COLUMN IF NOT EXISTS``;
no row changes. The downgrade drops it.

Revision ID: prd317_prompt_version_aim_20261223
Revises: prd300_key_minted_by_20261223
Create Date: 2026-12-23
"""
from alembic import op

revision = "prd317_prompt_version_aim_20261223"
down_revision = "prd300_key_minted_by_20261223"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE system_prompt_versions ADD COLUMN IF NOT EXISTS aim JSONB;")


def downgrade() -> None:
    op.execute("ALTER TABLE system_prompt_versions DROP COLUMN IF EXISTS aim;")
