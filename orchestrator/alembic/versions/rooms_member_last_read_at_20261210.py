"""Rooms (Issue #1806): add per-member read watermark ``chat_members.last_read_at``.

Adds a nullable ``TIMESTAMPTZ`` column to ``chat_members`` so each member's unread state
persists across reloads (``core.models.rooms.ChatMember.last_read_at``).

Idempotent: safe on databases already initialized by ``create_all`` and safe to re-run.
Uses a bounded ``SET LOCAL lock_timeout`` around the ``ALTER TABLE``.

Revision ID: rooms_member_last_read_at_20261210
Revises: prd297_w3_room_kind_crews_20261210
Create Date: 2026-12-10
"""
from __future__ import annotations

from alembic import op

revision = "rooms_member_last_read_at_20261210"
down_revision = "prd297_w3_room_kind_crews_20261210"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"
_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"


def upgrade() -> None:
    for statement in (
        _SET_LOCK_TIMEOUT,
        "ALTER TABLE chat_members ADD COLUMN IF NOT EXISTS last_read_at TIMESTAMPTZ;",
        _DEFAULT_LOCK_TIMEOUT,
    ):
        op.execute(statement)


def downgrade() -> None:
    for statement in (
        _SET_LOCK_TIMEOUT,
        "ALTER TABLE chat_members DROP COLUMN IF EXISTS last_read_at;",
        _DEFAULT_LOCK_TIMEOUT,
    ):
        op.execute(statement)
