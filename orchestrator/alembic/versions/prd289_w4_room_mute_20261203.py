"""PRD-289 Wave 4 (US-402, D12): a member can mute a room, and a mention in a room can reach a phone.

Two changes, each kept by a model:

* ``chat_members.muted``: BOOLEAN NOT NULL DEFAULT false (``core.models.rooms.ChatMember.muted``). A
  member who muted a room gets no push when they are mentioned there. A membership added again is a
  new row, so it starts unmuted. Adding a column with a constant default rewrites no row.
* ``ck_mobile_push_tickets_push_type`` widens to a fifth push type, ``room_mention``
  (``core.models.mobile_push.PUSH_TYPES``), so the receipt check can keep the ticket of a mention's
  push. The old CHECK is dropped and the wider one added in one ``ALTER TABLE`` statement, as
  ``prd268_w2_delivery`` does; every row already there is one of the four old types, which the wider
  CHECK admits.

A database ``create_all`` built has the column and the wider CHECK already: ``ADD COLUMN IF NOT
EXISTS`` does nothing there, and dropping and adding the CHECK puts back the same definition. A
second run is the same. Each ``ALTER TABLE`` takes an ACCESS EXCLUSIVE lock until the transaction
commits, so the upgrade first sets ``lock_timeout`` (``LOCK_TIMEOUT``, for its transaction only) and
sets it back to the default as its last statement, as ``prd289_w1_rooms_20261202`` does.

The downgrade deletes the ``room_mention`` tickets (the four-type CHECK would refuse them), puts back
the four-type CHECK and drops the column. Its statements sit inside ``downgrade``.

Revision ID: prd289_w4_room_mute_20261203
Revises: messages_chat_created_index_20261203
Create Date: 2026-12-03
"""
from alembic import op

revision = "prd289_w4_room_mute_20261203"
down_revision = "messages_chat_created_index_20261203"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"
TICKET_CHECK = "ck_mobile_push_tickets_push_type"
ROOM_MENTION = "room_mention"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    "ALTER TABLE chat_members ADD COLUMN IF NOT EXISTS muted BOOLEAN NOT NULL DEFAULT false;",
    f"ALTER TABLE mobile_push_tickets DROP CONSTRAINT IF EXISTS {TICKET_CHECK}, "
    f"ADD CONSTRAINT {TICKET_CHECK} "
    "CHECK (push_type IN ('needs_answer', 'review', 'auto_message', 'suggestion', 'room_mention'));",
    _DEFAULT_LOCK_TIMEOUT,
)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in (
        _SET_LOCK_TIMEOUT,
        f"DELETE FROM mobile_push_tickets WHERE push_type = '{ROOM_MENTION}';",
        f"ALTER TABLE mobile_push_tickets DROP CONSTRAINT IF EXISTS {TICKET_CHECK}, "
        f"ADD CONSTRAINT {TICKET_CHECK} "
        "CHECK (push_type IN ('needs_answer', 'review', 'auto_message', 'suggestion'));",
        "ALTER TABLE chat_members DROP COLUMN IF EXISTS muted;",
        _DEFAULT_LOCK_TIMEOUT,
    ):
        op.execute(statement)
