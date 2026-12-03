"""PRD-289 Wave 4 (US-402, D12): a member can mute a room, and a mention in a room can reach a phone.

Two changes, each kept by a model:

* ``chat_members.muted``: BOOLEAN NOT NULL DEFAULT false (``core.models.rooms.ChatMember.muted``). A
  member who muted a room gets no push when they are mentioned there. A membership added again is a
  new row, so it starts unmuted. Adding a column with a constant default rewrites no row.
* ``ck_mobile_push_tickets_push_type`` widens to a fifth push type, ``room_mention``
  (``core.models.mobile_push.PUSH_TYPES``), so the receipt check can keep the ticket of a mention's
  push. When the rule in the database does not already allow ``room_mention``
  (``pg_get_constraintdef``), it is dropped and the wider one added ``NOT VALID`` in one
  ``ALTER TABLE``, then validated; a database ``create_all`` built, or a second run, keeps its
  validated rule and the swap does not run. Every row already there is one of the four old types,
  which the wider rule admits.

Locks, as ``prd289_w1_rooms_20261202``. In the upgrade's transaction only steps that read no table:
the column and the swap, whose ``NOT VALID`` rule reads no row. Each ``ALTER TABLE`` takes an ACCESS
EXCLUSIVE lock until the transaction commits, so it first sets ``lock_timeout`` (``LOCK_TIMEOUT``, for
its transaction only) and sets it back to the default as its last statement. Then, in an
``autocommit_block`` (that transaction committed, its locks released), the rule is validated in its own
statement (SHARE UPDATE EXCLUSIVE on ``mobile_push_tickets``: writes go on; validating a rule that is
already valid reads nothing).

The downgrade deletes the ``room_mention`` tickets (the four-type rule would refuse them), puts back
the four-type rule and drops the column, in its transaction. Its statements sit inside ``downgrade``.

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

_WIDER_TYPES = "CHECK (push_type IN ('needs_answer', 'review', 'auto_message', 'suggestion', 'room_mention'))"

# The swap is one statement, run only while the rule in the database does not allow 'room_mention': a
# database create_all built, or a second run, keeps its validated rule, so nothing rescans the tickets.
_WIDEN_PUSH_TYPES = (
    "DO $$ BEGIN "
    "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass('mobile_push_tickets') "
    f"AND conname = '{TICKET_CHECK}' AND strpos(pg_get_constraintdef(oid), '''{ROOM_MENTION}''') > 0) THEN "
    f"ALTER TABLE mobile_push_tickets DROP CONSTRAINT IF EXISTS {TICKET_CHECK}, "
    f"ADD CONSTRAINT {TICKET_CHECK} {_WIDER_TYPES} NOT VALID; "
    "END IF; END $$;"
)

# In the upgrade's transaction: no statement here reads a table.
_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    "ALTER TABLE chat_members ADD COLUMN IF NOT EXISTS muted BOOLEAN NOT NULL DEFAULT false;",
    _WIDEN_PUSH_TYPES,
    _DEFAULT_LOCK_TIMEOUT,
)

# In the autocommit block, its own statement (SHARE UPDATE EXCLUSIVE: writes to the tickets go on).
_VALIDATE = (f"ALTER TABLE mobile_push_tickets VALIDATE CONSTRAINT {TICKET_CHECK};",)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)
    with op.get_context().autocommit_block():
        for statement in _VALIDATE:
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
