"""Agents ask agents, in a room: the inbox (3 Dec 2026).

PRD-289, team chat, Wave 2 (§5.5, US-201). The ONE migration of the wave: a new, empty table,
``agent_asks``, one row per ask one agent makes of another in a room. Each row names the workspace and
the room (``chat_id``), the two agents, the ask's message, its reply's message once there is one, the
person's message that started the chain and that person, how many asks deep it is (``hops``), whether
the asker waits inside its own turn (``waits``), its state (``waiting``, ``answered``, ``refused``,
``timed_out``, kept to those four by ``ck_agent_asks_state``) and a short code saying why it was refused
or timed out, and when it was delivered, answered and followed up (``created_at`` by
``clock_timestamp()``). A workspace, a room, an agent, the ask's message or the person's message deleted
takes its asks with it; a reply deleted leaves its ask without one; a person erased leaves the ask
without its person (SET NULL), and an ask with no person is never delivered.

Seven indexes: a room's asks in time order; an agent's received asks and its sent asks, each in time
order; the asks under one person's message (the chain limit counts them); the ask a reply answers and
the asks of one person (each is a SET NULL foreign key: a message or a person deleted finds its asks by
index, never by reading the whole table); and the ask of a message (unique: a message is at most one ask).

``core/models/agent_asks.py`` declares the same names. Create_all-first safe: the table and each index
are made only when missing (``IF NOT EXISTS``), so a database ``create_all`` built and stamped, or a
second run, changes nothing. No row is written or changed. The table is new and empty, so its indexes
are built in the upgrade's transaction: nothing else reads or writes it yet. Its foreign keys lock the
tables they name against writes until that transaction commits, so the upgrade first sets ``lock_timeout``
(``LOCK_TIMEOUT``, for its transaction only) and sets it back to the default as its last statement, as
``prd289_w1_rooms_20261202`` does: a start-up that cannot take a lock in time fails, changing nothing, and
the deploy's retry runs it again.

(No statement is quoted in this text on purpose: ``scripts/generate_schema_baseline.py`` reads this whole
file for the tables a revision makes, and everything above the downgrade's definition as the upgrade, so
the downgrade's statements sit below it.)

The downgrade removes the table, with its rows: an ask is the room's record of who asked whom, and its
message stays in the room.

Revision ID: prd289_w2_agent_asks_20261203
Revises: messages_chat_created_index_20261203
Create Date: 2026-12-03
"""
from alembic import op

revision = "prd289_w2_agent_asks_20261203"
down_revision = "messages_chat_created_index_20261203"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_AGENT_ASKS = (
    "CREATE TABLE IF NOT EXISTS agent_asks ("
    "id UUID PRIMARY KEY, "
    "workspace_id UUID NOT NULL REFERENCES workspaces (id) ON DELETE CASCADE, "
    "chat_id UUID NOT NULL REFERENCES chats (id) ON DELETE CASCADE, "
    "from_agent_id INTEGER NOT NULL REFERENCES agents (id) ON DELETE CASCADE, "
    "to_agent_id INTEGER NOT NULL REFERENCES agents (id) ON DELETE CASCADE, "
    "message_id UUID NOT NULL REFERENCES messages (id) ON DELETE CASCADE, "
    "reply_message_id UUID REFERENCES messages (id) ON DELETE SET NULL, "
    "root_message_id UUID NOT NULL REFERENCES messages (id) ON DELETE CASCADE, "
    "root_user_id INTEGER REFERENCES users (id) ON DELETE SET NULL, "
    "hops INTEGER NOT NULL, "
    "waits BOOLEAN NOT NULL, "
    "state VARCHAR(16) NOT NULL, "
    "reason VARCHAR(32), "
    "delivered_at TIMESTAMP WITH TIME ZONE, "
    "answered_at TIMESTAMP WITH TIME ZONE, "
    "followed_up_at TIMESTAMP WITH TIME ZONE, "
    "created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT clock_timestamp(), "
    "CONSTRAINT ck_agent_asks_state CHECK (state IN ('waiting', 'answered', 'refused', 'timed_out'))"
    ");"
)

INDEXES = (
    ("ix_agent_asks_room", "ON agent_asks (chat_id, created_at, id)"),
    ("ix_agent_asks_to_agent", "ON agent_asks (to_agent_id, created_at, id)"),
    ("ix_agent_asks_from_agent", "ON agent_asks (from_agent_id, created_at, id)"),
    ("ix_agent_asks_root", "ON agent_asks (root_message_id)"),
    ("ix_agent_asks_reply", "ON agent_asks (reply_message_id)"),
    ("ix_agent_asks_root_user", "ON agent_asks (root_user_id)"),
)
UNIQUE_INDEXES = (("uq_agent_asks_message", "ON agent_asks (message_id)"),)

_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    _AGENT_ASKS,
    # a table an earlier build of this made keeps the same default
    "ALTER TABLE agent_asks ALTER COLUMN created_at SET DEFAULT clock_timestamp();",
    *(f"CREATE INDEX IF NOT EXISTS {name} {definition};" for name, definition in INDEXES),
    *(f"CREATE UNIQUE INDEX IF NOT EXISTS {name} {definition};" for name, definition in UNIQUE_INDEXES),
    _DEFAULT_LOCK_TIMEOUT,
)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)


# Kept BELOW ``downgrade`` on purpose: ``scripts/generate_schema_baseline.py`` reads everything above
# ``def downgrade`` as the upgrade, and a table whose last statement there removes it is left out of a
# database built from zero.
_DOWNGRADE = ("DROP TABLE IF EXISTS agent_asks;",)
