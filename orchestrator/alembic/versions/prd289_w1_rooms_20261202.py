"""Rooms: a chat with members, who are people and agents (2 Dec 2026).

PRD-289, team chat, Wave 1 (§5.1, US-101). The ONE migration of the wave:

* ``chats.check_chat_kind`` allows ``room`` beside ``user`` and ``auto``. When the rule in the database
  does not already allow ``room`` (``pg_get_constraintdef``), it is dropped and added back ``NOT VALID``
  in one ``ALTER TABLE``, then validated; a database ``create_all`` built, or a second run, keeps its
  validated rule and nothing reads ``chats``. Every existing row is ``user`` or ``auto``, so validating
  finds no row that breaks it.
* ``chats.room_kind`` (new nullable column): ``channel`` or ``standup`` in core, or a module's own
  kind named from its module id (PRD-288), so the database holds no list of its values: code checks
  them. ``ck_chats_room_kind`` keeps it set on every room and NULL on every other chat; it is added
  ``NOT VALID`` only when missing, then validated; every existing row has no kind and is no room.
* ``chat_members`` (new table): one row per membership of a person or an agent (exactly one, by
  ``ck_chat_members_one_member``) in a room, with the member's role (``owner``, ``member`` or
  ``viewer``), who added them, when (``clock_timestamp()``, so members added in one transaction keep
  their order), and when they left (``left_at``, NULL while active). A person or an agent has at most
  one active row per room (two partial unique indexes); a third index serves "the rooms this person is
  an active member of in this workspace", a fourth a room's members, and two partial ones on
  ``user_id`` and ``agent_id`` the cascades when a person or an agent is deleted.
* On ``messages``, four new nullable columns, NULL on every existing row: ``author_user_id`` and
  ``author_agent_id`` (who wrote it; ON DELETE SET NULL), ``mentions`` (JSONB, the server-checked list,
  each ``{"type": "agent" | "user", "id": <int>}``) and ``reply_to_message_id`` (the message a room
  reply answers; ON DELETE SET NULL). PRD-289 §5.1 names three columns; the fourth is the wave's own
  call: §5.3 says a reply "names the message it answers", and ``messages.source`` already means
  "posted from the background", so it could not carry that. Four partial indexes, each where its
  column is set: ``ix_messages_reply_to``, ``ix_messages_author_user`` and ``ix_messages_author_agent``
  keep the ``SET NULL`` of a deleted message, person or agent from scanning ``messages``, and
  ``ix_messages_mentions`` (GIN, ``jsonb_path_ops``) serves erasure's ``mentions @> ...``.

``core/models/rooms.py`` declares the same names, and ``core/models/core.py`` takes them from it.
Create_all-first safe: every column, the ``chat_members`` table and every index is added only
when it is missing, and so is each check and foreign key (``check_chat_kind`` also when narrower).
(No statement is quoted here on purpose: ``scripts/generate_schema_baseline.py`` reads this whole
file for the tables a revision creates, and took a quoted keyword for a table's name.) Running it twice changes nothing. No row is written or changed.

Locks. In the upgrade's transaction (``alembic/env.py`` runs every pending revision in one) only
steps that read no table: the new columns (no default, so nothing is rewritten), the check swap and
the foreign keys, all ``NOT VALID``, and ``chat_members``, a new empty table, with its indexes. Each
``ALTER TABLE`` on ``chats`` and ``messages`` takes an ACCESS EXCLUSIVE lock and a foreign key locks
``users``, ``agents`` or ``messages`` against writes, held until that transaction commits, so it first
sets ``lock_timeout`` (``LOCK_TIMEOUT``, for its transaction only) and sets it back to the default as
its last statement. A start-up that cannot take a lock in time fails, changing nothing, and the
deploy's retry runs it again. Then, in an ``autocommit_block`` (that transaction committed, its locks
released), the work that reads a table: each check validated in its own statement (SHARE UPDATE
EXCLUSIVE on ``chats``: writes go on; validating a rule that is already valid reads nothing), and each
``messages`` index built ``CONCURRENTLY``. A concurrent build that failed part-way leaves an INVALID
index of its name, which ``IF NOT EXISTS`` would keep for good, so an invalid one is dropped first
(``prd265_credit_ledger``). The three foreign keys on ``messages`` stay ``NOT VALID``: each column is
new and NULL on every row, so there is nothing to validate; Postgres checks every row written after
them all the same.

The downgrade refuses, changing nothing, while any room exists: putting the narrower check back would
need its rows, and their members and messages, deleted, and a downgrade deletes no one's messages. It
counts the rooms in a server-side block (so ``alembic downgrade --sql`` writes the check into its
script too) and raises with the count and what to do. Otherwise it drops ``chat_members``, the four
``messages`` columns' indexes, the columns (their foreign keys with them), ``ck_chats_room_kind`` and
``chats.room_kind``, and puts ``check_chat_kind`` back to ``user`` and ``auto``.

Revision ID: prd289_w1_rooms_20261202
Revises: prd287_w2_suggested_model_20261202
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op

revision = "prd289_w1_rooms_20261202"
down_revision = "prd287_w2_suggested_model_20261202"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_WIDER_KIND = "CHECK (kind IN ('user', 'auto', 'room'))"
_NARROWER_KIND = "CHECK (kind IN ('user', 'auto'))"
_ROOM_KIND = "CHECK ((kind = 'room') = (room_kind IS NOT NULL))"
_ACTIVE_PERSON = "left_at IS NULL AND user_id IS NOT NULL"
_ACTIVE_AGENT = "left_at IS NULL AND agent_id IS NOT NULL"

# messages' indexes, each built CONCURRENTLY outside the transaction: (name, definition).
MESSAGE_INDEXES = (
    ("ix_messages_reply_to", "ON messages (reply_to_message_id) WHERE reply_to_message_id IS NOT NULL"),
    ("ix_messages_author_user", "ON messages (author_user_id) WHERE author_user_id IS NOT NULL"),
    ("ix_messages_author_agent", "ON messages (author_agent_id) WHERE author_agent_id IS NOT NULL"),
    ("ix_messages_mentions", "ON messages USING gin (mentions jsonb_path_ops) WHERE mentions IS NOT NULL"),
)


def _foreign_key_when_missing(name: str, column: str, target: str) -> str:
    """Adds the foreign key ``name`` on ``messages`` ``NOT VALID``, unless ``messages`` has a constraint of that
    name (a database ``create_all`` built has it, validated)."""
    return (
        "DO $$ BEGIN "
        f"IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass('messages') AND conname = '{name}') THEN "
        f"ALTER TABLE messages ADD CONSTRAINT {name} FOREIGN KEY ({column}) REFERENCES {target} "
        "ON DELETE SET NULL NOT VALID; "
        "END IF; END $$;"
    )


# The swap is one statement, run only while the rule in the database does not allow 'room': a database
# create_all built, or a second run, keeps its validated rule, so nothing rescans chats.
_WIDEN_CHAT_KIND = (
    "DO $$ BEGIN "
    "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass('chats') "
    "AND conname = 'check_chat_kind' AND strpos(pg_get_constraintdef(oid), '''room''') > 0) THEN "
    "ALTER TABLE chats DROP CONSTRAINT IF EXISTS check_chat_kind, "
    f"ADD CONSTRAINT check_chat_kind {_WIDER_KIND} NOT VALID; "
    "END IF; END $$;"
)

_ROOM_KIND_WHEN_MISSING = (
    "DO $$ BEGIN "
    "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass('chats') "
    "AND conname = 'ck_chats_room_kind') THEN "
    f"ALTER TABLE chats ADD CONSTRAINT ck_chats_room_kind {_ROOM_KIND} NOT VALID; "
    "END IF; END $$;"
)

_CHAT_MEMBERS = (
    "CREATE TABLE IF NOT EXISTS chat_members ("
    "id UUID PRIMARY KEY, "
    "chat_id UUID NOT NULL REFERENCES chats (id) ON DELETE CASCADE, "
    "workspace_id UUID NOT NULL REFERENCES workspaces (id) ON DELETE CASCADE, "
    "user_id INTEGER REFERENCES users (id) ON DELETE CASCADE, "
    "agent_id INTEGER REFERENCES agents (id) ON DELETE CASCADE, "
    "role VARCHAR(16) NOT NULL DEFAULT 'member', "
    "added_by_user_id INTEGER REFERENCES users (id) ON DELETE SET NULL, "
    "created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT clock_timestamp(), "
    "left_at TIMESTAMP WITH TIME ZONE, "
    "CONSTRAINT ck_chat_members_one_member CHECK ((user_id IS NULL) <> (agent_id IS NULL)), "
    "CONSTRAINT ck_chat_members_role CHECK (role IN ('owner', 'member', 'viewer'))"
    ");"
)

_REFUSE_WHILE_ROOMS_EXIST = (
    "DO $$ DECLARE rooms bigint; BEGIN "
    "SELECT count(*) INTO rooms FROM chats WHERE kind = 'room'; "
    "IF rooms > 0 THEN RAISE EXCEPTION USING MESSAGE = "
    f"'Cannot downgrade {revision}: ' || rooms || ' room(s) exist (chats rows of kind room), and the "
    "revision before it allows no room. Nothing was changed. Delete the rooms first (their members and "
    "messages go with them), then run the downgrade again.'; "
    "END IF; END $$;"
)

# In the upgrade's transaction: no statement here reads a table.
_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    # chats: the kind, and the kind of room
    "ALTER TABLE chats ADD COLUMN IF NOT EXISTS room_kind VARCHAR(64);",
    _WIDEN_CHAT_KIND,
    _ROOM_KIND_WHEN_MISSING,
    # messages: author, mentions, the message a reply answers
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS author_user_id INTEGER;",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS author_agent_id INTEGER;",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS mentions JSONB;",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS reply_to_message_id UUID;",
    _foreign_key_when_missing("fk_messages_author_user", "author_user_id", "users (id)"),
    _foreign_key_when_missing("fk_messages_author_agent", "author_agent_id", "agents (id)"),
    _foreign_key_when_missing("fk_messages_reply_to", "reply_to_message_id", "messages (id)"),
    # chat_members: new and empty (the default is set again on a table an earlier build of this made)
    _CHAT_MEMBERS,
    "ALTER TABLE chat_members ALTER COLUMN created_at SET DEFAULT clock_timestamp();",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_chat_members_active_person ON chat_members (chat_id, user_id) "
    f"WHERE {_ACTIVE_PERSON};",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_chat_members_active_agent ON chat_members (chat_id, agent_id) "
    f"WHERE {_ACTIVE_AGENT};",
    "CREATE INDEX IF NOT EXISTS ix_chat_members_chat ON chat_members (chat_id);",
    "CREATE INDEX IF NOT EXISTS ix_chat_members_person_rooms ON chat_members (workspace_id, user_id) "
    f"WHERE {_ACTIVE_PERSON};",
    "CREATE INDEX IF NOT EXISTS ix_chat_members_user ON chat_members (user_id) WHERE user_id IS NOT NULL;",
    "CREATE INDEX IF NOT EXISTS ix_chat_members_agent ON chat_members (agent_id) WHERE agent_id IS NOT NULL;",
    _DEFAULT_LOCK_TIMEOUT,
)

# In the autocommit block, each its own statement (SHARE UPDATE EXCLUSIVE: writes to chats go on).
_VALIDATE = (
    "ALTER TABLE chats VALIDATE CONSTRAINT check_chat_kind;",
    "ALTER TABLE chats VALIDATE CONSTRAINT ck_chats_room_kind;",
)

def _concurrent_index(name: str, definition: str) -> None:
    """Build ``name`` CONCURRENTLY; an INVALID leftover of a failed build is dropped first, because
    IF NOT EXISTS would keep it for good (as ``prd265_credit_ledger`` does)."""
    invalid = op.get_bind().execute(sa.text(
        "SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
        "WHERE c.relname = :name AND NOT i.indisvalid"), {"name": name}).first()
    if invalid:
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name};")
    op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} {definition};")


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)
    with op.get_context().autocommit_block():
        for statement in _VALIDATE:
            op.execute(statement)
        for name, definition in MESSAGE_INDEXES:
            _concurrent_index(name, definition)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)


# Kept BELOW ``downgrade`` on purpose: ``scripts/generate_schema_baseline.py`` reads everything above
# ``def downgrade`` as the upgrade, and a table whose last statement there drops it is removed from a
# database built from zero.
_DOWNGRADE = (
    _SET_LOCK_TIMEOUT,
    _REFUSE_WHILE_ROOMS_EXIST,
    "DROP TABLE IF EXISTS chat_members;",
    *(f"DROP INDEX IF EXISTS {name};" for name, _definition in MESSAGE_INDEXES),
    "ALTER TABLE messages DROP COLUMN IF EXISTS reply_to_message_id;",
    "ALTER TABLE messages DROP COLUMN IF EXISTS mentions;",
    "ALTER TABLE messages DROP COLUMN IF EXISTS author_agent_id;",
    "ALTER TABLE messages DROP COLUMN IF EXISTS author_user_id;",
    "ALTER TABLE chats DROP CONSTRAINT IF EXISTS ck_chats_room_kind;",
    "ALTER TABLE chats DROP COLUMN IF EXISTS room_kind;",
    "ALTER TABLE chats DROP CONSTRAINT IF EXISTS check_chat_kind;",
    f"ALTER TABLE chats ADD CONSTRAINT check_chat_kind {_NARROWER_KIND} NOT VALID;",
    "ALTER TABLE chats VALIDATE CONSTRAINT check_chat_kind;",
    _DEFAULT_LOCK_TIMEOUT,
)
