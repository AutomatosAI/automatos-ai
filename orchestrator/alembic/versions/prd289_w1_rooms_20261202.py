"""Rooms: a chat with members, who are people and agents (2 Dec 2026).

PRD-289, team chat, Wave 1 (§5.1, US-101). The ONE migration of the wave:

* ``chats.check_chat_kind`` allows ``room`` beside ``user`` and ``auto``. It is dropped when it exists
  and added back ``NOT VALID``, then validated, so a database ``create_all`` built (which already
  allows ``room``) ends as it was. Every existing row is ``user`` or ``auto``, so validating finds no
  row that breaks it.
* ``chats.room_kind`` (new nullable column): ``channel`` or ``standup`` in core, or a module's own
  kind named from its module id (PRD-288), so the database holds no list of its values: code checks
  them. ``ck_chats_room_kind`` keeps it set on every room and NULL on every other chat, added and
  validated the same way; every existing row has no kind and is no room.
* ``chat_members`` (new table): one row per membership of a person or an agent (exactly one, by
  ``ck_chat_members_one_member``) in a room, with the member's role (``owner``, ``member`` or
  ``viewer``), who added them, when, and when they left (``left_at``, NULL while active). A person
  or an agent has at most one active row per room (two partial unique indexes); a third index serves
  "the rooms this person is an active member of in this workspace", a fourth a room's members.
* On ``messages``, four new nullable columns, NULL on every existing row: ``author_user_id`` and
  ``author_agent_id`` (who wrote it; ON DELETE SET NULL), ``mentions`` (JSONB, the server-checked list,
  each ``{"type": "agent" | "user", "id": <int>}``) and ``reply_to_message_id`` (the message a room
  reply answers; ON DELETE SET NULL). PRD-289 §5.1 names three columns; the fourth is the wave's own
  call: §5.3 says a reply "names the message it answers", and ``messages.source`` already means
  "posted from the background", so it could not carry that. ``ix_messages_reply_to`` (partial, where
  set) keeps deleting a chat's messages from scanning ``messages`` once for each one deleted.

``core/models/rooms.py`` declares the same names, and ``core/models/core.py`` takes them from it.
Create_all-first safe: ``ADD COLUMN IF NOT EXISTS``, ``CREATE TABLE IF NOT EXISTS``, ``CREATE INDEX
IF NOT EXISTS``, a check dropped if it exists and added again, and each foreign key on ``messages``
added only when no constraint of its name exists. Running it twice changes nothing. No row is
written or changed.

Locks: each ``ALTER TABLE`` on ``chats`` and ``messages`` takes an ACCESS EXCLUSIVE lock, held until
the upgrade's one transaction commits (``alembic/env.py`` runs every pending revision in one), and a
foreign key also locks ``users``, ``agents`` or ``messages`` against writes. A column with no default
rewrites nothing. Validating the two checks reads ``chats`` once each; building ``ix_messages_reply_to``
reads ``messages`` once. The three foreign keys on ``messages`` are added ``NOT VALID`` and left so:
each column is new and NULL on every row, so there is nothing to validate, and validating would read
``messages`` three more times under the lock. Postgres checks every row written after them all the
same. Both tables are written on every chat turn, so the upgrade first sets ``lock_timeout``
(``LOCK_TIMEOUT``, for its transaction only) and sets it back to the default as its last statement, so
a later revision in the same transaction is not bound by it. A start-up that cannot take a lock in time
fails, changing nothing, and the deploy's retry runs it again.

The downgrade refuses, changing nothing, while any room exists: putting the narrower check back would
need its rows, and their members and messages, deleted, and a downgrade deletes no one's messages. It
counts the rooms in a server-side block (so ``alembic downgrade --sql`` writes the check into its
script too) and raises with the count and what to do. Otherwise it drops ``chat_members``, the four
``messages`` columns (their foreign keys and index with them), ``ck_chats_room_kind`` and
``chats.room_kind``, and puts ``check_chat_kind`` back to ``user`` and ``auto``.

Revision ID: prd289_w1_rooms_20261202
Revises: prd285_w4_models_per_workspace_20261202
Create Date: 2026-12-02
"""
from alembic import op

revision = "prd289_w1_rooms_20261202"
down_revision = "prd285_w4_models_per_workspace_20261202"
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


def _foreign_key_when_missing(name: str, column: str, target: str) -> str:
    """Adds the foreign key ``name`` on ``messages`` ``NOT VALID``, unless a constraint of that name exists
    (a database ``create_all`` built has it, validated)."""
    return (
        "DO $$ BEGIN "
        f"IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = '{name}') THEN "
        f"ALTER TABLE messages ADD CONSTRAINT {name} FOREIGN KEY ({column}) REFERENCES {target} "
        "ON DELETE SET NULL NOT VALID; "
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
    "created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(), "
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

_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    # chats: the kind, and the kind of room
    "ALTER TABLE chats ADD COLUMN IF NOT EXISTS room_kind VARCHAR(64);",
    "ALTER TABLE chats DROP CONSTRAINT IF EXISTS check_chat_kind;",
    f"ALTER TABLE chats ADD CONSTRAINT check_chat_kind {_WIDER_KIND} NOT VALID;",
    "ALTER TABLE chats VALIDATE CONSTRAINT check_chat_kind;",
    "ALTER TABLE chats DROP CONSTRAINT IF EXISTS ck_chats_room_kind;",
    f"ALTER TABLE chats ADD CONSTRAINT ck_chats_room_kind {_ROOM_KIND} NOT VALID;",
    "ALTER TABLE chats VALIDATE CONSTRAINT ck_chats_room_kind;",
    # messages: author, mentions, the message a reply answers
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS author_user_id INTEGER;",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS author_agent_id INTEGER;",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS mentions JSONB;",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS reply_to_message_id UUID;",
    _foreign_key_when_missing("fk_messages_author_user", "author_user_id", "users (id)"),
    _foreign_key_when_missing("fk_messages_author_agent", "author_agent_id", "agents (id)"),
    _foreign_key_when_missing("fk_messages_reply_to", "reply_to_message_id", "messages (id)"),
    "CREATE INDEX IF NOT EXISTS ix_messages_reply_to ON messages (reply_to_message_id) "
    "WHERE reply_to_message_id IS NOT NULL;",
    # chat_members
    _CHAT_MEMBERS,
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_chat_members_active_person ON chat_members (chat_id, user_id) "
    f"WHERE {_ACTIVE_PERSON};",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_chat_members_active_agent ON chat_members (chat_id, agent_id) "
    f"WHERE {_ACTIVE_AGENT};",
    "CREATE INDEX IF NOT EXISTS ix_chat_members_chat ON chat_members (chat_id);",
    "CREATE INDEX IF NOT EXISTS ix_chat_members_person_rooms ON chat_members (workspace_id, user_id) "
    f"WHERE {_ACTIVE_PERSON};",
    _DEFAULT_LOCK_TIMEOUT,
)

_DOWNGRADE = (
    _SET_LOCK_TIMEOUT,
    _REFUSE_WHILE_ROOMS_EXIST,
    "DROP TABLE IF EXISTS chat_members;",
    "DROP INDEX IF EXISTS ix_messages_reply_to;",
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


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
