"""PRD-303 US-C1: a product's end users in rooms.

What it adds, all nullable, and no row rewritten:

* ``chat_members.end_user_record_id``: an end user's membership, by their consent record
  (``end_users.id``); the record going takes the membership with it. ``chat_members.display_name``: the
  name the product gave them in the room (at most 40 characters).
* ``ck_chat_members_one_member`` widened from "a person or an agent" to "exactly one of a person, an
  agent and an end user". It is swapped only while the rule in the database does not name the new
  column, added unvalidated, then validated outside the transaction.
* ``uq_chat_members_active_end_user`` (one active membership per end user in a room) and
  ``ix_chat_members_end_user`` (their every row, which their erase reads), built concurrently outside the
  transaction, an invalid leftover of a failed build dropped first.
* ``messages.author_end_user_record_id``: the end user who wrote a room message; set to null when their
  record goes. Its foreign key is added unvalidated (every row is null), its index built concurrently,
  an invalid leftover of a failed build dropped first.

The product kind of room (``chats.room_kind`` = product) needs no schema change: the database holds no
list of room kinds (PRD-289), code checks a kind. So of the two checks the PRD names, one exists to be
widened; the message's one-author rule is code (``services.rooms.messages``), as it was for two authors.

Every step survives a database ``create_all`` built: columns and indexes only when missing, the foreign
keys and the check by name. The downgrade refuses, changing nothing, while any product room exists (one
holding only agents included: older code knows no product kind), or an end user is a member of or the
author in any room.

Revision ID: prd303_end_users_in_rooms_20261213
Revises: gdpr_audit_logs_ws_nullable_20261213
Create Date: 2026-12-13
"""
import sqlalchemy as sa
from alembic import op

revision = "prd303_end_users_in_rooms_20261213"
down_revision = "gdpr_audit_logs_ws_nullable_20261213"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

_WIDER_MEMBER = "CHECK (num_nonnulls(user_id, agent_id, end_user_record_id) = 1)"
_NARROWER_MEMBER = "CHECK ((user_id IS NULL) <> (agent_id IS NULL))"
_ACTIVE_END_USER = "left_at IS NULL AND end_user_record_id IS NOT NULL"

# chat_members' two indexes, built CONCURRENTLY outside the transaction (the upgrade's transaction holds
# ACCESS EXCLUSIVE on chat_members from its ADD COLUMN; a build there would read the whole table under it):
# (name, unique, definition).
MEMBER_INDEXES = (
    ("uq_chat_members_active_end_user", True,
     f"ON chat_members (chat_id, end_user_record_id) WHERE {_ACTIVE_END_USER}"),
    ("ix_chat_members_end_user", False, "ON chat_members (end_user_record_id) WHERE end_user_record_id IS NOT NULL"),
)
# messages' index, built CONCURRENTLY outside the transaction: (name, definition).
MESSAGE_INDEXES = (
    ("ix_messages_author_end_user",
     "ON messages (author_end_user_record_id) WHERE author_end_user_record_id IS NOT NULL"),
)


def _foreign_key_when_missing(table: str, name: str, column: str, on_delete: str) -> str:
    """Adds the foreign key ``name`` on ``table`` to ``end_users (id)`` unvalidated, unless ``table`` has a
    constraint of that name (a database ``create_all`` built has it, validated)."""
    return (
        "DO $$ BEGIN "
        f"IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass('{table}') AND conname = '{name}') "
        f"THEN ALTER TABLE {table} ADD CONSTRAINT {name} FOREIGN KEY ({column}) REFERENCES end_users (id) "
        f"ON DELETE {on_delete} NOT VALID; "
        "END IF; END $$;"
    )


# One statement, run only while the rule in the database does not name the end user: a database
# create_all built, or a second run, keeps its validated rule, so chat_members is not rescanned.
_WIDEN_ONE_MEMBER = (
    "DO $$ BEGIN "
    "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass('chat_members') "
    "AND conname = 'ck_chat_members_one_member' "
    "AND strpos(pg_get_constraintdef(oid), 'end_user_record_id') > 0) THEN "
    "ALTER TABLE chat_members DROP CONSTRAINT IF EXISTS ck_chat_members_one_member, "
    f"ADD CONSTRAINT ck_chat_members_one_member {_WIDER_MEMBER} NOT VALID; "
    "END IF; END $$;"
)

# A product room holding only agents has no end-user row, but older code knows no product kind of room: it would
# show the room to the workspace's people. So the downgrade refuses while any product room, or any end user's row,
# exists.
_REFUSE_WHILE_END_USERS_ARE_IN_ROOMS = (
    "DO $$ DECLARE held bigint; BEGIN "
    "SELECT (SELECT count(*) FROM chats WHERE kind = 'room' AND room_kind = 'product') "
    "+ (SELECT count(*) FROM chat_members WHERE end_user_record_id IS NOT NULL) "
    "+ (SELECT count(*) FROM messages WHERE author_end_user_record_id IS NOT NULL) INTO held; "
    "IF held > 0 THEN RAISE EXCEPTION USING MESSAGE = "
    f"'Cannot downgrade {revision}: ' || held || ' product room(s), or end-user membership(s) or message(s), "
    "exist, and the revision before it knows no product room and has no place for an end user. Nothing was "
    "changed. Delete the product rooms first, then run the downgrade again.'; "
    "END IF; END $$;"
)

# In the upgrade's transaction: no statement here reads a table.
_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    "ALTER TABLE chat_members ADD COLUMN IF NOT EXISTS end_user_record_id UUID;",
    "ALTER TABLE chat_members ADD COLUMN IF NOT EXISTS display_name VARCHAR(40);",
    _foreign_key_when_missing("chat_members", "fk_chat_members_end_user", "end_user_record_id", "CASCADE"),
    _WIDEN_ONE_MEMBER,
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS author_end_user_record_id UUID;",
    _foreign_key_when_missing("messages", "fk_messages_author_end_user", "author_end_user_record_id", "SET NULL"),
    _DEFAULT_LOCK_TIMEOUT,
)

# In the autocommit block (SHARE UPDATE EXCLUSIVE: writes to chat_members go on).
_VALIDATE = ("ALTER TABLE chat_members VALIDATE CONSTRAINT ck_chat_members_one_member;",)


def _concurrent_index(name: str, definition: str, unique: bool = False) -> None:
    """Build ``name`` CONCURRENTLY (``unique``: a unique index); an INVALID leftover of a failed build is dropped
    first, because IF NOT EXISTS would keep it for good (as ``prd289_w1_rooms_20261202`` does). An index a database
    ``create_all`` built is valid and kept (IF NOT EXISTS)."""
    invalid = op.get_bind().execute(sa.text(
        "SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
        "WHERE c.relname = :name AND NOT i.indisvalid"), {"name": name}).first()
    if invalid:
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name};")
    kind = "UNIQUE INDEX" if unique else "INDEX"
    op.execute(f"CREATE {kind} CONCURRENTLY IF NOT EXISTS {name} {definition};")


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)
    with op.get_context().autocommit_block():
        for statement in _VALIDATE:
            op.execute(statement)
        for name, unique, definition in MEMBER_INDEXES:
            _concurrent_index(name, definition, unique)
        for name, definition in MESSAGE_INDEXES:
            _concurrent_index(name, definition)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)


# Kept BELOW ``downgrade`` on purpose: ``scripts/generate_schema_baseline.py`` reads everything above
# ``def downgrade`` as the upgrade. The check goes before its column (dropping the column would drop it
# silently), and the narrower rule comes back once the column is gone.
_DOWNGRADE = (
    _SET_LOCK_TIMEOUT,
    _REFUSE_WHILE_END_USERS_ARE_IN_ROOMS,
    "ALTER TABLE chat_members DROP CONSTRAINT IF EXISTS ck_chat_members_one_member;",
    *(f"DROP INDEX IF EXISTS {name};" for name, _definition in MESSAGE_INDEXES),
    "ALTER TABLE messages DROP COLUMN IF EXISTS author_end_user_record_id;",
    "DROP INDEX IF EXISTS ix_chat_members_end_user;",
    "DROP INDEX IF EXISTS uq_chat_members_active_end_user;",
    "ALTER TABLE chat_members DROP COLUMN IF EXISTS display_name;",
    "ALTER TABLE chat_members DROP COLUMN IF EXISTS end_user_record_id;",
    f"ALTER TABLE chat_members ADD CONSTRAINT ck_chat_members_one_member {_NARROWER_MEMBER} NOT VALID;",
    "ALTER TABLE chat_members VALIDATE CONSTRAINT ck_chat_members_one_member;",
    _DEFAULT_LOCK_TIMEOUT,
)
