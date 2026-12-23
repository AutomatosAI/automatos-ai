"""PRD-289 Wave 1 (US-101, §5.1): prd289_w1_rooms_20261202, the wave's one migration.

* The revision chains onto ``prd287_w2_suggested_model_20261202``; ``messages_chat_created_index_20261203``
  (``CHILD``) chains onto it, and the revision sits under the one head, an ancestor of it (a revision
  chained on later moves only the head pins). Both head pins name it in their history.
* Its upgrade has two parts. In the transaction, only steps that read no table, between a bounded wait
  for locks (``lock_timeout``, for its transaction only) and its reset: ``chats.room_kind`` and the four
  ``messages`` columns ``IF NOT EXISTS``; ``check_chat_kind`` swapped in one statement, and only while
  the database's rule does not allow ``room``; ``ck_chats_room_kind`` and each foreign key added
  ``NOT VALID`` only when missing; ``chat_members`` (``created_at`` by ``clock_timestamp()``) and its six
  indexes ``IF NOT EXISTS``. Then, in an ``autocommit_block``: the two checks validated, each in its own
  statement, and the four ``messages`` indexes built ``CONCURRENTLY``, an INVALID leftover of the same
  name dropped first. It writes no row.
* Its downgrade refuses in a server-side block, changing nothing, while a room exists; otherwise it
  puts the schema back.
* The models declare what the upgrade adds, so a database ``create_all`` built is already there.
* On Postgres, inside a transaction rolled back at the end (so the ``autocommit_block`` is the test's
  transaction, and ``CONCURRENTLY``, which Postgres refuses inside one, is left out of the statements
  run there; the file tests above pin it in the real statements): the upgrade twice over
  ``create_all``'s schema changes nothing (the same validated checks, neither added again) and leaves
  ``lock_timeout`` at its default; from the schema before the wave
  (made by the downgrade) the upgrade builds it all, and a personal chat and its message are kept as
  they were; a room stops the downgrade.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.schema import CreateIndex, CreateTable

import core.models  # noqa: F401  (registers every table on Base)
from core.models.core import Chat, Message
from core.models.rooms import ChatMember

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd289_w1_rooms_20261202", "prd287_w2_suggested_model_20261202"
CHILD = "messages_chat_created_index_20261203"  # the messages chat index, on this one
MIGRATION = VERSIONS / f"{REVISION}.py"
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO|RENAME)\b", re.IGNORECASE)
SET_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
WIDER = "CHECK (kind IN ('user', 'auto', 'room'))"
NARROWER = "CHECK (kind IN ('user', 'auto'))"
ROOM_KIND_RULE = "CHECK ((kind = 'room') = (room_kind IS NOT NULL))"
NEW_MESSAGE_COLUMNS = ("author_user_id", "author_agent_id", "mentions", "reply_to_message_id")
MEMBER_INDEXES = ("uq_chat_members_active_person", "uq_chat_members_active_agent", "ix_chat_members_chat",
                  "ix_chat_members_person_rooms", "ix_chat_members_user", "ix_chat_members_agent")
MESSAGE_INDEXES = {
    "ix_messages_reply_to": "ON messages (reply_to_message_id) WHERE reply_to_message_id IS NOT NULL",
    "ix_messages_author_user": "ON messages (author_user_id) WHERE author_user_id IS NOT NULL",
    "ix_messages_author_agent": "ON messages (author_agent_id) WHERE author_agent_id IS NOT NULL",
    "ix_messages_mentions": "ON messages USING gin (mentions jsonb_path_ops) WHERE mentions IS NOT NULL",
}
BEGIN_AUTOCOMMIT, END_AUTOCOMMIT = "<autocommit>", "</autocommit>"
VALIDATES = ("ALTER TABLE chats VALIDATE CONSTRAINT check_chat_kind;",
             "ALTER TABLE chats VALIDATE CONSTRAINT ck_chats_room_kind;")
FOREIGN_KEYS = ("fk_messages_author_user", "fk_messages_author_agent", "fk_messages_reply_to")


def _assigned() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str, invalid: bool = False) -> list:
    """What ``step`` sends, with markers around its ``autocommit_block``; ``invalid``: every index the
    upgrade asks about is an INVALID leftover of a failed concurrent build."""
    module = _module()
    statements: list = []

    @contextmanager
    def _autocommit():
        statements.append(BEGIN_AUTOCOMMIT)
        yield
        statements.append(END_AUTOCOMMIT)

    module.op = SimpleNamespace(
        execute=statements.append,
        get_context=lambda: SimpleNamespace(autocommit_block=_autocommit),
        get_bind=lambda: SimpleNamespace(
            execute=lambda *a, **k: SimpleNamespace(first=lambda: (1,) if invalid else None)))
    getattr(module, step)()
    return statements


def _in_transaction(statements: list) -> list:
    return statements[:statements.index(BEGIN_AUTOCOMMIT)]


def _in_autocommit(statements: list) -> list:
    return statements[statements.index(BEGIN_AUTOCOMMIT) + 1:statements.index(END_AUTOCOMMIT)]


def _parents(down) -> list:
    return list(down) if isinstance(down, (list, tuple)) else [down] if down else []


def _revisions() -> dict:
    revisions = {}
    for path in VERSIONS.glob("*.py"):
        values = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("revision", "down_revision"):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(values.get("revision"), str):
            revisions[values["revision"]] = values.get("down_revision")
    return revisions


def _ancestors(revisions: dict, revision: str) -> set:
    seen, todo = set(), [revision]
    while todo:
        for parent in _parents(revisions.get(todo.pop())):
            if parent not in seen:
                seen.add(parent)
                todo.append(parent)
    return seen


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_prd287_w2_and_sits_under_the_one_head():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    # messages_chat_created_index_20261203 chained onto this revision
    # (tests/test_messages_chat_created_index_migration.py pins it).
    assert [rev for rev, down in revisions.items() if REVISION in _parents(down)] == [CHILD]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    (head,) = heads
    assert head == REVISION or REVISION in _ancestors(revisions, head)
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{head}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_docstring_says_why_there_is_a_fourth_message_column():
    doc = MIGRATION.read_text(encoding="utf-8")
    assert "reply_to_message_id" in doc and "the fourth is the wave's own" in doc
    assert "messages.source" in doc


def test_the_upgrade_bounds_its_wait_swaps_the_checks_and_writes_no_row():
    statements = _statements("upgrade")
    transaction = _in_transaction(statements)
    assert transaction[0] == SET_TIMEOUT and transaction[-1] == DEFAULT_TIMEOUT
    assert statements[-1] == END_AUTOCOMMIT
    (swap,) = [s for s in transaction if "ADD CONSTRAINT check_chat_kind" in s]
    assert swap.startswith("DO $$") and "strpos(pg_get_constraintdef(oid), '''room''') > 0" in swap
    assert ("ALTER TABLE chats DROP CONSTRAINT IF EXISTS check_chat_kind, ADD CONSTRAINT check_chat_kind "
            f"{WIDER} NOT VALID;") in swap
    (room_kind,) = [s for s in transaction if "ADD CONSTRAINT ck_chats_room_kind" in s]
    assert "IF NOT EXISTS (SELECT 1 FROM pg_constraint" in room_kind and "'ck_chats_room_kind')" in room_kind
    assert f"ADD CONSTRAINT ck_chats_room_kind {ROOM_KIND_RULE} NOT VALID;" in room_kind
    room_kind_column = transaction.index("ALTER TABLE chats ADD COLUMN IF NOT EXISTS room_kind VARCHAR(64);")
    assert room_kind_column < transaction.index(swap) < transaction.index(room_kind)
    assert not [s for s in statements if ROW_WRITES.search(s)]
    assert _module().LOCK_TIMEOUT == "10s"


def test_the_transaction_reads_no_table_and_the_scans_run_outside_it():
    """Validating a check reads ``chats`` and building an index reads ``messages``: neither may run while
    the transaction holds ACCESS EXCLUSIVE on both."""
    statements = _statements("upgrade")
    transaction, autocommit = _in_transaction(statements), _in_autocommit(statements)
    assert not [s for s in transaction if "VALIDATE CONSTRAINT" in s]
    assert not [s for s in transaction if re.search(r"INDEX .* ON messages", s)]
    assert autocommit == [*VALIDATES, *(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} {definition};"
                                        for name, definition in MESSAGE_INDEXES.items())]


def test_an_invalid_leftover_of_a_failed_concurrent_build_is_dropped_before_it_is_rebuilt():
    autocommit = _in_autocommit(_statements("upgrade", invalid=True))
    for name, definition in MESSAGE_INDEXES.items():
        drop = autocommit.index(f"DROP INDEX CONCURRENTLY IF EXISTS {name};")
        assert autocommit[drop + 1] == f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} {definition};"
    assert not [s for s in _in_autocommit(_statements("upgrade")) if s.startswith("DROP INDEX")]


def test_the_upgrade_adds_every_piece_only_when_missing():
    statements = _statements("upgrade")
    for column in NEW_MESSAGE_COLUMNS:
        assert [s for s in statements if s.startswith(f"ALTER TABLE messages ADD COLUMN IF NOT EXISTS {column} ")]
    for name in FOREIGN_KEYS:
        (added,) = [s for s in statements if f"ADD CONSTRAINT {name} " in s]
        assert (f"IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass('messages') "
                f"AND conname = '{name}')") in added
        assert "ON DELETE SET NULL NOT VALID" in added
    (members,) = [s for s in statements if s.startswith("CREATE TABLE IF NOT EXISTS chat_members (")]
    assert "created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT clock_timestamp()" in members
    assert "ALTER TABLE chat_members ALTER COLUMN created_at SET DEFAULT clock_timestamp();" in statements
    for index in MEMBER_INDEXES + tuple(MESSAGE_INDEXES):
        assert [s for s in statements if re.search(rf"INDEX (CONCURRENTLY )?IF NOT EXISTS {index} ON ", s)], index


def test_the_downgrade_refuses_in_the_database_while_a_room_exists():
    statements = _statements("downgrade")  # no connection asked for: the check is SQL, as offline needs
    assert statements[0] == SET_TIMEOUT and statements[-1] == DEFAULT_TIMEOUT
    check = statements[1]
    assert check.startswith("DO $$") and "FROM chats WHERE kind = 'room'" in check
    assert "' || rooms || ' room(s) exist" in check and "Nothing was changed" in check
    assert statements[-3:-1] == [f"ALTER TABLE chats ADD CONSTRAINT check_chat_kind {NARROWER} NOT VALID;",
                                 "ALTER TABLE chats VALIDATE CONSTRAINT check_chat_kind;"]
    assert BEGIN_AUTOCOMMIT not in statements
    for name in MESSAGE_INDEXES:
        assert f"DROP INDEX IF EXISTS {name};" in statements


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter."""
    for statement in _statements("upgrade", invalid=True) + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


def test_the_models_declare_what_the_upgrade_adds():
    chats = str(CreateTable(Chat.__table__).compile(dialect=postgresql.dialect()))
    assert "CONSTRAINT check_chat_kind CHECK (kind IN ('user', 'auto', 'room'))" in chats
    assert "CONSTRAINT ck_chats_room_kind CHECK ((kind = 'room') = (room_kind IS NOT NULL))" in chats
    assert "room_kind VARCHAR(64)" in chats
    messages = str(CreateTable(Message.__table__).compile(dialect=postgresql.dialect()))
    for name in FOREIGN_KEYS:
        assert f"CONSTRAINT {name} FOREIGN KEY" in messages and "ON DELETE SET NULL" in messages
    assert {"mentions", *NEW_MESSAGE_COLUMNS} <= set(Message.__table__.columns.keys())
    assert all(Message.__table__.columns[c].nullable for c in NEW_MESSAGE_COLUMNS)
    members = str(CreateTable(ChatMember.__table__).compile(dialect=postgresql.dialect()))
    # PRD-303 US-C1 widened the rule this revision added to one of three (prd303_end_users_in_rooms_20261213);
    # this revision's own statement keeps the narrower rule it shipped (the file test above).
    assert ("CONSTRAINT ck_chat_members_one_member CHECK (num_nonnulls(user_id, agent_id, end_user_record_id) = 1)"
            in members)
    assert "CONSTRAINT ck_chat_members_role CHECK (role IN ('owner', 'member', 'viewer'))" in members
    assert "created_at TIMESTAMP WITH TIME ZONE DEFAULT clock_timestamp() NOT NULL" in members
    # PRD-303 adds the end user's two indexes beside this revision's six.
    assert {index.name for index in ChatMember.__table__.indexes} == set(MEMBER_INDEXES) | {
        "uq_chat_members_active_end_user", "ix_chat_members_end_user"}
    declared = {index.name: index for index in Message.__table__.indexes}
    for name, definition in MESSAGE_INDEXES.items():  # the same name and definition on both sides
        assert str(CreateIndex(declared[name]).compile(dialect=postgresql.dialect())) == (
            f"CREATE INDEX {name} {definition}")
    assert set(_module().MESSAGE_INDEXES) == set(MESSAGE_INDEXES.items())


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session, seed_workspace):
    """The schema ``create_all`` built, a workspace and a person; rolled back with ``db_session``."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    db_session.execute(text("DELETE FROM chats WHERE kind = 'room'"))  # none of another test's, in this transaction
    tag = uuid.uuid4().hex[:10]
    user_id = db_session.execute(text(
        "INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
        {"u": f"prd289-mig-{tag}", "e": f"prd289-mig-{tag}@example.invalid"}).scalar_one()
    return SimpleNamespace(db=db_session, workspace=seed_workspace(), user_id=user_id)


def _run(db, step: str) -> None:
    """``step`` on the test's transaction: its ``autocommit_block`` stays inside it, so CONCURRENTLY,
    which Postgres refuses in a transaction, is taken out of the statements run here."""
    module = _module()
    module.op = SimpleNamespace(
        execute=lambda sql: db.execute(text(sql.replace(" CONCURRENTLY", ""))),
        get_context=lambda: SimpleNamespace(autocommit_block=nullcontext),
        get_bind=lambda: db)
    getattr(module, step)()


def _check(db, name: str):
    return db.execute(text("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = :n"),
                      {"n": name}).scalar()


def _columns(db, table: str) -> set:
    return set(db.execute(text("SELECT column_name FROM information_schema.columns WHERE table_name = :t"),
                          {"t": table}).scalars().all())


def _indexes(db, table: str) -> set:
    return set(db.execute(text("SELECT indexname FROM pg_indexes WHERE tablename = :t"), {"t": table}).scalars().all())


def _chat(db, workspace, user_id, kind="user", room_kind=None) -> str:
    return str(db.execute(text(
        "INSERT INTO chats (id, user_id, workspace_id, title, visibility, kind, room_kind) "
        "VALUES (gen_random_uuid(), :u, CAST(:w AS uuid), :t, 'private', :k, :rk) RETURNING id"),
        {"u": user_id, "w": workspace, "t": f"prd289-{uuid.uuid4().hex[:8]}", "k": kind, "rk": room_kind}).scalar_one())


def _allows_rooms(db) -> bool:
    """Postgres writes an IN list back as ``= ANY (ARRAY[...])``, so the check is read by its values."""
    rule = _check(db, "check_chat_kind")
    return all(f"'{kind}'" in rule for kind in ("user", "auto", "room"))


def _checks(db) -> dict:
    """The two checks on ``chats``: each one's oid (a new one when added again) and whether it is validated."""
    rows = db.execute(text(
        "SELECT conname, oid, convalidated FROM pg_constraint WHERE conrelid = to_regclass('chats') "
        "AND conname IN ('check_chat_kind', 'ck_chats_room_kind')")).all()
    return {row.conname: (row.oid, row.convalidated) for row in rows}


def _assert_the_wave_is_there(db) -> None:
    assert _allows_rooms(db)
    assert "room_kind IS NOT NULL" in _check(db, "ck_chats_room_kind")
    assert sorted(validated for _oid, validated in _checks(db).values()) == [True, True]
    assert "room_kind" in _columns(db, "chats")
    assert set(NEW_MESSAGE_COLUMNS) <= _columns(db, "messages")
    assert {name for name in FOREIGN_KEYS if _check(db, name)} == set(FOREIGN_KEYS)
    assert set(MESSAGE_INDEXES) <= _indexes(db, "messages")
    assert set(MEMBER_INDEXES) <= _indexes(db, "chat_members")
    assert "clock_timestamp()" in db.execute(text(
        "SELECT column_default FROM information_schema.columns WHERE table_name = 'chat_members' "
        "AND column_name = 'created_at'")).scalar()


def test_over_create_all_the_upgrade_twice_changes_nothing_and_resets_lock_timeout(pg):
    _assert_the_wave_is_there(pg.db)
    before = _checks(pg.db)

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    _assert_the_wave_is_there(pg.db)
    assert _checks(pg.db) == before  # neither check dropped and added again: chats was not read
    setting, default = pg.db.execute(text("SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_from_the_schema_before_the_wave_the_upgrade_builds_it_and_keeps_personal_rows(pg):
    chat_id = _chat(pg.db, pg.workspace, pg.user_id)
    message_id = pg.db.execute(text(
        "INSERT INTO messages (id, chat_id, workspace_id, role, parts) "
        "VALUES (gen_random_uuid(), CAST(:c AS uuid), CAST(:w AS uuid), 'user', CAST(:p AS jsonb)) RETURNING id"),
        {"c": chat_id, "w": pg.workspace, "p": '[{"type": "text", "text": "hello"}]'}).scalar_one()

    _run(pg.db, "downgrade")  # the schema before the wave
    assert not _allows_rooms(pg.db) and "'auto'" in _check(pg.db, "check_chat_kind")
    assert _check(pg.db, "ck_chats_room_kind") is None
    assert pg.db.execute(text("SELECT to_regclass('chat_members')")).scalar() is None
    assert not set(NEW_MESSAGE_COLUMNS) & _columns(pg.db, "messages")

    _run(pg.db, "upgrade")

    _assert_the_wave_is_there(pg.db)
    row = pg.db.execute(text(
        "SELECT m.role, m.parts, m.author_user_id, m.author_agent_id, m.mentions, m.reply_to_message_id, "
        "c.kind, c.room_kind FROM messages m JOIN chats c ON c.id = m.chat_id WHERE m.id = :m"),
        {"m": message_id}).one()
    assert (row.role, row.parts, row.kind) == ("user", [{"type": "text", "text": "hello"}], "user")
    assert (row.author_user_id, row.author_agent_id, row.mentions, row.reply_to_message_id, row.room_kind) == (
        None, None, None, None, None)
    room = _chat(pg.db, pg.workspace, pg.user_id, kind="room", room_kind="channel")
    assert room


def test_a_room_stops_the_downgrade_and_nothing_changes(pg):
    _chat(pg.db, pg.workspace, pg.user_id, kind="room", room_kind="standup")

    with pytest.raises(DBAPIError, match=r"1 room\(s\) exist"):
        with pg.db.begin_nested():
            _run(pg.db, "downgrade")

    _assert_the_wave_is_there(pg.db)


def test_after_the_downgrade_a_room_is_refused_again(pg):
    _run(pg.db, "downgrade")

    with pytest.raises(IntegrityError, match="check_chat_kind"):
        with pg.db.begin_nested():
            pg.db.execute(text(
                "INSERT INTO chats (id, user_id, workspace_id, title, visibility, kind) "
                "VALUES (gen_random_uuid(), :u, CAST(:w AS uuid), 'r', 'private', 'room')"),
                {"u": pg.user_id, "w": pg.workspace})
    _run(pg.db, "upgrade")
    _assert_the_wave_is_there(pg.db)
