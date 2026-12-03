"""PRD-289 Wave 2 (US-201, §5.5): prd289_w2_agent_asks_20261203, the wave's one migration.

* The revision chains onto ``messages_chat_created_index_20261203`` and sits under the one head: it is the
  head, or an ancestor of it (another revision may chain onto it later; then only this file's ``PARENT`` and
  the head pins move). Both head pins name it in their history.
* Its upgrade makes ``agent_asks`` ``IF NOT EXISTS`` (``created_at`` by ``clock_timestamp()``, the state kept
  to four values) and its seven indexes ``IF NOT EXISTS`` (the two SET NULL foreign keys, the reply and the
  person, each have one); it writes no row. It waits for a lock at most ``LOCK_TIMEOUT``: its first statement
  sets it for its transaction, its last sets it back. Its downgrade removes the table.
* ``scripts/generate_schema_baseline.py`` reads each migration FILE as text: the words that make a table
  appear once, in the statement that makes ``agent_asks``, and nothing above ``def downgrade`` removes one.
* The model declares what the upgrade adds, so a database ``create_all`` built is already there.
* The workspace move classifies the table (moved with the rooms' rows).
* On Postgres, inside a transaction rolled back at the end: over ``create_all``'s schema the upgrade twice
  changes nothing; from the schema before the wave (made by the downgrade) the upgrade builds it all.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateIndex, CreateTable

import core.models  # noqa: F401  (registers every table on Base)
from core.models.agent_asks import AgentAsk

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd289_w2_agent_asks_20261203", "messages_chat_created_index_20261203"
MIGRATION = VERSIONS / f"{REVISION}.py"
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO|RENAME)\b", re.IGNORECASE)
INDEXES = {
    "ix_agent_asks_room": "ON agent_asks (chat_id, created_at, id)",
    "ix_agent_asks_to_agent": "ON agent_asks (to_agent_id, created_at, id)",
    "ix_agent_asks_from_agent": "ON agent_asks (from_agent_id, created_at, id)",
    "ix_agent_asks_root": "ON agent_asks (root_message_id)",
    "ix_agent_asks_reply": "ON agent_asks (reply_message_id)",
    "ix_agent_asks_root_user": "ON agent_asks (root_user_id)",
}
UNIQUE = {"uq_agent_asks_message": "ON agent_asks (message_id)"}
STATE_RULE = "CHECK (state IN ('waiting', 'answered', 'refused', 'timed_out'))"
COLUMNS = {"id", "workspace_id", "chat_id", "from_agent_id", "to_agent_id", "message_id", "reply_message_id",
           "root_message_id", "root_user_id", "hops", "waits", "state", "reason", "delivered_at", "answered_at",
           "followed_up_at", "created_at"}
# scripts/generate_schema_baseline.py's two patterns (``_created_by``, ``_final_state_dropped``).
BASELINE_CREATES = re.compile(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)
BASELINE_DROPS = re.compile(
    r"op\.drop_table\(\s*['\"]([A-Za-z_]\w*)['\"]|DROP TABLE\s+(?:IF EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)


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


def _statements(step: str) -> list:
    module = _module()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    getattr(module, step)()
    return statements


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


def test_the_revision_chains_onto_the_messages_index_and_sits_under_the_one_head():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    (head,) = heads
    assert head == REVISION or REVISION in _ancestors(revisions, head)
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{head}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_schema_baseline_reads_one_table_made_and_none_removed():
    source = MIGRATION.read_text(encoding="utf-8")
    assert [m.group(1) for m in BASELINE_CREATES.finditer(source)] == ["agent_asks"]
    upgrade = source.split("def downgrade")[0]
    assert [m.group(1) or m.group(2) for m in BASELINE_DROPS.finditer(upgrade)] == []
    assert not re.search(r"DROP TABLE IF EXISTS \{", upgrade)


def test_the_upgrade_makes_the_table_and_its_indexes_only_when_missing_and_writes_no_row():
    statements = _statements("upgrade")
    (table,) = [s for s in statements if s.startswith("CREATE TABLE IF NOT EXISTS agent_asks (")]
    assert "created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT clock_timestamp()" in table
    assert f"CONSTRAINT ck_agent_asks_state {STATE_RULE}" in table
    assert "root_user_id INTEGER REFERENCES users (id) ON DELETE SET NULL" in table
    assert "reply_message_id UUID REFERENCES messages (id) ON DELETE SET NULL" in table
    for column in ("chat_id UUID NOT NULL REFERENCES chats (id) ON DELETE CASCADE",
                   "message_id UUID NOT NULL REFERENCES messages (id) ON DELETE CASCADE",
                   "root_message_id UUID NOT NULL REFERENCES messages (id) ON DELETE CASCADE"):
        assert column in table
    for name, definition in INDEXES.items():
        assert f"CREATE INDEX IF NOT EXISTS {name} {definition};" in statements
    for name, definition in UNIQUE.items():
        assert f"CREATE UNIQUE INDEX IF NOT EXISTS {name} {definition};" in statements
    assert not [s for s in statements if ROW_WRITES.search(s)]


def test_the_upgrade_waits_for_a_lock_a_bounded_time_and_sets_it_back():
    statements = _statements("upgrade")

    assert statements[0] == f"SET LOCAL lock_timeout = '{_module().LOCK_TIMEOUT}';"
    assert statements[-1] == "SET LOCAL lock_timeout TO DEFAULT;"
    assert sum("lock_timeout" in s for s in statements) == 2


def test_each_set_null_foreign_key_has_its_index():
    statements = _statements("upgrade")

    for column in ("reply_message_id", "root_user_id"):
        assert [s for s in statements if s.startswith("CREATE INDEX IF NOT EXISTS")
                and s.endswith(f"ON agent_asks ({column});")], column


def test_the_downgrade_removes_the_table():
    assert _statements("downgrade") == ["DROP TABLE IF EXISTS agent_asks;"]


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


def test_the_model_declares_what_the_upgrade_adds():
    made = str(CreateTable(AgentAsk.__table__).compile(dialect=postgresql.dialect()))
    assert f"CONSTRAINT ck_agent_asks_state {STATE_RULE}" in made
    assert "created_at TIMESTAMP WITH TIME ZONE DEFAULT clock_timestamp() NOT NULL" in made
    assert set(AgentAsk.__table__.columns.keys()) == COLUMNS
    declared = {index.name: index for index in AgentAsk.__table__.indexes}
    assert set(declared) == set(INDEXES) | set(UNIQUE)
    for name, definition in INDEXES.items():
        assert str(CreateIndex(declared[name]).compile(dialect=postgresql.dialect())) == f"CREATE INDEX {name} {definition}"
    for name, definition in UNIQUE.items():
        assert str(CreateIndex(declared[name]).compile(dialect=postgresql.dialect())) == (
            f"CREATE UNIQUE INDEX {name} {definition}")


def test_the_workspace_move_moves_the_asks_with_the_rooms():
    from services.workspace_move.rules import CHATS
    from services.workspace_move.table_map import rule_for

    rule = rule_for("agent_asks")
    assert rule is not None and rule.category == CHATS


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session):
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return db_session


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def _indexes(db) -> set:
    return set(db.execute(text("SELECT indexname FROM pg_indexes WHERE tablename = 'agent_asks'")).scalars().all())


def _columns(db) -> set:
    return set(db.execute(text("SELECT column_name FROM information_schema.columns WHERE table_name = 'agent_asks'"))
               .scalars().all())


def test_over_create_all_the_upgrade_twice_changes_nothing(pg):
    before = (_columns(pg), _indexes(pg))
    assert before[0] == COLUMNS and set(INDEXES) | set(UNIQUE) <= before[1]

    _run(pg, "upgrade")
    _run(pg, "upgrade")

    assert (_columns(pg), _indexes(pg)) == before


def test_from_the_schema_before_the_wave_the_upgrade_builds_it_and_the_state_is_kept_to_four(pg):
    _run(pg, "downgrade")
    assert pg.execute(text("SELECT to_regclass('agent_asks')")).scalar() is None

    _run(pg, "upgrade")

    assert _columns(pg) == COLUMNS and set(INDEXES) | set(UNIQUE) <= _indexes(pg)
    assert "clock_timestamp()" in pg.execute(text(
        "SELECT column_default FROM information_schema.columns WHERE table_name = 'agent_asks' "
        "AND column_name = 'created_at'")).scalar()
    with pytest.raises(IntegrityError, match="ck_agent_asks_state"):
        with pg.begin_nested():
            pg.execute(text("ALTER TABLE agent_asks DROP CONSTRAINT IF EXISTS agent_asks_workspace_id_fkey"))
            pg.execute(text("ALTER TABLE agent_asks DROP CONSTRAINT IF EXISTS agent_asks_chat_id_fkey"))
            pg.execute(text("ALTER TABLE agent_asks DROP CONSTRAINT IF EXISTS agent_asks_from_agent_id_fkey"))
            pg.execute(text("ALTER TABLE agent_asks DROP CONSTRAINT IF EXISTS agent_asks_to_agent_id_fkey"))
            pg.execute(text("ALTER TABLE agent_asks DROP CONSTRAINT IF EXISTS agent_asks_message_id_fkey"))
            pg.execute(text("ALTER TABLE agent_asks DROP CONSTRAINT IF EXISTS agent_asks_root_message_id_fkey"))
            pg.execute(text(
                "INSERT INTO agent_asks (id, workspace_id, chat_id, from_agent_id, to_agent_id, message_id, "
                "root_message_id, hops, waits, state) VALUES (gen_random_uuid(), gen_random_uuid(), "
                "gen_random_uuid(), 1, 2, gen_random_uuid(), gen_random_uuid(), 1, false, 'pending')"))
