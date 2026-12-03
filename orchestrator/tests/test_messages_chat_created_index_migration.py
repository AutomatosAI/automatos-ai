"""messages_chat_created_index_20261203: a chat's messages, read by ``ix_messages_chat_created``.

* The revision chains onto ``prd289_w1_rooms_20261202`` and sits under the one head: ``prd287_w4_key_tried_at_20261203`` (``CHILD``)
  chains onto it, so it is an ancestor of the head (a revision chained on later moves only the head pins). Both
  head pins name it in their history.
* Its upgrade runs nothing in the transaction: in an ``autocommit_block``, under a session-level
  advisory lock on one fixed key (two runners never check and build at once), it builds
  ``ix_messages_chat_created ON messages (chat_id, created_at, id)`` ``CONCURRENTLY IF NOT EXISTS``,
  dropping an INVALID leftover of the same name first. Its downgrade drops the index ``CONCURRENTLY``
  in an ``autocommit_block``, under the same lock. It writes no row.
* The lock is waited for by polling ``pg_try_advisory_lock`` (a session blocked in ``pg_advisory_lock``
  holds a snapshot the concurrent build would wait on), and released in a ``finally``: also when the
  build raises.
* The file names no table to create or drop, anywhere: ``scripts/generate_schema_baseline.py`` reads
  every migration file as text for the tables it creates, and re-runs the upgrade of a revision it
  believes creates a missing one (an ``autocommit_block`` there would fail).
* The model declares the same index: same name, same columns, same order.
* On Postgres, inside a transaction rolled back at the end (so the ``autocommit_block`` is the test's
  transaction, and ``CONCURRENTLY``, which Postgres refuses inside one, is left out of the statements
  run there; the file tests above pin it in the real statements): over ``create_all``'s schema the
  index is there and the upgrade twice changes nothing; the downgrade removes it; the upgrade builds it
  again on ``(chat_id, created_at, id)``, in that order, valid. After every step the connection holds
  no advisory lock: a session-level lock outlives a rollback, so one left behind would follow the
  pooled connection into other tests. The fixture also releases every advisory lock the connection
  holds when the test ends, and the test path never waits: a lock held elsewhere fails it at once.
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
from sqlalchemy.schema import CreateIndex

import core.models  # noqa: F401  (registers every table on Base)
from core.models.core import Message

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "messages_chat_created_index_20261203", "prd289_w1_rooms_20261202"
CHILD = "prd287_w4_key_tried_at_20261203"  # PRD-287 Wave 4's key-check column, on this one
MIGRATION = VERSIONS / f"{REVISION}.py"
INDEX = "ix_messages_chat_created"
COLUMNS = ("chat_id", "created_at", "id")
DEFINITION = f"ON messages ({', '.join(COLUMNS)})"
CREATE = f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {INDEX} {DEFINITION};"
DROP = f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX};"
BEGIN_AUTOCOMMIT, END_AUTOCOMMIT = "<autocommit>", "</autocommit>"
LOCK_KEY = 2_026_120_301
TRY_LOCK = f"SELECT pg_try_advisory_lock({LOCK_KEY});"
UNLOCK = f"SELECT pg_advisory_unlock({LOCK_KEY});"
INVALID_CHECK = ("SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                 "WHERE c.relname = :name AND NOT i.indisvalid")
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


def _statements(step: str, invalid: bool = False, held_for: int = 0, failing: str = "",
                statements: list | None = None) -> list:
    """What ``step`` sends, through ``op.execute`` and through the bind, in order, with markers around its
    ``autocommit_block``. ``invalid``: the index the upgrade asks about is an INVALID leftover of a failed
    concurrent build. ``held_for``: another runner holds the lock for that many polls. ``failing``: the
    ``op.execute`` statement that raises (it is recorded first, in ``statements`` when one is given)."""
    module = _module()
    statements = [] if statements is None else statements
    refusals = iter([False] * held_for)

    def _op_execute(statement):
        statements.append(statement)
        if statement == failing:
            raise RuntimeError("the build failed")

    @contextmanager
    def _autocommit():
        statements.append(BEGIN_AUTOCOMMIT)
        yield
        statements.append(END_AUTOCOMMIT)

    def _bind_execute(clause, *_args, **_kwargs):
        statements.append(str(clause))
        return SimpleNamespace(first=lambda: (1,) if invalid else None, scalar=lambda: next(refusals, True))

    module.op = SimpleNamespace(
        execute=_op_execute,
        get_context=lambda: SimpleNamespace(autocommit_block=_autocommit),
        get_bind=lambda: SimpleNamespace(execute=_bind_execute))
    module.time = SimpleNamespace(sleep=lambda _seconds: statements.append("<sleep>"))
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


def test_the_revision_chains_onto_prd289_w1_and_sits_under_the_one_head():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    # PRD-287 Wave 4 chained its revision onto this one (tests/test_prd287_w4_key_tried_migration.py pins it).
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


def test_the_upgrade_builds_the_index_concurrently_outside_the_transaction_under_the_lock():
    assert _statements("upgrade") == [BEGIN_AUTOCOMMIT, TRY_LOCK, INVALID_CHECK, CREATE, UNLOCK, END_AUTOCOMMIT]
    assert _module().INDEX_BUILD_LOCK_KEY == LOCK_KEY


def test_an_invalid_leftover_of_a_failed_concurrent_build_is_dropped_before_it_is_rebuilt():
    assert _statements("upgrade", invalid=True) == [
        BEGIN_AUTOCOMMIT, TRY_LOCK, INVALID_CHECK, DROP, CREATE, UNLOCK, END_AUTOCOMMIT]


def test_the_downgrade_drops_the_index_concurrently_outside_the_transaction_under_the_lock():
    assert _statements("downgrade") == [BEGIN_AUTOCOMMIT, TRY_LOCK, DROP, UNLOCK, END_AUTOCOMMIT]


def test_a_second_runner_waits_for_the_lock_before_it_checks_or_builds():
    """It polls (holding no snapshot between polls) until the first runner lets go, then checks."""
    assert _statements("upgrade", held_for=2) == [
        BEGIN_AUTOCOMMIT, TRY_LOCK, "<sleep>", TRY_LOCK, "<sleep>", TRY_LOCK,
        INVALID_CHECK, CREATE, UNLOCK, END_AUTOCOMMIT]
    assert "pg_advisory_lock(" not in MIGRATION.read_text(encoding="utf-8")  # never the blocking form


def test_the_lock_is_released_when_the_build_raises():
    statements: list = []
    with pytest.raises(RuntimeError, match="the build failed"):
        _statements("upgrade", failing=CREATE, statements=statements)
    assert statements == [BEGIN_AUTOCOMMIT, TRY_LOCK, INVALID_CHECK, CREATE, UNLOCK]  # the block never ended cleanly

    statements = []
    with pytest.raises(RuntimeError, match="the build failed"):
        _statements("downgrade", failing=DROP, statements=statements)
    assert statements == [BEGIN_AUTOCOMMIT, TRY_LOCK, DROP, UNLOCK]


def test_no_op_execute_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter. The INVALID check
    is the one statement that binds ``:name``, and it goes through ``bind.execute`` with its value."""
    sent = _statements("upgrade", invalid=True) + _statements("downgrade")
    for statement in [s for s in sent if s != INVALID_CHECK]:
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


def test_the_schema_baseline_finds_no_table_created_or_dropped_in_the_file():
    """A table the baseline believes this revision creates would have it re-run, autocommit block and all."""
    source = MIGRATION.read_text(encoding="utf-8")
    assert not BASELINE_CREATES.findall(source)
    assert not BASELINE_DROPS.findall(source.split("def downgrade")[0])
    assert "op.create_table" not in source


def test_the_model_declares_the_same_index():
    declared = {index.name: index for index in Message.__table__.indexes}
    assert str(CreateIndex(declared[INDEX]).compile(dialect=postgresql.dialect())) == (
        f"CREATE INDEX {INDEX} {DEFINITION}")
    assert (_module().INDEX, _module().DEFINITION) == (INDEX, DEFINITION)


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session):
    """The schema ``create_all`` built; rolled back with ``db_session``. A session-level advisory lock is
    not released by that rollback and the connection goes back to the pool, so at the end every hold of
    the key this connection still has is released (``pg_advisory_unlock`` is true while one is held)."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    yield db_session
    while db_session.execute(text(UNLOCK)).scalar():
        continue


def _never_wait(_seconds) -> None:
    raise AssertionError(f"advisory lock {LOCK_KEY} is held by another session: the test does not wait for it")


def _run(db, step: str) -> None:
    """``step`` on the test's transaction: its ``autocommit_block`` stays inside it, so CONCURRENTLY,
    which Postgres refuses in a transaction, is taken out of the statements run here. The advisory lock
    is taken and released on the test's own connection; a lock held elsewhere fails the test, never
    stalls it. Afterwards the connection holds the key no more."""
    module = _module()
    module.op = SimpleNamespace(
        execute=lambda sql: db.execute(text(sql.replace(" CONCURRENTLY", ""))),
        get_context=lambda: SimpleNamespace(autocommit_block=nullcontext),
        get_bind=lambda: db)
    module.time = SimpleNamespace(sleep=_never_wait)
    getattr(module, step)()
    assert _holds_the_lock(db) == 0


def _holds_the_lock(db) -> int:
    """How many holds this connection has on the key (a bigint key is ``classid`` 0 and ``objsubid`` 1)."""
    return db.execute(text(
        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND pid = pg_backend_pid() "
        "AND classid = 0 AND objsubid = 1 AND objid::bigint = :key AND granted"), {"key": LOCK_KEY}).scalar()


def _index(db):
    """The index's oid, whether it is valid, and its columns in order; None when there is none."""
    row = db.execute(text(
        "SELECT i.indexrelid AS oid, i.indisvalid AS valid, "
        "array_agg(a.attname::text ORDER BY k.ord) AS columns "
        "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
        "CROSS JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord) "
        "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum "
        "WHERE c.relname = :name AND i.indrelid = to_regclass('messages') "
        "GROUP BY i.indexrelid, i.indisvalid"), {"name": INDEX}).first()
    return None if row is None else SimpleNamespace(oid=row.oid, valid=row.valid, columns=tuple(row.columns))


def test_over_create_all_the_index_is_there_and_the_upgrade_twice_changes_nothing(pg):
    before = _index(pg)
    assert before is not None and before.valid and before.columns == COLUMNS

    _run(pg, "upgrade")
    _run(pg, "upgrade")

    after = _index(pg)
    assert (after.oid, after.valid, after.columns) == (before.oid, True, COLUMNS)  # not built again


def test_the_downgrade_removes_the_index_and_the_upgrade_builds_it_again(pg):
    _run(pg, "downgrade")
    assert _index(pg) is None

    _run(pg, "upgrade")

    built = _index(pg)
    assert built is not None and built.valid and built.columns == COLUMNS
    _run(pg, "upgrade")
    assert _index(pg).oid == built.oid
