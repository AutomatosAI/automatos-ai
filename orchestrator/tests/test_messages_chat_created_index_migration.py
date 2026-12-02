"""messages_chat_created_index_20261203: a chat's messages, read by ``ix_messages_chat_created``.

* The revision chains onto ``prd289_w1_rooms_20261202`` and sits under the one head: it is the head,
  or an ancestor of it (another revision may chain onto it later; then only the head pins move). Both
  head pins name it in their history.
* Its upgrade runs nothing in the transaction: in an ``autocommit_block`` it builds
  ``ix_messages_chat_created ON messages (chat_id, created_at, id)`` ``CONCURRENTLY IF NOT EXISTS``,
  dropping an INVALID leftover of the same name first. Its downgrade drops the index ``CONCURRENTLY``
  in an ``autocommit_block``. It writes no row.
* The file names no table to create or drop, anywhere: ``scripts/generate_schema_baseline.py`` reads
  every migration file as text for the tables it creates, and re-runs the upgrade of a revision it
  believes creates a missing one (an ``autocommit_block`` there would fail).
* The model declares the same index: same name, same columns, same order.
* On Postgres, inside a transaction rolled back at the end (so the ``autocommit_block`` is the test's
  transaction, and ``CONCURRENTLY``, which Postgres refuses inside one, is left out of the statements
  run there; the file tests above pin it in the real statements): over ``create_all``'s schema the
  index is there and the upgrade twice changes nothing; the downgrade removes it; the upgrade builds it
  again on ``(chat_id, created_at, id)``, in that order, valid.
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
MIGRATION = VERSIONS / f"{REVISION}.py"
INDEX = "ix_messages_chat_created"
COLUMNS = ("chat_id", "created_at", "id")
DEFINITION = f"ON messages ({', '.join(COLUMNS)})"
CREATE = f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {INDEX} {DEFINITION};"
DROP = f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX};"
BEGIN_AUTOCOMMIT, END_AUTOCOMMIT = "<autocommit>", "</autocommit>"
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


def _statements(step: str, invalid: bool = False) -> list:
    """What ``step`` sends, with markers around its ``autocommit_block``; ``invalid``: the index the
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
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    (head,) = heads
    assert head == REVISION or REVISION in _ancestors(revisions, head)
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{head}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_builds_the_index_concurrently_outside_the_transaction():
    assert _statements("upgrade") == [BEGIN_AUTOCOMMIT, CREATE, END_AUTOCOMMIT]


def test_an_invalid_leftover_of_a_failed_concurrent_build_is_dropped_before_it_is_rebuilt():
    assert _statements("upgrade", invalid=True) == [BEGIN_AUTOCOMMIT, DROP, CREATE, END_AUTOCOMMIT]


def test_the_downgrade_drops_the_index_concurrently_outside_the_transaction():
    assert _statements("downgrade") == [BEGIN_AUTOCOMMIT, DROP, END_AUTOCOMMIT]


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter."""
    for statement in _statements("upgrade", invalid=True) + _statements("downgrade"):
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
    """The schema ``create_all`` built; rolled back with ``db_session``."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return db_session


def _run(db, step: str) -> None:
    """``step`` on the test's transaction: its ``autocommit_block`` stays inside it, so CONCURRENTLY,
    which Postgres refuses in a transaction, is taken out of the statements run here."""
    module = _module()
    module.op = SimpleNamespace(
        execute=lambda sql: db.execute(text(sql.replace(" CONCURRENTLY", ""))),
        get_context=lambda: SimpleNamespace(autocommit_block=nullcontext),
        get_bind=lambda: db)
    getattr(module, step)()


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
