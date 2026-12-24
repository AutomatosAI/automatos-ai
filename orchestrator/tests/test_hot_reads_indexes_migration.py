"""hot_reads_indexes_20261224: indexes for frequent reads that had none.

* The revision chains onto ``prd317_prompt_version_aim_20261223``; both head pins name it.
* Its upgrade builds each index ``CONCURRENTLY IF NOT EXISTS`` in an ``autocommit_block``, under an advisory lock it
  polls for and always releases, dropping an INVALID leftover of the same name first. The downgrade drops them.
* Its statements go to the connection, never through ``op.execute``, which the fresh-install build wraps in a savepoint
  (refused outside a transaction): ``heartbeat_results`` has no model, so its index comes from here alone.
* The models declare the same indexes, word for word.
* On Postgres, over empty temporary copies of the four tables, so no other test's table is locked: the upgrade builds
  the indexes as ``create_all`` does, a second run changes nothing, and the downgrade removes them.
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
from core.models.core import BoardTask, LLMUsage
from core.models.orchestration import OrchestrationRun

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "hot_reads_indexes_20261224", "prd317_prompt_version_aim_20261223"
MIGRATION = VERSIONS / f"{REVISION}.py"
TABLES = ("board_tasks", "orchestration_runs", "llm_usage", "heartbeat_results")
NO_MODEL = "ix_heartbeat_results_primitive"
NAMES = ("ix_board_tasks_live", "ix_board_tasks_sla_due", "ix_orchestration_runs_state", "ix_llm_usage_execution",
         NO_MODEL)
BEGIN_AUTOCOMMIT, END_AUTOCOMMIT, SLEEP = "<autocommit>", "</autocommit>", "<sleep>"
LOCK_KEY = 2_026_122_401
TRY_LOCK = f"SELECT pg_try_advisory_lock({LOCK_KEY});"
UNLOCK = f"SELECT pg_advisory_unlock({LOCK_KEY});"
INVALID_CHECK = ("SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                 "WHERE c.relname = :name AND NOT i.indisvalid")
# scripts/generate_schema_baseline.py re-runs a revision whose text creates a missing table.
BASELINE_TABLES = re.compile(r"(CREATE|DROP) TABLE|op\.(create|drop)_table", re.I)


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _create(name: str) -> str:
    return f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} {dict(_module().INDEXES)[name]};"


def _drop(name: str) -> str:
    return f"DROP INDEX CONCURRENTLY IF EXISTS {name};"


def _sent(step: str, *, invalid: str = "", held_for: int = 0, failing: str = "", sent: list | None = None) -> list:
    """What ``step`` sends on its connection, in order. ``invalid``: the index a failed build left INVALID.
    ``held_for``: polls during which another runner holds the lock. ``failing``: the statement that raises. The fake
    ``op`` has no ``execute``, so a statement sent through it would fail the test."""
    module = _module()
    sent = [] if sent is None else sent
    refusals = iter([False] * held_for)

    @contextmanager
    def _autocommit():
        sent.append(BEGIN_AUTOCOMMIT)
        yield
        sent.append(END_AUTOCOMMIT)

    def _execute(clause, params=None):
        statement = str(clause)
        sent.append(statement)
        if statement == failing:
            raise RuntimeError("the build failed")
        left_over = (params or {}).get("name") == invalid
        return SimpleNamespace(first=lambda: (1,) if left_over else None, scalar=lambda: next(refusals, True))

    module.op = SimpleNamespace(get_context=lambda: SimpleNamespace(autocommit_block=_autocommit),
                                get_bind=lambda: SimpleNamespace(execute=_execute))
    module.time = SimpleNamespace(sleep=lambda _seconds: sent.append(SLEEP))
    getattr(module, step)()
    return sent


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


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_the_head_before_it_and_both_pins_name_it():
    module = _module()
    assert (module.revision, module.down_revision) == (REVISION, PARENT)
    assert [rev for rev, down in _revisions().items() if down == PARENT] == [REVISION]
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")
    assert REVISION in (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain


def test_the_upgrade_builds_every_index_concurrently_on_the_connection_under_the_lock():
    assert tuple(name for name, _definition in _module().INDEXES) == NAMES
    builds = [statement for name in NAMES for statement in (INVALID_CHECK, _create(name))]
    assert _sent("upgrade") == [BEGIN_AUTOCOMMIT, TRY_LOCK, *builds, UNLOCK, END_AUTOCOMMIT]


def test_only_the_index_a_failed_build_left_invalid_is_dropped_before_it_is_built_again():
    sent = _sent("upgrade", invalid=NAMES[1])
    assert [statement for statement in sent if statement.startswith("DROP")] == [_drop(NAMES[1])]
    assert sent[sent.index(_drop(NAMES[1])) + 1] == _create(NAMES[1])


def test_the_downgrade_drops_every_index_concurrently_under_the_lock():
    drops = [_drop(name) for name in reversed(NAMES)]
    assert _sent("downgrade") == [BEGIN_AUTOCOMMIT, TRY_LOCK, *drops, UNLOCK, END_AUTOCOMMIT]


def test_a_second_runner_polls_for_the_lock_before_it_checks_or_builds():
    assert _sent("upgrade", held_for=2)[:7] == [
        BEGIN_AUTOCOMMIT, TRY_LOCK, SLEEP, TRY_LOCK, SLEEP, TRY_LOCK, INVALID_CHECK]
    assert "pg_advisory_lock(" not in MIGRATION.read_text(encoding="utf-8")  # never the blocking form


def test_the_lock_is_released_when_a_build_raises():
    sent: list = []
    with pytest.raises(RuntimeError, match="the build failed"):
        _sent("upgrade", failing=_create(NAMES[0]), sent=sent)
    assert sent == [BEGIN_AUTOCOMMIT, TRY_LOCK, INVALID_CHECK, _create(NAMES[0]), UNLOCK]


def test_the_file_creates_and_drops_no_table():
    assert not BASELINE_TABLES.search(MIGRATION.read_text(encoding="utf-8"))


def test_the_models_declare_the_same_indexes():
    declared = {index.name: str(CreateIndex(index).compile(dialect=postgresql.dialect()))
                for model in (BoardTask, OrchestrationRun, LLMUsage) for index in model.__table__.indexes}
    for name, definition in _module().INDEXES:
        if name != NO_MODEL:
            assert declared[name] == f"CREATE INDEX {name} {definition}"


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def copies(db_session):
    """``db_session`` where the four tables are empty temporary copies without an index: a temporary table hides the
    real one of its name. Rolled back at the end; the advisory lock outlives a rollback, so any hold is released."""
    for table in TABLES:
        db_session.execute(text(f"CREATE TEMP TABLE {table} (LIKE public.{table} INCLUDING DEFAULTS)"))
    yield db_session
    while db_session.execute(text(UNLOCK)).scalar():
        continue


def _never_wait(_seconds) -> None:
    raise AssertionError(f"advisory lock {LOCK_KEY} is held by another session: the test does not wait for it")


def _run(db, step: str) -> None:
    """``step`` inside the test's transaction, where Postgres refuses CONCURRENTLY: it is taken out here."""
    module = _module()
    bind = SimpleNamespace(
        execute=lambda clause, params=None: db.execute(text(str(clause).replace(" CONCURRENTLY", "")), params or {}))
    module.op = SimpleNamespace(get_context=lambda: SimpleNamespace(autocommit_block=nullcontext),
                                get_bind=lambda: bind)
    module.time = SimpleNamespace(sleep=_never_wait)
    getattr(module, step)()


def _built(db, *, temporary: bool) -> dict:
    """The valid indexes of ``NAMES`` on the temporary copies, or on the real tables: name to (oid, definition)."""
    rows = db.execute(text(
        "SELECT c.relname AS name, c.oid AS oid, pg_get_indexdef(c.oid) AS definition "
        "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
        "WHERE i.indisvalid AND c.relname = ANY(:names) AND (c.relnamespace = pg_my_temp_schema()) = :temporary"),
        {"names": list(NAMES), "temporary": temporary}).all()
    return {row.name: (row.oid, re.sub(r" ON [a-z0-9_]+\.", " ON ", row.definition)) for row in rows}


def test_the_upgrade_builds_the_indexes_create_all_builds_and_a_second_run_changes_nothing(copies):
    _run(copies, "upgrade")
    built = _built(copies, temporary=True)
    assert set(built) == set(NAMES)

    modelled = _built(copies, temporary=False)
    assert set(NAMES) - {NO_MODEL} <= set(modelled)
    for name, (_oid, definition) in modelled.items():
        assert built[name][1] == definition

    _run(copies, "upgrade")
    assert _built(copies, temporary=True) == built


def test_the_downgrade_removes_every_index_the_upgrade_built(copies):
    _run(copies, "upgrade")
    _run(copies, "downgrade")
    assert _built(copies, temporary=True) == {}
