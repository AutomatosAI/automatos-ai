"""agents_slug_per_workspace_20261211: an agent's slug is unique per workspace on every database (PRD-274).

* The revision chains onto ``prd300_w1_dashboards_20261210`` and sits under the one head: it is the head, or an
  ancestor of it (a revision chained on later moves only the head pins). Both head pins name it.
* The upgrade, between a bounded wait for a lock (``SET LOCAL lock_timeout``) and its reset, drops
  ``idx_agents_slug_unique`` ``IF EXISTS``, inside a ``DO`` block. It reads and writes no row. The downgrade sends
  nothing.
* The index is the one ``20260226_cto_agent`` makes, and no other revision names it. The ``Agent`` model declares
  the per-workspace rule (``uq_agent_workspace_slug``) and nothing unique on the slug alone.
* The file names no table to create or drop: ``scripts/generate_schema_baseline.py`` reads every migration file as
  text for the tables it creates, and the upgrade part of it for the tables it drops.
* A fresh build runs the drop: the generator's replay skips every ``op.execute`` statement that begins with
  ``DROP``, and no statement of the upgrade does. With the generator's own tolerant ops installed, a plain drop of
  the index is skipped and the upgrade removes it.
* On Postgres, inside a transaction rolled back at the end (rows, the index the test builds and the index's drop
  all go with it): over the schema ``create_all`` built (no such index) the upgrade twice changes nothing; on a
  database that has the index, as a fresh install or an old one does, the upgrade removes it and a second run
  changes nothing; ``uq_agent_workspace_slug`` stays. With the index, a workspace's copy of a marketplace agent
  under the marketplace agent's slug is refused (the fault). After the upgrade the marketplace agent and two
  workspaces' copies share the slug, and a second agent with it in one workspace is still refused.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import UniqueConstraint, text
from sqlalchemy.exc import IntegrityError

from core.models import Agent

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "agents_slug_per_workspace_20261211", "prd300_w1_dashboards_20261210"
MIGRATION = VERSIONS / f"{REVISION}.py"
OLD_MIGRATION = VERSIONS / "20260226_add_cto_agent_columns.py"
GENERATOR = ORCH / "scripts" / "generate_schema_baseline.py"
INDEX = "idx_agents_slug_unique"
PER_WORKSPACE = "uq_agent_workspace_slug"
SET_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
DROP_IN_A_BLOCK = f"DO $$ BEGIN DROP INDEX IF EXISTS {INDEX}; END $$;"
# The index as 20260226_cto_agent makes it (op.create_index, unique, partial), and as Postgres reports it.
OLD_INDEX = f"CREATE UNIQUE INDEX {INDEX} ON agents (slug) WHERE slug IS NOT NULL"
OLD_INDEX_REPORTED = f"CREATE UNIQUE INDEX {INDEX} ON agents USING btree (slug) WHERE (slug IS NOT NULL)"
PER_WORKSPACE_REPORTED = "UNIQUE (workspace_id, slug)"
# scripts/generate_schema_baseline.py: the statements its replay skips, and its two table patterns.
GENERATOR_POLICY = r're.match(r"\s*(DROP|TRUNCATE)\b", a[0], re.I)'
GENERATOR_SKIPS = re.compile(r"\s*(DROP|TRUNCATE)\b", re.I)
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
    """What ``step`` sends through ``op.execute``."""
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


def test_the_revision_chains_onto_prd300_w1_and_sits_under_the_one_head():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    (head,) = heads
    assert head == REVISION or REVISION in _ancestors(revisions, head)
    assert "20260226_cto_agent" in _ancestors(revisions, REVISION)  # the revision that makes the index runs first
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{head}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_bounds_its_wait_and_drops_only_the_table_wide_index_if_it_exists():
    assert _statements("upgrade") == [SET_LOCK_TIMEOUT, DROP_IN_A_BLOCK, DEFAULT_LOCK_TIMEOUT]
    for statement in _statements("upgrade"):
        assert not re.search(r"\b(UPDATE \w+ SET|DELETE FROM|INSERT INTO|SELECT)\b", statement), statement
        assert PER_WORKSPACE not in statement


def test_the_downgrade_sends_nothing():
    assert _statements("downgrade") == []


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter."""
    for statement in _statements("upgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


def test_the_index_is_the_one_20260226_cto_agent_makes_and_no_other_revision_names_it():
    old = " ".join(OLD_MIGRATION.read_text(encoding="utf-8").split())
    assert (f'op.create_index( "{INDEX}", "agents", ["slug"], unique=True, '
            'postgresql_where=sa.text("slug IS NOT NULL"), )') in old
    naming = sorted(path.name for path in VERSIONS.glob("*.py") if INDEX in path.read_text(encoding="utf-8"))
    assert naming == sorted([OLD_MIGRATION.name, MIGRATION.name])


def test_the_model_declares_the_per_workspace_rule_and_nothing_unique_on_the_slug_alone():
    uniques = {constraint.name: tuple(column.name for column in constraint.columns)
               for constraint in Agent.__table__.constraints if isinstance(constraint, UniqueConstraint)}
    assert uniques[PER_WORKSPACE] == ("workspace_id", "slug")
    assert ("slug",) not in uniques.values()
    assert not [index for index in Agent.__table__.indexes
                if index.unique and [column.name for column in index.columns] == ["slug"]]
    assert not Agent.__table__.c.slug.unique


def test_the_schema_baseline_finds_no_table_created_or_dropped_in_the_file():
    source = MIGRATION.read_text(encoding="utf-8")
    assert BASELINE_CREATES.findall(source) == []
    assert BASELINE_DROPS.findall(source) == []
    assert "op.create_table" not in source and "op.drop_table" not in source


def test_the_fresh_build_replay_skips_no_statement_of_the_upgrade():
    """The generator never runs a statement that begins with DROP; the upgrade's drop sits in a DO block."""
    assert GENERATOR_POLICY in GENERATOR.read_text(encoding="utf-8")
    assert [statement for statement in _statements("upgrade") if GENERATOR_SKIPS.match(statement)] == []


# --------------------------------------------------------------------------- Postgres (CI)


def _run(db, step: str) -> None:
    for statement in _statements(step):
        db.execute(text(statement))


def _index(db):
    """The index as Postgres reports it (the table's schema left out); None when there is none."""
    found = db.execute(text("SELECT pg_get_indexdef(to_regclass(:name))"), {"name": INDEX}).scalar()
    return None if found is None else re.sub(r" ON (?:\w+\.)?agents ", " ON agents ", found)


def _per_workspace_rule(db):
    return db.execute(text(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
        "WHERE conname = :name AND conrelid = to_regclass('agents')"), {"name": PER_WORKSPACE}).scalar()


def _with_the_old_index(db) -> None:
    """The database as a fresh install, or an old one, has it: ``20260226_cto_agent``'s index. Rows other tests
    committed may share a slug (nothing refuses that on a database ``create_all`` built), so inside this test's
    transaction, which is rolled back, their slugs are set aside first."""
    db.execute(text(
        "UPDATE agents SET slug = NULL WHERE slug IN "
        "(SELECT slug FROM agents WHERE slug IS NOT NULL GROUP BY slug HAVING count(*) > 1)"))
    db.execute(text(OLD_INDEX))
    assert _index(db) == OLD_INDEX_REPORTED


def _agent(db, slug: str, workspace_id=None, cloned_from=None) -> int:
    """A marketplace agent (no workspace), or a workspace's agent (its copy when ``cloned_from`` is given)."""
    return db.execute(text(
        "INSERT INTO agents (name, agent_type, owner_type, is_approved, status, slug, workspace_id, cloned_from_id) "
        "VALUES ('Front desk', 'custom', :owner, true, 'active', :slug, CAST(:ws AS uuid), :source) RETURNING id"),
        {"owner": "marketplace" if workspace_id is None else "workspace", "slug": slug, "ws": workspace_id,
         "source": cloned_from}).scalar()


def _slug() -> str:
    return f"slug-per-workspace-{uuid.uuid4().hex[:8]}"


def test_over_create_all_there_is_no_such_index_and_the_upgrade_twice_changes_nothing(db_session):
    assert _index(db_session) is None
    assert _per_workspace_rule(db_session) == PER_WORKSPACE_REPORTED

    _run(db_session, "upgrade")
    _run(db_session, "upgrade")

    assert _index(db_session) is None
    assert _per_workspace_rule(db_session) == PER_WORKSPACE_REPORTED
    setting, default = db_session.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_on_a_database_that_has_the_index_the_upgrade_removes_it_and_runs_twice(db_session):
    _with_the_old_index(db_session)

    _run(db_session, "upgrade")
    assert _index(db_session) is None
    assert _per_workspace_rule(db_session) == PER_WORKSPACE_REPORTED

    _run(db_session, "upgrade")
    assert _index(db_session) is None
    assert _per_workspace_rule(db_session) == PER_WORKSPACE_REPORTED


def test_with_the_index_a_workspace_copy_of_a_marketplace_agent_is_refused(db_session, seed_workspace):
    """The fault this revision removes: a roster copy keeps its marketplace agent's slug."""
    _with_the_old_index(db_session)
    slug = _slug()
    marketplace = _agent(db_session, slug)

    with pytest.raises(IntegrityError, match=INDEX):
        with db_session.begin_nested():
            _agent(db_session, slug, seed_workspace(), marketplace)


def test_after_the_upgrade_a_slug_is_unique_per_workspace_only(db_session, seed_workspace):
    _with_the_old_index(db_session)
    _run(db_session, "upgrade")
    slug, first, second = _slug(), seed_workspace(), seed_workspace()

    marketplace = _agent(db_session, slug)
    _agent(db_session, slug, first, marketplace)
    _agent(db_session, slug, second, marketplace)
    held = db_session.execute(text("SELECT count(*) FROM agents WHERE slug = :s"), {"s": slug}).scalar()
    assert held == 3

    with pytest.raises(IntegrityError, match=PER_WORKSPACE):
        with db_session.begin_nested():
            _agent(db_session, slug, first)


@pytest.fixture
def generator_ops():
    """The generator's tolerant ops, installed as a fresh build installs them, and taken off after the test
    together with what they logged: ``Operations`` is left as it was found."""
    from alembic.operations import Operations

    from scripts import generate_schema_baseline as gsb

    names = [name for name in gsb._OP_NAMES if getattr(Operations, name, None) is not None]
    own = {name: Operations.__dict__[name] for name in names if name in Operations.__dict__}
    logged = len(gsb.SKIPPED_OPS)
    gsb._install_tolerant_ops()
    try:
        yield gsb.SKIPPED_OPS
    finally:
        for name in names:
            if name in own:
                setattr(Operations, name, own[name])
            else:
                delattr(Operations, name)
        del gsb.SKIPPED_OPS[logged:]


def _replay(db, step) -> None:
    """``step`` through alembic's ``op`` on the test's connection, as the generator's replay runs a revision."""
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    with Operations.context(MigrationContext.configure(db.connection())):
        step()


def test_a_fresh_build_skips_a_plain_drop_but_runs_the_upgrade(db_session, generator_ops):
    from alembic import op

    _with_the_old_index(db_session)

    _replay(db_session, lambda: op.execute(f"DROP INDEX IF EXISTS {INDEX};"))
    assert _index(db_session) == OLD_INDEX_REPORTED  # the generator's policy: a plain drop never runs
    assert any("skipped by policy" in reason for reason in generator_ops)

    _replay(db_session, _module().upgrade)
    assert _index(db_session) is None
    assert _per_workspace_rule(db_session) == PER_WORKSPACE_REPORTED
