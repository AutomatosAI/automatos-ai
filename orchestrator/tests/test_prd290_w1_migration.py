"""prd290_w1_module_owner_20261203: a module's own agents and Playbooks, a third owner (PRD-290 Wave 1, US-102).

* The revision chains onto ``prd289_w2_agent_asks_20261203`` and sits under the one head; both head pins name it.
* The upgrade, as ``prd289_w4_room_mute_20261203``'s: in the transaction, between a bounded wait for a lock and
  its reset, the two swaps (``ck_agents_owner_type``, ``ck_recipes_owner_type``), each run only while the rule is
  there and does not allow ``module``, adding the wider rule ``NOT VALID``; then, in an ``autocommit_block``,
  each rule validated only while it is there and not validated. No row is written.
* The downgrade's statements sit inside ``downgrade``; it deletes no row and puts each rule back narrower
  ``NOT VALID``, between the bounded wait and its reset; the file names no table created or dropped.
* On Postgres, in a transaction rolled back at the end: over the schema ``create_all`` built (no rule), the
  upgrade twice adds nothing and a module row is written; with the rules the 2026-01-31 and 2026-02-01
  revisions added, a module row is refused before and written after, and a second run changes nothing; the
  downgrade then keeps the module rows and refuses a new one.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd290_w1_module_owner_20261203", "prd289_w2_agent_asks_20261203"
MIGRATION = VERSIONS / f"{REVISION}.py"
RULES = (("agents", "ck_agents_owner_type"), ("workflow_recipes", "ck_recipes_owner_type"))
NARROW = "CHECK (owner_type IN ('workspace', 'marketplace'))"
SET_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
BEGIN_AUTOCOMMIT, END_AUTOCOMMIT = "<autocommit begins>", "<autocommit ends>"
BASELINE_CREATES = re.compile(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)
BASELINE_DROPS = re.compile(
    r"op\.drop_table\(\s*['\"]([A-Za-z_]\w*)['\"]|DROP TABLE\s+(?:IF EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    module = _module()
    statements: list = []

    @contextmanager
    def _autocommit():
        statements.append(BEGIN_AUTOCOMMIT)
        yield
        statements.append(END_AUTOCOMMIT)

    module.op = SimpleNamespace(execute=statements.append,
                                get_context=lambda: SimpleNamespace(autocommit_block=_autocommit))
    getattr(module, step)()
    return statements


def _sql(statements: list) -> list:
    return [s for s in statements if s not in (BEGIN_AUTOCOMMIT, END_AUTOCOMMIT)]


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


def test_the_revision_chains_onto_its_parent_and_sits_under_the_one_head():
    revisions = _revisions()
    assert revisions[REVISION] == PARENT
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    (head,) = heads
    assert head == REVISION or REVISION in _ancestors(revisions, head)
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert f'EXPECTED_HEAD = "{head}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_bounds_its_wait_swaps_each_rule_only_when_narrower_then_validates_outside():
    statements = _statements("upgrade")
    begin = statements.index(BEGIN_AUTOCOMMIT)
    first, *swaps, last = statements[:begin]
    assert (first, last) == (SET_LOCK_TIMEOUT, DEFAULT_LOCK_TIMEOUT)
    assert len(swaps) == len(RULES)
    for swap, (table, name) in zip(swaps, RULES):
        assert f"conrelid = to_regclass('{table}') AND conname = '{name}'" in swap
        assert "strpos(pg_get_constraintdef(oid), '''module''') = 0" in swap
        assert f"ADD CONSTRAINT {name} CHECK (owner_type IN ('workspace', 'marketplace', 'module')) NOT VALID" in swap
        assert "VALIDATE" not in swap
    validates = statements[begin + 1:statements.index(END_AUTOCOMMIT)]
    assert [f"VALIDATE CONSTRAINT {name}" in v and "NOT convalidated" in v
            for v, (_table, name) in zip(validates, RULES)] == [True, True]
    for statement in _sql(statements):
        assert not re.search(r"\b(UPDATE \w+ SET|DELETE FROM|INSERT INTO|DROP COLUMN)\b", statement), statement


def test_the_downgrade_stays_in_its_transaction_deletes_no_row_and_puts_each_rule_back_not_valid():
    statements = _statements("downgrade")
    assert BEGIN_AUTOCOMMIT not in statements
    first, *swaps, last = statements
    assert (first, last) == (SET_LOCK_TIMEOUT, DEFAULT_LOCK_TIMEOUT)
    assert len(swaps) == len(RULES)
    for swap, (table, name) in zip(swaps, RULES):
        assert f"conrelid = to_regclass('{table}') AND conname = '{name}'" in swap
        assert f"ADD CONSTRAINT {name} {NARROW} NOT VALID" in swap
    for statement in statements:
        assert not re.search(r"\b(UPDATE \w+ SET|DELETE FROM|INSERT INTO|DROP COLUMN)\b", statement), statement
    assert "DELETE FROM" not in MIGRATION.read_text(encoding="utf-8")


def test_the_file_names_no_table_created_or_dropped_and_no_bind_parameter():
    source = MIGRATION.read_text(encoding="utf-8")
    assert BASELINE_CREATES.findall(source) == [] and BASELINE_DROPS.findall(source) == []
    for statement in _sql(_statements("upgrade")) + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


def test_the_owner_the_rule_widens_to_is_the_one_module_rows_are_written_with():
    from services.marketplace_bundles.resolve import MODULE_OWNER

    assert _module().MODULE == MODULE_OWNER


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def conn(test_engine):
    connection = test_engine.connect()
    transaction = connection.begin()
    yield connection
    transaction.rollback()
    connection.close()


def _run(conn, step: str) -> None:
    for statement in _sql(_statements(step)):
        conn.execute(text(statement))


def _rules(conn) -> dict:
    rows = conn.execute(text(
        "SELECT conname, oid, convalidated, pg_get_constraintdef(oid) FROM pg_constraint "
        "WHERE conname IN ('ck_agents_owner_type', 'ck_recipes_owner_type')")).all()
    return {row[0]: tuple(row[1:]) for row in rows}


def _write_module_rows(conn) -> None:
    tag = uuid.uuid4().hex[:12]
    conn.execute(text("INSERT INTO agents (name, agent_type, owner_type, owner_id) "
                      "VALUES (:n, 'custom', 'module', 'acme.crew')"), {"n": f"prd290-{tag}"})
    conn.execute(text("INSERT INTO workflow_recipes (template_id, name, description, owner_type, owner_id, "
                      "template_definition, created_at, updated_at, created_by) VALUES "
                      "(:t, 'Watch', 'Watch', 'module', 'acme.crew', '{}', now(), now(), 'Acme')"),
                 {"t": f"m-acme.crew-{tag}"})


def _as_create_all_built(conn) -> None:
    """The models declare neither rule: a database create_all built has none."""
    for table, name in RULES:
        conn.execute(text(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {name}"))


def test_over_create_all_there_is_no_rule_and_the_upgrade_twice_adds_none(conn):
    _as_create_all_built(conn)
    assert _rules(conn) == {}
    _run(conn, "upgrade")
    _run(conn, "upgrade")
    assert _rules(conn) == {}
    _write_module_rows(conn)


def test_with_the_old_rules_a_module_row_is_refused_before_and_written_after(conn):
    _as_create_all_built(conn)
    for table, name in RULES:
        conn.execute(text(f"ALTER TABLE {table} ADD CONSTRAINT {name} {NARROW}"))
    savepoint = conn.begin_nested()
    with pytest.raises(IntegrityError):
        _write_module_rows(conn)
    savepoint.rollback()

    _run(conn, "upgrade")
    widened = _rules(conn)
    assert set(widened) == {name for _table, name in RULES}
    assert all(validated and "'module'" in definition for _oid, validated, definition in widened.values())
    _write_module_rows(conn)

    _run(conn, "upgrade")
    assert _rules(conn) == widened  # the same rules, by oid: the swap did not run again


def test_the_downgrade_keeps_the_module_rows_and_refuses_a_new_one(conn):
    _as_create_all_built(conn)
    for table, name in RULES:
        conn.execute(text(f"ALTER TABLE {table} ADD CONSTRAINT {name} {NARROW}"))
    _run(conn, "upgrade")
    _write_module_rows(conn)
    counted = text("SELECT (SELECT count(*) FROM agents WHERE owner_type = 'module'), "
                   "(SELECT count(*) FROM workflow_recipes WHERE owner_type = 'module')")
    before = tuple(conn.execute(counted).one())

    _run(conn, "downgrade")
    assert tuple(conn.execute(counted).one()) == before and before >= (1, 1)
    narrowed = _rules(conn)
    assert set(narrowed) == {name for _table, name in RULES}
    assert all(not validated and "'module'" not in definition for _oid, validated, definition in narrowed.values())
    savepoint = conn.begin_nested()
    with pytest.raises(IntegrityError):
        _write_module_rows(conn)
    savepoint.rollback()
