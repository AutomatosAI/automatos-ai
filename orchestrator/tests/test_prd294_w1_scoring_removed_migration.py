"""prd294_w1_scoring_removed_20261205: the removed prompt scoring's table and two columns go (PRD-294 US-101).

* The revision chains onto ``prd291_w3_agents_unmapped_columns_20261203`` and sits under the one head: it is
  the head, or an ancestor of it (another revision may chain onto it later; then only the head pins move).
  Both head pins name it.
* The upgrade, between a bounded wait for a lock (``SET LOCAL lock_timeout``) and its reset, drops the runs
  table and the two columns, each ``IF EXISTS``. It reads and writes no row. The downgrade gives the three
  back, empty, each ``IF NOT EXISTS``; its statements sit below ``def downgrade``.
* ``scripts/generate_schema_baseline.py`` reads the upgrade part of the file for the tables it drops (it
  finds the runs table, and only it) and the whole file for the tables it makes (it finds none).
* On Postgres, inside a transaction rolled back at the end: over the schema ``create_all`` built (none of
  the three), the upgrade twice changes nothing; on a database that has them (the downgrade adds them, and a
  prompt holds a run and scores), the upgrade removes all three and keeps the prompt and its version, and a
  second run changes nothing.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import text

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd294_w1_scoring_removed_20261205", "prd291_w3_agents_unmapped_columns_20261203"
MIGRATION = VERSIONS / f"{REVISION}.py"
RUNS = "system_prompt_eval_runs"
SET_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
DROPS = (
    f"DROP TABLE IF EXISTS {RUNS};",
    "ALTER TABLE system_prompts DROP COLUMN IF EXISTS futureagi_eval_enabled;",
    "ALTER TABLE system_prompt_versions DROP COLUMN IF EXISTS eval_scores;",
)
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


def _statements(step: str) -> list:
    """What ``step`` sends through ``op.execute``."""
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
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


def test_the_revision_chains_onto_its_parent_and_sits_under_the_one_head():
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


def test_the_upgrade_bounds_its_wait_and_drops_only_the_three_if_they_exist():
    assert _statements("upgrade") == [SET_LOCK_TIMEOUT, *DROPS, DEFAULT_LOCK_TIMEOUT]
    for statement in _statements("upgrade"):
        assert not re.search(r"\b(UPDATE \w+ SET|DELETE FROM|INSERT INTO|SELECT|CASCADE)\b", statement), statement


def test_the_downgrade_gives_the_three_back_if_absent():
    statements = _statements("downgrade")
    assert statements[0] == SET_LOCK_TIMEOUT and statements[-1] == DEFAULT_LOCK_TIMEOUT
    body = statements[1:-1]
    assert all("IF NOT EXISTS" in statement for statement in body)
    assert body[0].startswith("ALTER TABLE system_prompts ADD COLUMN IF NOT EXISTS futureagi_eval_enabled BOOLEAN")
    assert body[1] == "ALTER TABLE system_prompt_versions ADD COLUMN IF NOT EXISTS eval_scores JSONB;"
    assert body[2].startswith(f"CREATE TABLE IF NOT EXISTS {RUNS} (")
    assert body[3] == f"CREATE INDEX IF NOT EXISTS ix_{RUNS}_prompt_id ON {RUNS} (prompt_id);"


def test_the_schema_baseline_finds_only_the_runs_table_dropped_and_nothing_made():
    source = MIGRATION.read_text(encoding="utf-8")
    above = source.split("def downgrade")[0]
    assert [name or other for name, other in BASELINE_DROPS.findall(above)] == [RUNS]
    assert BASELINE_CREATES.findall(source) == []
    assert "op.create_table" not in source and "op.drop_table" not in source


def test_every_downgrade_statement_sits_below_def_downgrade():
    source = MIGRATION.read_text(encoding="utf-8")
    assert source.count("def downgrade") == 1  # the baseline reader splits the file there
    above = source.split("def downgrade")[0]
    assert "ADD COLUMN" not in above and "CREATE INDEX" not in above and "def upgrade" in above


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter."""
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


# --------------------------------------------------------------------------- Postgres (CI)


def _run(db, step: str) -> None:
    for statement in _statements(step):
        db.execute(text(statement))


def _shape(db) -> dict:
    """The two tables' columns, and whether the runs table exists."""
    rows = db.execute(text(
        "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = current_schema() "
        "AND table_name IN ('system_prompts', 'system_prompt_versions')")).all()
    runs = db.execute(text("SELECT to_regclass('system_prompt_eval_runs') IS NOT NULL")).scalar()
    return {"columns": sorted(tuple(row) for row in rows), "runs": runs}


def _prompt(db) -> str:
    prompt_id = str(uuid.uuid4())
    db.execute(text(
        "INSERT INTO system_prompts (id, slug, display_name, category, is_active, created_at, updated_at) "
        "VALUES (CAST(:i AS uuid), :s, 'Scored', 'general', true, now(), now())"),
        {"i": prompt_id, "s": f"scored-{prompt_id[:8]}"})
    db.execute(text(
        "INSERT INTO system_prompt_versions (id, prompt_id, version_number, content, status, created_at) "
        "VALUES (CAST(:v AS uuid), CAST(:i AS uuid), 1, 'You are helpful.', 'active', now())"),
        {"v": str(uuid.uuid4()), "i": prompt_id})
    return prompt_id


def _kept(db, prompt_id: str) -> tuple:
    return tuple(db.execute(text(
        "SELECT p.slug, v.content FROM system_prompts p JOIN system_prompt_versions v ON v.prompt_id = p.id "
        "WHERE p.id = CAST(:i AS uuid)"), {"i": prompt_id}).one())


def test_over_create_all_there_is_nothing_to_drop_and_the_upgrade_twice_changes_nothing(db_session):
    prompt_id = _prompt(db_session)
    before = _shape(db_session)
    assert before["runs"] is False
    assert not {"futureagi_eval_enabled", "eval_scores"} & {column for _table, column in before["columns"]}

    _run(db_session, "upgrade")
    _run(db_session, "upgrade")

    assert _shape(db_session) == before
    assert _kept(db_session, prompt_id)[1] == "You are helpful."
    setting, default = db_session.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_on_a_database_that_has_them_the_upgrade_removes_them_and_keeps_the_prompt(db_session):
    prompt_id = _prompt(db_session)
    built = _shape(db_session)

    _run(db_session, "downgrade")  # the table and columns as the deleted model declared them
    db_session.execute(text(
        "UPDATE system_prompts SET futureagi_eval_enabled = true WHERE id = CAST(:i AS uuid)"), {"i": prompt_id})
    db_session.execute(text(
        "UPDATE system_prompt_versions SET eval_scores = CAST(:s AS jsonb) WHERE prompt_id = CAST(:i AS uuid)"),
        {"s": '{"is_helpful": 1}', "i": prompt_id})
    db_session.execute(text(
        f"INSERT INTO {RUNS} (id, prompt_id, run_type, status, created_at) "
        "VALUES (CAST(:r AS uuid), CAST(:i AS uuid), 'evaluate', 'completed', now())"),
        {"r": str(uuid.uuid4()), "i": prompt_id})
    assert _shape(db_session)["runs"] is True

    _run(db_session, "upgrade")
    assert _shape(db_session) == built
    assert _kept(db_session, prompt_id)[1] == "You are helpful."
    _run(db_session, "upgrade")
    assert _shape(db_session) == built
