"""PRD-287 Wave 2 (US-205, R12): prd287_w2_suggested_model_20261202, the suggested model's migration.

* The revision chains onto ``prd288_w1_module_host_20261202`` (PRD-288 Wave 1's); PRD-289 Wave 1's
  ``prd289_w1_rooms_20261202`` chains onto it, and ``messages_chat_created_index_20261203`` onto that, and ``prd287_w4_key_tried_at_20261203`` onto that,
  and ``prd288_w3_records_and_pages_20261203`` onto that, ``prd289_w4_room_mute_20261203`` onto that, ``prd289_w2_agent_asks_20261203`` onto that, ``prd290_w1_module_owner_20261203`` onto that, ``prd291_w3_agents_unmapped_columns_20261203`` onto that, ``prd294_w1_scoring_removed_20261205`` onto that, ``prd293_w1_dead_settings_20261205`` onto that is the one
  head both head pins name
  (``test_prd209_alembic_single_head.py``'s ``EXPECTED_HEAD``, ``test_prd236_w1_routes.py``'s chain).
* ``llm_models`` gains ``is_suggested`` (not null, false by default) with ``ADD COLUMN IF NOT EXISTS`` and
  the partial unique index ``uq_llm_models_one_suggested_per_provider`` on ``serving_provider`` over the
  marked rows with ``CREATE UNIQUE INDEX IF NOT EXISTS``: what the model declares, so a database
  ``create_all`` built is already there. ``is_default`` is not touched, and no row is written.
* The upgrade bounds its wait for a lock and sets it back to the default as its last statement. The
  downgrade drops only the index and the column, with ``IF EXISTS``.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s table,
  the index refusing a second suggested model of one provider and allowing one for each provider, and the
  downgrade then the upgrade again.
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
from sqlalchemy.schema import CreateIndex, CreateTable

import core.models  # noqa: F401  (registers every table on Base)
from core.models.core import LLMModel

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd287_w2_suggested_model_20261202", "prd288_w1_module_host_20261202"
CHILD = "prd289_w1_rooms_20261202"  # PRD-289 Wave 1's revision, on this one
HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"  # PRD-321 Wave 3: release provenance & incident links, on PRD-321 Wave 2: rootless container builds & merge opt-in, on PRD-321 Wave 1B: PDLC approvals & GitHub links, on PRD-321 Wave 1A: PDLC apps and run-owned sandboxes, on indexes for frequent reads, on PRD-320 Wave 4: what starts a workflow by itself, on Wave 3: approvals, on Wave 2: drafts of workflows, on PRD-320 Wave 1: workflows, on PRD-317: what a prompt version aims at, on PRD-300: who made each server key, on PRD-300: the servers each telemetry datasource credential is sent to, on PRD-274: the spend cap, on PRD-303 US-C1: a product's end users in rooms, on the GDPR erasure audit change (audit_logs.workspace_id nullable), on PRD-301 US-104: a workspace's Studio look and its locks on theme_workspace_settings, on PRD-273 Wave 2: workspace_import_sources idempotency map, on PRD-300 W2 US-220: converts a module's stored page versions from automatos-page/v1 to A2UI 1.0 messages, on PRD-300 W2 US-201: adds dashboard_feed_values.tried_at, when a tool feed last ran, on agent slugs unique per workspace on every database, on PRD-300 Wave 1: the tables of dashboards and of their stored feed values, on PRD-294 Wave 3: a HARNESS change can name the stored prompt it targets, on PRD-294: the tables of prompt test cases and test runs, on one live version per stored prompt, and the table of prompt changes, on PRD-293 Wave 2, US-210: a model key and a channel credential record when and by whom they were set, on PRD-293 Wave 2, US-111: reranking has one switch and the Cohere key moves to the install's key store, on PRD-293 Wave 2, US-202: the two request limits get their new names and their defaults, and a spend limit somebody chose is marked as set here, on PRD-293 Wave 2, US-205 and US-117: the six seeded top P and penalty rows are deleted by category and key (bound parameters), on Auto's thinking level is Off in every workspace that never chose one, on PRD-293's spend limit, on who set a setting, on PRD-293 Wave 1's dead settings, on PRD-294 Wave 1's scoring drop, on PRD-291 Wave 3's agent columns, on PRD-290 Wave 1's module owner, on PRD-289 Wave 2's agent asks, on PRD-289 Wave 4's room mute, on PRD-288 Wave 3's, on PRD-287 Wave 4's key-check column, on the messages chat index, on CHILD
MIGRATION = VERSIONS / f"{REVISION}.py"
INDEX = "uq_llm_models_one_suggested_per_provider"
SET_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|DROP TABLE|RENAME|INSERT INTO|UPDATE)\b", re.IGNORECASE)


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    """What ``step`` sends, through an ``op`` with no connection, as in offline mode."""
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


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_prd288_w1_and_prd289_w1_chains_onto_it():
    module = _module()
    assert (module.revision, module.down_revision) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    # PRD-289 Wave 1 chained prd289_w1_rooms_20261202 onto this revision, and
    # messages_chat_created_index_20261203 onto that, and prd287_w4_key_tried_at_20261203 onto that, and
    # prd288_w3_records_and_pages_20261203 onto that, prd289_w4_room_mute_20261203 onto that, prd289_w2_agent_asks_20261203 onto that, prd290_w1_module_owner_20261203 onto that, prd291_w3_agents_unmapped_columns_20261203 onto that, prd294_w1_scoring_removed_20261205 onto that, prd293_w1_dead_settings_20261205 onto that, prd293_w1_setting_set_by_20261205 onto that, prd293_w1_spend_limit_20261205 onto that, so the one head is PRD-293 Wave 1's
    # (tests/test_prd289_w2_migration.py pins it).
    assert [rev for rev, down in revisions.items() if REVISION in _parents(down)] == [CHILD]
    assert heads == {HEAD}
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{HEAD}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_bounds_its_wait_and_adds_the_column_and_the_index_if_missing():
    assert _statements("upgrade") == [
        SET_TIMEOUT,
        "ALTER TABLE llm_models ADD COLUMN IF NOT EXISTS is_suggested BOOLEAN NOT NULL DEFAULT false;",
        f"CREATE UNIQUE INDEX IF NOT EXISTS {INDEX} ON llm_models (serving_provider) WHERE is_suggested;",
        DEFAULT_TIMEOUT,
    ]


def test_the_upgrade_writes_no_row_and_leaves_is_default_alone():
    statements = _statements("upgrade")
    assert not [s for s in statements if ROW_WRITES.search(s)]
    assert not [s for s in statements if "is_default" in s]


def test_the_downgrade_drops_only_the_index_and_the_column_it_added():
    assert _statements("downgrade") == [
        f"DROP INDEX IF EXISTS {INDEX};",
        "ALTER TABLE llm_models DROP COLUMN IF EXISTS is_suggested;",
    ]


def test_the_model_declares_what_the_upgrade_adds():
    ddl = str(CreateTable(LLMModel.__table__).compile(dialect=postgresql.dialect()))
    assert "is_suggested BOOLEAN DEFAULT false NOT NULL" in ddl
    assert "is_default BOOLEAN" in ddl  # kept as it was
    index = next(index for index in LLMModel.__table__.indexes if index.name == INDEX)
    created = " ".join(str(CreateIndex(index).compile(dialect=postgresql.dialect())).split())
    assert created.startswith(f"CREATE UNIQUE INDEX {INDEX} ON llm_models (serving_provider)")
    assert created.endswith("WHERE is_suggested")


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter, ``%`` is doubled."""
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session):
    """The table ``create_all`` built; rolled back with ``db_session``."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return SimpleNamespace(db=db_session, name=f"prd287-w2-{uuid.uuid4().hex[:10]}")


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def _row(db, provider: str, model_id: str, suggested: bool = False) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, is_suggested) VALUES (:p, :p, :m, :m, 1000, 100, 'active', :s)"),
        {"p": provider, "m": model_id, "s": suggested})


def _unmark(db, *providers: str) -> None:
    """Whatever the test database already marks for these providers, unmarked inside the test's transaction."""
    for provider in providers:
        db.execute(text("UPDATE llm_models SET is_suggested = false WHERE serving_provider = :p"), {"p": provider})


def _columns(db) -> set:
    return set(db.execute(text("SELECT column_name FROM information_schema.columns "
                               "WHERE table_schema = 'public' AND table_name = 'llm_models'")).scalars())


def _index(db):
    return db.execute(text("SELECT indexdef FROM pg_indexes WHERE indexname = :n"), {"n": INDEX}).scalar_one_or_none()


def test_over_create_all_the_upgrade_twice_keeps_the_column_the_index_and_every_row(pg):
    rows = pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one()
    assert "is_suggested" in _columns(pg.db) and _index(pg.db) is not None  # create_all built both

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    assert "WHERE is_suggested" in _index(pg.db) and "UNIQUE" in _index(pg.db)
    assert pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one() == rows


def test_a_row_written_without_the_column_is_not_suggested(pg):
    """A writer that does not name the column (the release before this one, while both serve) gets false."""
    pg.db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens) VALUES ('openai', 'openai', :m, :m, 1000, 100)"), {"m": pg.name})
    assert pg.db.execute(text("SELECT is_suggested FROM llm_models WHERE model_id = :m"),
                         {"m": pg.name}).scalar_one() is False


def test_the_index_holds_each_provider_to_one_suggested_model(pg):
    from sqlalchemy.exc import IntegrityError

    _unmark(pg.db, "openai", "openrouter")
    _row(pg.db, "openai", f"{pg.name}-a", suggested=True)
    _row(pg.db, "openai", f"{pg.name}-b")  # not marked: any number of these
    _row(pg.db, "openai", f"{pg.name}-c")
    _row(pg.db, "openrouter", f"{pg.name}-a", suggested=True)  # the same name on another provider: its own

    with pytest.raises(IntegrityError, match=INDEX):
        with pg.db.begin_nested():
            pg.db.execute(text("UPDATE llm_models SET is_suggested = true WHERE model_id = :m"),
                          {"m": f"{pg.name}-b"})

    marked = pg.db.execute(text(
        "SELECT serving_provider, model_id FROM llm_models WHERE is_suggested AND model_id LIKE :n "
        "ORDER BY serving_provider"), {"n": f"{pg.name}-%"}).all()
    assert [tuple(row) for row in marked] == [("openai", f"{pg.name}-a"), ("openrouter", f"{pg.name}-a")]


def test_after_the_upgrade_lock_timeout_is_back_to_its_default(pg):
    _run(pg.db, "upgrade")
    setting, default = pg.db.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_the_downgrade_drops_the_index_and_the_column_and_the_upgrade_puts_them_back(pg):
    _row(pg.db, "openai", pg.name)
    rows = pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one()

    _run(pg.db, "downgrade")
    assert "is_suggested" not in _columns(pg.db) and _index(pg.db) is None
    assert "is_default" in _columns(pg.db)

    _run(pg.db, "upgrade")
    assert "is_suggested" in _columns(pg.db) and _index(pg.db) is not None
    assert pg.db.execute(text("SELECT is_suggested FROM llm_models WHERE model_id = :m"),
                         {"m": pg.name}).scalar_one() is False
    assert pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one() == rows
