"""PRD-287 Wave 1: prd287_w1_key_state_and_facts_20261202, the lists lane's one migration.

* The revision chains onto ``prd285_w4_models_per_workspace_20261202``; PRD-288 Wave 1's
  ``prd288_w1_module_host_20261202`` chains onto it, PRD-287 Wave 2's ``prd287_w2_suggested_model_20261202``
  onto that, PRD-289 Wave 1's ``prd289_w1_rooms_20261202`` onto that, and
  ``messages_chat_created_index_20261203`` onto that, and ``prd287_w4_key_tried_at_20261203`` onto that,
  and ``prd288_w3_records_and_pages_20261203`` onto that, ``prd289_w4_room_mute_20261203`` onto that, ``prd289_w2_agent_asks_20261203`` onto that, ``prd290_w1_module_owner_20261203`` onto that, ``prd291_w3_agents_unmapped_columns_20261203`` onto that, ``prd294_w1_scoring_removed_20261205`` onto that, ``prd293_w1_dead_settings_20261205`` onto that, the one head both head pins name
  (``test_prd209_alembic_single_head.py``'s ``EXPECTED_HEAD``, ``test_prd236_w1_routes.py``'s chain).
* US-102: ``user_api_keys`` gains ``check_status``, ``checked_at`` and ``check_message`` with
  ``ADD COLUMN IF NOT EXISTS``, what the model declares, so a database ``create_all`` built is already there.
  Existing keys get the state their columns tell: an active key with ``last_used_at`` works (checked
  then); any other key, an inactive one included (its columns cannot tell a refusal from a provider that
  could not be reached), stays ``not_checked`` with no ``checked_at``. The backfill only touches a row
  nobody has given a state, so a second run changes nothing.
* US-104: ``llm_models`` gains ``input_modalities`` (JSONB), ``supports_json_mode`` and
  ``supports_reasoning`` (BOOLEAN), nullable, with ``ADD COLUMN IF NOT EXISTS``; no row is written.
* The upgrade bounds its wait for a lock and sets it back to the default as its last statement. The
  downgrade drops only the columns the revision added, with ``IF EXISTS``.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s
  table, the backfill's states, a state the code wrote is kept, and the downgrade then the upgrade again.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

import core.models  # noqa: F401  (registers every table on Base)
from core.models.core import LLMModel, UserApiKey

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd287_w1_key_state_and_facts_20261202", "prd285_w4_models_per_workspace_20261202"
CHILD = "prd288_w1_module_host_20261202"  # PRD-288 Wave 1's revision, on this one
HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"  # PRD-321 Wave 3: release provenance & incident links, on PRD-321 Wave 2: rootless container builds & merge opt-in, on PRD-321 Wave 1B: PDLC approvals & GitHub links, on PRD-321 Wave 1A: PDLC apps and run-owned sandboxes, on indexes for frequent reads, on PRD-320 Wave 4: what starts a workflow by itself, on Wave 3: approvals, on Wave 2: drafts of workflows, on PRD-320 Wave 1: workflows, on PRD-317: what a prompt version aims at, on PRD-300: who made each server key, on PRD-300: the servers each telemetry datasource credential is sent to, on PRD-274: the spend cap, on PRD-303 US-C1: a product's end users in rooms, on the GDPR erasure audit change (audit_logs.workspace_id nullable), on PRD-301 US-104: a workspace's Studio look and its locks on theme_workspace_settings, on PRD-273 Wave 2: workspace_import_sources idempotency map, on PRD-300 W2 US-220: converts a module's stored page versions from automatos-page/v1 to A2UI 1.0 messages, on PRD-300 W2 US-201: adds dashboard_feed_values.tried_at, when a tool feed last ran, on agent slugs unique per workspace on every database, on PRD-300 Wave 1: the tables of dashboards and of their stored feed values, on PRD-294 Wave 3: a HARNESS change can name the stored prompt it targets, on PRD-294: the tables of prompt test cases and test runs, on one live version per stored prompt, and the table of prompt changes, on PRD-293 Wave 2, US-210: a model key and a channel credential record when and by whom they were set, on PRD-293 Wave 2, US-111: reranking has one switch and the Cohere key moves to the install's key store, on PRD-293 Wave 2, US-202: the two request limits get their new names and their defaults, and a spend limit somebody chose is marked as set here, on PRD-293 Wave 2, US-205 and US-117: the six seeded top P and penalty rows are deleted by category and key (bound parameters), on Auto's thinking level is Off in every workspace that never chose one, on PRD-293's spend limit, on who set a setting, on PRD-293 Wave 1's dead settings, on PRD-294 Wave 1's scoring drop, on PRD-291 Wave 3's agent columns, on PRD-290 Wave 1's module owner, on PRD-289 Wave 2's agent asks, on PRD-289 Wave 4's room mute, on PRD-288 Wave 3's, on PRD-287 Wave 4's key-check column, on the messages chat index, on PRD-289 Wave 1's, on PRD-287 Wave 2's, on CHILD
MIGRATION = VERSIONS / f"{REVISION}.py"
SET_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
KEY_COLUMNS = ("check_status", "checked_at", "check_message")
FACT_COLUMNS = ("input_modalities", "supports_json_mode", "supports_reasoning")
DESTRUCTIVE = re.compile(r"\b(DELETE FROM|TRUNCATE|DROP TABLE|RENAME|INSERT INTO)\b", re.IGNORECASE)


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


def test_the_revision_chains_onto_prd285_w4_and_prd288_w1_chains_onto_it():
    module = _module()
    assert (module.revision, module.down_revision) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    # PRD-288 Wave 1 chained prd288_w1_module_host_20261202 onto this revision, and PRD-287 Wave 2
    # prd287_w2_suggested_model_20261202 onto that, and PRD-289 Wave 1 prd289_w1_rooms_20261202 onto
    # that, and messages_chat_created_index_20261203 onto that, and prd287_w4_key_tried_at_20261203 onto that, and
    # prd288_w3_records_and_pages_20261203 onto that, prd289_w4_room_mute_20261203 onto that, prd289_w2_agent_asks_20261203 onto that, prd290_w1_module_owner_20261203 onto that, prd291_w3_agents_unmapped_columns_20261203 onto that, prd294_w1_scoring_removed_20261205 onto that, prd293_w1_dead_settings_20261205 onto that, prd293_w1_setting_set_by_20261205 onto that, prd293_w1_spend_limit_20261205 onto that, so the one head is PRD-293 Wave 1's
    # (tests/test_prd289_w2_migration.py pins it).
    assert [rev for rev, down in revisions.items() if REVISION in _parents(down)] == [CHILD]
    assert heads == {HEAD}
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{HEAD}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_bounds_its_wait_adds_the_key_columns_if_missing_and_backfills_untouched_rows():
    statements = _statements("upgrade")
    assert statements[0] == SET_TIMEOUT and statements[-1] == DEFAULT_TIMEOUT
    added = [s for s in statements if s.startswith("ALTER TABLE user_api_keys ADD COLUMN IF NOT EXISTS")]
    assert [s.split()[8] for s in added] == list(KEY_COLUMNS)
    backfill = [s for s in statements if s.startswith("UPDATE user_api_keys")]
    assert len(backfill) == 1
    assert all("check_status = 'not_checked' AND checked_at IS NULL" in s for s in backfill)
    assert not [s for s in statements if "'refused'" in s]  # no key is backfilled as refused
    assert not [s for s in statements if DESTRUCTIVE.search(s)]


def test_the_upgrade_adds_the_model_facts_if_missing_and_writes_no_model_row():
    statements = _statements("upgrade")
    assert [s for s in statements if s.startswith("ALTER TABLE llm_models")] == [
        "ALTER TABLE llm_models ADD COLUMN IF NOT EXISTS input_modalities JSONB;",
        "ALTER TABLE llm_models ADD COLUMN IF NOT EXISTS supports_json_mode BOOLEAN;",
        "ALTER TABLE llm_models ADD COLUMN IF NOT EXISTS supports_reasoning BOOLEAN;",
    ]
    assert not [s for s in statements if "llm_models" in s and not s.startswith("ALTER TABLE llm_models ADD")]


def test_the_downgrade_drops_only_the_columns_it_added():
    assert _statements("downgrade") == [
        *(f"ALTER TABLE llm_models DROP COLUMN IF EXISTS {column};" for column in reversed(FACT_COLUMNS)),
        *(f"ALTER TABLE user_api_keys DROP COLUMN IF EXISTS {column};" for column in reversed(KEY_COLUMNS)),
    ]


def test_the_model_declares_what_the_upgrade_adds():
    ddl = str(CreateTable(UserApiKey.__table__).compile(dialect=postgresql.dialect()))
    assert "check_status VARCHAR(20) DEFAULT 'not_checked' NOT NULL" in ddl
    assert "checked_at TIMESTAMP WITHOUT TIME ZONE" in ddl
    assert "check_message VARCHAR(300)" in ddl
    facts = str(CreateTable(LLMModel.__table__).compile(dialect=postgresql.dialect()))
    assert "input_modalities JSONB" in facts
    assert "supports_json_mode BOOLEAN" in facts and "supports_reasoning BOOLEAN" in facts


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter, ``%`` is doubled."""
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session, seed_workspace):
    """The table ``create_all`` built and one workspace; rolled back with ``db_session``."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return SimpleNamespace(db=db_session, workspace=seed_workspace())


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def _key(db, workspace_id, *, active, used=None, created=datetime(2026, 1, 5), state=None) -> int:
    """A key row as an older revision left it (no state), or with ``state`` the code wrote."""
    status, checked_at = state or ("not_checked", None)
    return db.execute(text(
        "INSERT INTO user_api_keys (workspace_id, provider, encrypted_key, is_active, last_used_at, created_at, "
        "check_status, checked_at) VALUES (CAST(:ws AS uuid), 'openai', 'stored', :active, :used, :created, "
        ":status, :checked_at) RETURNING id"),
        {"ws": workspace_id, "active": active, "used": used, "created": created, "status": status,
         "checked_at": checked_at}).scalar_one()


def _state(db, key_id: int) -> tuple:
    return tuple(db.execute(text("SELECT check_status, checked_at, check_message FROM user_api_keys WHERE id = :id"),
                            {"id": key_id}).one())


def _columns(db, table: str = "user_api_keys") -> set:
    return set(db.execute(text("SELECT column_name FROM information_schema.columns "
                               "WHERE table_schema = 'public' AND table_name = :table"), {"table": table}).scalars())


def test_over_create_all_the_upgrade_gives_existing_keys_the_state_their_columns_tell(pg):
    used = datetime(2026, 11, 20, 9, 30)
    works = _key(pg.db, pg.workspace, active=True, used=used)
    inactive = _key(pg.db, pg.workspace, active=False)
    inactive_once_used = _key(pg.db, pg.workspace, active=False, used=used)
    unknown = _key(pg.db, pg.workspace, active=True)

    _run(pg.db, "upgrade")

    assert _state(pg.db, works) == ("works", used, None)
    # Its check did not pass when it was saved, but nothing says the provider refused it: not checked.
    assert _state(pg.db, inactive) == ("not_checked", None, None)
    assert _state(pg.db, inactive_once_used) == ("not_checked", None, None)
    assert _state(pg.db, unknown) == ("not_checked", None, None)


def test_the_upgrade_twice_changes_nothing_and_keeps_a_state_the_code_wrote(pg):
    written = datetime(2026, 12, 2, 8)
    kept = _key(pg.db, pg.workspace, active=False, state=("works", written))
    works = _key(pg.db, pg.workspace, active=True, used=datetime(2026, 11, 1))

    _run(pg.db, "upgrade")
    first = (_state(pg.db, kept), _state(pg.db, works))
    _run(pg.db, "upgrade")

    assert (_state(pg.db, kept), _state(pg.db, works)) == first
    assert _state(pg.db, kept) == ("works", written, None)


def test_after_the_upgrade_lock_timeout_is_back_to_its_default(pg):
    _run(pg.db, "upgrade")
    setting, default = pg.db.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_the_downgrade_drops_the_columns_and_the_upgrade_puts_them_back(pg):
    key_id = _key(pg.db, pg.workspace, active=True, used=datetime(2026, 11, 1))
    models = pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one()

    _run(pg.db, "downgrade")
    assert not set(KEY_COLUMNS) & _columns(pg.db)
    assert not set(FACT_COLUMNS) & _columns(pg.db, "llm_models")
    assert pg.db.execute(text("SELECT is_active FROM user_api_keys WHERE id = :id"), {"id": key_id}).scalar_one()

    _run(pg.db, "upgrade")
    assert set(KEY_COLUMNS) <= _columns(pg.db) and set(FACT_COLUMNS) <= _columns(pg.db, "llm_models")
    assert _state(pg.db, key_id)[0] == "works"
    assert pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one() == models


def test_over_create_all_the_upgrade_keeps_a_models_facts(pg):
    pg.db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, input_modalities, supports_json_mode, supports_reasoning) VALUES "
        "('openai', 'openrouter', 'prd287-facts', 'Facts', 1000, 100, 'active', CAST(:m AS jsonb), TRUE, FALSE)"),
        {"m": '["text", "image"]'})

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    assert tuple(pg.db.execute(text(
        "SELECT input_modalities, supports_json_mode, supports_reasoning FROM llm_models "
        "WHERE model_id = 'prd287-facts'")).one()) == (["text", "image"], True, False)
