"""PRD-285 Wave 4 (US-402, §5.12): prd285_w4_models_per_workspace_20261202, the story's one migration.

* The revision chains onto ``prd286_w2_added_to_disconnected_20261201``; PRD-287 Wave 1's
  ``prd287_w1_key_state_and_facts_20261202`` chains onto it, PRD-288 Wave 1's ``prd288_w1_module_host_20261202`` onto that, and PRD-287 Wave 2's
  ``prd287_w2_suggested_model_20261202`` onto that, and PRD-289 Wave 1's ``prd289_w1_rooms_20261202``
  onto that, and ``messages_chat_created_index_20261203`` onto that, and ``prd287_w4_key_tried_at_20261203`` onto that,
  and ``prd288_w3_records_and_pages_20261203`` onto that, ``prd289_w4_room_mute_20261203`` onto that, ``prd289_w2_agent_asks_20261203`` onto that, ``prd290_w1_module_owner_20261203`` onto that, ``prd291_w3_agents_unmapped_columns_20261203`` onto that, ``prd294_w1_scoring_removed_20261205`` onto that, ``prd293_w1_dead_settings_20261205`` onto that, the one head both head pins name
  (``test_prd209_alembic_single_head.py``'s ``EXPECTED_HEAD``, ``test_prd236_w1_routes.py``'s chain).
* Its upgrade bounds its wait for the lock (``lock_timeout``, for its transaction only, set back to the
  default as its last statement), takes the lock, refuses in a server-side block while a row on a
  provider other than ``own_server`` carries a workspace, then drops ``uq_llm_models_provider_model`` if
  it exists and adds it back, under the same name, unique on (``serving_provider``, ``model_id``,
  ``workspace_id``) ``NULLS NOT DISTINCT``: what the model declares, so a database ``create_all`` built is
  already there. It writes no row.
* Its downgrade puts the two-column rule back, and refuses with the counts, changing nothing, while two
  rows share a provider and a name: it never deletes or renames a row. Both checks are SQL the database
  runs, never a Python query, so they hold in Alembic's offline (``--sql``) mode too.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s table
  keeps the rule and leaves ``lock_timeout`` at its default; a row of another provider with a workspace
  stops the upgrade and leaves the old rule; the rule allows one name in two workspaces and the install's
  list, and refuses a second install row or a second row in one workspace; the upserts that name the
  constraint still conflict with the install's row; the downgrade refuses while a name is shared, then
  succeeds once it is not.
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
from sqlalchemy.exc import DBAPIError
from sqlalchemy.schema import CreateTable

import core.models  # noqa: F401  (registers every table on Base)
from core.models.core import LLMModel

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd285_w4_models_per_workspace_20261202", "prd286_w2_added_to_disconnected_20261201"
CHILD = "prd287_w1_key_state_and_facts_20261202"  # PRD-287 Wave 1's revision, on this one
HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"  # PRD-321 Wave 3: release provenance & incident links, on PRD-321 Wave 2: rootless container builds & merge opt-in, on PRD-321 Wave 1B: PDLC approvals & GitHub links, on PRD-321 Wave 1A: PDLC apps and run-owned sandboxes, on indexes for frequent reads, on PRD-320 Wave 4: what starts a workflow by itself, on Wave 3: approvals, on Wave 2: drafts of workflows, on PRD-320 Wave 1: workflows, on PRD-317: what a prompt version aims at, on PRD-300: who made each server key, on PRD-300: the servers each telemetry datasource credential is sent to, on PRD-274: the spend cap, on PRD-303 US-C1: a product's end users in rooms, on the GDPR erasure audit change (audit_logs.workspace_id nullable), on PRD-301 US-104: a workspace's Studio look and its locks on theme_workspace_settings, on PRD-273 Wave 2: workspace_import_sources idempotency map, on PRD-300 W2 US-220: converts a module's stored page versions from automatos-page/v1 to A2UI 1.0 messages, on PRD-300 W2 US-201: adds dashboard_feed_values.tried_at, when a tool feed last ran, on agent slugs unique per workspace on every database, on PRD-300 Wave 1: the tables of dashboards and of their stored feed values, on PRD-294 Wave 3: a HARNESS change can name the stored prompt it targets, on PRD-294: the tables of prompt test cases and test runs, on one live version per stored prompt, and the table of prompt changes, on PRD-293 Wave 2, US-210: a model key and a channel credential record when and by whom they were set, on PRD-293 Wave 2, US-111: reranking has one switch and the Cohere key moves to the install's key store, on PRD-293 Wave 2, US-202: the two request limits get their new names and their defaults, and a spend limit somebody chose is marked as set here, on PRD-293 Wave 2, US-205 and US-117: the six seeded top P and penalty rows are deleted by category and key (bound parameters), on Auto's thinking level is Off in every workspace that never chose one, on PRD-293's spend limit, on who set a setting, on PRD-293 Wave 1's dead settings, on PRD-294 Wave 1's scoring drop, on PRD-291 Wave 3's agent columns, on PRD-290 Wave 1's module owner, on PRD-289 Wave 2's agent asks, on PRD-289 Wave 4's room mute, on PRD-288 Wave 3's, on PRD-287 Wave 4's key-check column, on the messages chat index, on PRD-289 Wave 1's, on PRD-287 Wave 2's, on PRD-288 Wave 1's, on CHILD
MIGRATION = VERSIONS / f"{REVISION}.py"
RULE = "uq_llm_models_provider_model"
NEW_RULE = "UNIQUE NULLS NOT DISTINCT (serving_provider, model_id, workspace_id)"
OLD_RULE = "UNIQUE (serving_provider, model_id)"
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO|RENAME)\b", re.IGNORECASE)
OWN = "own_server"
SET_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
LOCK = "LOCK TABLE llm_models IN ACCESS EXCLUSIVE MODE;"
STRAY_CHECK = re.compile(r"^DO \$\$.*workspace_id IS NOT NULL AND serving_provider <> 'own_server'.*RAISE EXCEPTION.*END \$\$;$")
SHARED_CHECK = re.compile(r"^DO \$\$.*GROUP BY serving_provider, model_id HAVING count\(\*\) > 1.*RAISE EXCEPTION.*END \$\$;$")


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
    """What ``step`` sends, through an ``op`` with no connection (``get_bind``), as in offline mode."""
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


def test_the_revision_chains_onto_prd286_w2_and_prd287_w1_chains_onto_it():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    # PRD-287 Wave 1 chained prd287_w1_key_state_and_facts_20261202 onto this revision, and PRD-288 Wave 1
    # prd288_w1_module_host_20261202 onto that, and PRD-287 Wave 2 prd287_w2_suggested_model_20261202
    # onto that, and PRD-289 Wave 1 prd289_w1_rooms_20261202 onto that, and
    # messages_chat_created_index_20261203 onto that, and prd287_w4_key_tried_at_20261203 onto that, and
    # prd288_w3_records_and_pages_20261203 onto that, prd289_w4_room_mute_20261203 onto that, prd289_w2_agent_asks_20261203 onto that, prd290_w1_module_owner_20261203 onto that, prd291_w3_agents_unmapped_columns_20261203 onto that, prd294_w1_scoring_removed_20261205 onto that, prd293_w1_dead_settings_20261205 onto that, prd293_w1_setting_set_by_20261205 onto that, prd293_w1_spend_limit_20261205 onto that, so the one head is PRD-293 Wave 1's
    # (tests/test_prd289_w2_migration.py pins it).
    assert [rev for rev, down in revisions.items() if REVISION in _parents(down)] == [CHILD]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert heads == {HEAD}
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{HEAD}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_bounds_its_wait_checks_then_adds_the_rule_per_workspace_writing_no_row():
    statements = _statements("upgrade")
    assert statements[:2] == [SET_TIMEOUT, LOCK]
    assert STRAY_CHECK.match(statements[2])
    assert statements[3:] == [
        f"ALTER TABLE llm_models DROP CONSTRAINT IF EXISTS {RULE};",
        f"ALTER TABLE llm_models ADD CONSTRAINT {RULE} {NEW_RULE};",
        DEFAULT_TIMEOUT,  # last: a later revision in the same transaction is not bound by it
    ]
    assert _module().LOCK_TIMEOUT == "10s"
    assert not [s for s in statements if ROW_WRITES.search(s)]


def test_the_upgrades_refusal_gives_the_count_and_what_to_do():
    check = _statements("upgrade")[2]
    assert "' || stray || ' llm_models row(s) on a provider other than own_server" in check
    assert "Nothing was changed" in check and "Clear the workspace_id of those rows" in check
    assert "run the upgrade again" in check and REVISION in check


def test_the_model_declares_what_the_upgrade_adds():
    ddl = str(CreateTable(LLMModel.__table__).compile(dialect=postgresql.dialect()))
    assert f"CONSTRAINT {RULE} {NEW_RULE}" in ddl


def test_the_downgrade_takes_the_lock_checks_in_the_database_then_puts_the_two_column_rule_back():
    statements = _statements("downgrade")  # no connection asked for: the check is SQL, as offline needs
    assert statements[0] == LOCK
    assert SHARED_CHECK.match(statements[1])
    assert statements[2:] == [
        f"ALTER TABLE llm_models DROP CONSTRAINT IF EXISTS {RULE};",
        f"ALTER TABLE llm_models ADD CONSTRAINT {RULE} {OLD_RULE};",
    ]
    assert not [s for s in statements if ROW_WRITES.search(s)]


def test_the_downgrades_refusal_gives_the_counts_and_what_to_do():
    check = _statements("downgrade")[1]
    assert "' || names || ' model name(s)" in check and "(' || held_by || ' rows in all)" in check
    assert "Remove the extra rows first" in check and "Nothing was changed" in check


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter, and ``%`` is doubled
    for some drivers. The checks' messages carry neither."""
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session, seed_workspace):
    """The table ``create_all`` built, two workspaces; rolled back with ``db_session``."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return SimpleNamespace(db=db_session, first=seed_workspace(), second=seed_workspace(),
                           name=f"prd285-w4-{uuid.uuid4().hex[:10]}")


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def _refused(db, step: str, match: str) -> None:
    """``step`` raises in the database; its savepoint is rolled back, so nothing it did is kept."""
    with pytest.raises(DBAPIError, match=match):
        with db.begin_nested():
            _run(db, step)


def _lock_timeout(db) -> tuple:
    return db.execute(text("SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()


def _rule(db) -> str:
    return db.execute(text("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = :name"),
                      {"name": RULE}).scalar_one()


def _row(db, model_id: str, workspace_id=None, provider: str = OWN) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, workspace_id) VALUES (:p, :p, :m, :m, 32768, 4096, 'active', CAST(:ws AS uuid))"),
        {"p": provider, "m": model_id, "ws": workspace_id})


def _count(db, model_id: str) -> int:
    return db.execute(text("SELECT count(*) FROM llm_models WHERE model_id = :m"), {"m": model_id}).scalar_one()


def _stray(db) -> int:
    return db.execute(text("SELECT count(*) FROM llm_models WHERE workspace_id IS NOT NULL "
                           "AND serving_provider <> :own"), {"own": OWN}).scalar_one()


def _shared_names(db) -> int:
    return db.execute(text("SELECT count(*) FROM (SELECT 1 FROM llm_models GROUP BY serving_provider, model_id "
                           "HAVING count(*) > 1) AS shared")).scalar_one()


def test_over_create_all_the_upgrade_twice_keeps_the_rule_and_every_row(pg):
    rows = pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one()
    assert _rule(pg.db) == NEW_RULE

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    assert _rule(pg.db) == NEW_RULE
    assert pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one() == rows


def test_after_the_upgrade_lock_timeout_is_back_to_its_default(pg):
    assert _lock_timeout(pg.db)[0] == "5000"  # the fixture's own bound, in milliseconds

    _run(pg.db, "upgrade")

    setting, default = _lock_timeout(pg.db)
    assert setting == default


def test_a_row_of_another_provider_with_a_workspace_stops_the_upgrade_and_keeps_the_old_rule(pg):
    assert _shared_names(pg.db) == 0, "the test database already holds a name on two rows of one provider"
    assert _stray(pg.db) == 0, "the test database already holds a row of another provider with a workspace"
    pg.db.execute(text(f"ALTER TABLE llm_models DROP CONSTRAINT {RULE}"))  # the database before Wave 4
    pg.db.execute(text(f"ALTER TABLE llm_models ADD CONSTRAINT {RULE} {OLD_RULE}"))
    _row(pg.db, pg.name, pg.first, provider="openai")

    _refused(pg.db, "upgrade", r"1 llm_models row\(s\) on a provider other than own_server carry a workspace")

    assert _rule(pg.db) == OLD_RULE  # nothing changed
    assert str(pg.db.execute(text("SELECT workspace_id FROM llm_models WHERE model_id = :m"),
                             {"m": pg.name}).scalar_one()) == str(pg.first)
    pg.db.execute(text("UPDATE llm_models SET workspace_id = NULL WHERE model_id = :m"), {"m": pg.name})
    _run(pg.db, "upgrade")  # what the message says to do, then again
    assert _rule(pg.db) == NEW_RULE


def test_one_name_in_two_workspaces_and_the_installs_list_and_no_second_row_in_either(pg):
    from sqlalchemy.exc import IntegrityError

    for workspace_id in (pg.first, pg.second, None):
        _row(pg.db, pg.name, workspace_id)
    assert _count(pg.db, pg.name) == 3

    for workspace_id in (None, pg.first):  # NULLS NOT DISTINCT: a second install row clashes too
        with pytest.raises(IntegrityError, match=RULE):
            with pg.db.begin_nested():
                _row(pg.db, pg.name, workspace_id)
    assert _count(pg.db, pg.name) == 3


def test_the_upserts_that_name_the_constraint_still_conflict_with_the_installs_row(pg):
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    model_id = f"{pg.name}-route"
    seeded = ("INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
              "max_output_tokens) VALUES ('openai', 'openai', :m, :m, 128000, 4096) "
              f"ON CONFLICT ON CONSTRAINT {RULE} DO NOTHING")
    pg.db.execute(text(seeded), {"m": model_id})
    pg.db.execute(text(seeded), {"m": model_id})  # core/seeds/seed_models.py's shape
    synced = {"provider": "openai", "serving_provider": "openai", "model_id": model_id, "context_window": 1,
              "max_output_tokens": 1}
    for name in ("first sync", "second sync"):  # core/services/provider_catalog_sync.py's shape
        pg.db.execute(pg_insert(LLMModel.__table__).values(**synced, display_name=name)
                      .on_conflict_do_update(constraint=RULE, set_={"display_name": name}))

    assert _count(pg.db, model_id) == 1
    assert pg.db.execute(text("SELECT display_name FROM llm_models WHERE model_id = :m"),
                         {"m": model_id}).scalar_one() == "second sync"


def test_the_downgrade_refuses_while_a_name_is_shared_then_puts_the_rule_back(pg):
    assert _shared_names(pg.db) == 0, "the test database already holds a name on two rows of one provider"
    _row(pg.db, pg.name, pg.first)
    _row(pg.db, pg.name, None)

    _refused(pg.db, "downgrade", r"1 model name\(s\) are each held by more than one llm_models row.*\(2 rows in all\)")
    assert _rule(pg.db) == NEW_RULE and _count(pg.db, pg.name) == 2  # nothing changed, nothing deleted

    pg.db.execute(text("DELETE FROM llm_models WHERE model_id = :m AND workspace_id IS NOT NULL"), {"m": pg.name})
    _run(pg.db, "downgrade")
    assert _rule(pg.db) == OLD_RULE
    _run(pg.db, "upgrade")
    assert _rule(pg.db) == NEW_RULE
