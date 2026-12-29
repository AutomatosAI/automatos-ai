"""PRD-277 Wave 2 (US-201, US-203): prd277_w2_identities_20261120, the wave's one migration.

* The revision chains onto ``merge_heads_20261117``, and Wave 3's revision chains onto it.
* Its upgrade bounds its lock waits with ``SET LOCAL lock_timeout``, adds the nullable
  ``users.system_role`` with its CHECK first (the strongest lock on ``users`` is the first one
  taken), then creates ``user_identities`` and its two indexes, each only when missing and the
  CHECK ``NOT VALID`` (no scan of ``users``), writing no row, and puts back the lock_timeout it
  found; its downgrade drops exactly those.
* The model (``core.models.user_identities``) and the DDL declare the same names, sizes and CHECK,
  and the stored roles are the policy plane's three install-wide roles.
* On Postgres, in a new empty schema inside a rolled-back transaction: the upgrade over tables
  ``create_all`` built changes nothing, twice (its CHECK stays validated, so it was not added
  again); the migration builds what ``create_all`` builds, its CHECK added ``NOT VALID``;
  the upgrade leaves the transaction's lock_timeout as it found it; the downgrade keeps every
  person; an unknown role and a second link for one pair are refused.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from sqlalchemy.exc import IntegrityError

import core.models  # noqa: F401  (registers every table on Base)
from core.database.base import Base
from core.models.core import User
from core.models.user_identities import (
    IDENTITY_PAIR_INDEX,
    IDENTITY_USER_INDEX,
    ISSUER_MAX,
    SUBJECT_MAX,
    SYSTEM_ROLE_CHECK,
    SYSTEM_ROLE_CHECK_NAME,
    SYSTEM_ROLE_MAX,
    SYSTEM_ROLES,
    UserIdentity,
)
from modules.policy.roles import ADMIN, SUPER_ADMIN, USER

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd277_w2_identities_20261120", "merge_heads_20261117"
WAVE_3 = "prd277_w3_sessions_20261120"
HEAD = "prd324_w3_stage2_drop_legacy_alerts_unique_20261229"  # PRD-321 Wave 3: release provenance & incident links, on PRD-321 Wave 2: rootless container builds & merge opt-in, on PRD-321 Wave 1B: PDLC approvals & GitHub links, on PRD-321 Wave 1A: PDLC apps and run-owned sandboxes, on indexes for frequent reads, on PRD-320 Wave 4: what starts a workflow by itself, on Wave 3: approvals, on Wave 2: drafts of workflows, on PRD-320 Wave 1: workflows, on PRD-317: what a prompt version aims at, on PRD-300: who made each server key, on PRD-300: the servers each telemetry datasource credential is sent to, on PRD-274: the spend cap, on PRD-303 US-C1: a product's end users in rooms, on the GDPR erasure audit change (audit_logs.workspace_id nullable), on PRD-301 US-104: a workspace's Studio look and its locks on theme_workspace_settings, on PRD-273 Wave 2: workspace_import_sources idempotency map, on PRD-300 W2 US-220: converts a module's stored page versions from automatos-page/v1 to A2UI 1.0 messages, on PRD-300 W2 US-201: adds dashboard_feed_values.tried_at, when a tool feed last ran, on agent slugs unique per workspace on every database, on PRD-300 Wave 1: the tables of dashboards and of their stored feed values, on PRD-294 Wave 3: a HARNESS change can name the stored prompt it targets, on PRD-294: the tables of prompt test cases and test runs, on one live version per stored prompt, and the table of prompt changes, on PRD-293 Wave 2, US-210: a model key and a channel credential record when and by whom they were set, on PRD-293 Wave 2, US-111: reranking has one switch and the Cohere key moves to the install's key store, on PRD-293 Wave 2, US-202: the two request limits get their new names and their defaults, and a spend limit somebody chose is marked as set here, on PRD-293 Wave 2, US-205 and US-117: the six seeded top P and penalty rows are deleted by category and key (bound parameters), on Auto's thinking level is Off in every workspace that never chose one, on PRD-293's spend limit, on who set a setting, on PRD-293 Wave 1's dead settings, on PRD-294 Wave 1's scoring drop, on PRD-291 Wave 3's agent columns, on PRD-290 Wave 1's module owner, on PRD-289 Wave 2's agent asks, on PRD-289 Wave 4's room mute, on PRD-288 Wave 3's, on PRD-287 Wave 4's key-check column, on the messages chat index, on PRD-289 Wave 1's, on PRD-287 Wave 2's
MIGRATION = VERSIONS / f"{REVISION}.py"
TABLE = "user_identities"
COLUMNS = ("id", "user_id", "issuer", "subject", "created_at", "updated_at")
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO)\b")


def _constants() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


def _load():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    module = _load()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    getattr(module, step)()
    return statements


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


def _parents(down) -> list:
    return list(down) if isinstance(down, (list, tuple)) else [down] if down else []


def test_the_revision_chains_onto_the_merge_and_wave_3_chains_onto_it():
    constants = _constants()
    assert (constants["revision"], constants["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    # PRD-277 Wave 3 chained prd277_w3_sessions_20261120 onto this revision, and Wave 4 chained
    # prd277_w4_oidc_sign_ins_20261120 onto Wave 3's and prd277_w4b_step_up_20261120 onto that, and
    # Wave 6 part 2 prd277_w6b_phone_sign_in_20261121 onto that, and PRD-286 Wave 2
    # prd286_w2_added_to_disconnected_20261201 onto that, and PRD-285 Wave 4
    # prd285_w4_models_per_workspace_20261202 onto that, and PRD-287 Wave 1
    # prd287_w1_key_state_and_facts_20261202 onto that, and PRD-288 Wave 1 prd288_w1_module_host_20261202
    # onto that, and PRD-287 Wave 2 prd287_w2_suggested_model_20261202 onto that, and PRD-289 Wave 1
    # prd289_w1_rooms_20261202 onto that, and messages_chat_created_index_20261203 onto that, and
    # prd287_w4_key_tried_at_20261203 onto that, and prd288_w3_records_and_pages_20261203 onto that, prd289_w4_room_mute_20261203 onto that, prd289_w2_agent_asks_20261203 onto that, prd290_w1_module_owner_20261203 onto that, prd291_w3_agents_unmapped_columns_20261203 onto that, prd294_w1_scoring_removed_20261205 onto that, prd293_w1_dead_settings_20261205 onto that, prd293_w1_setting_set_by_20261205 onto that, prd293_w1_spend_limit_20261205 onto that, so the one head
    # is PRD-293 Wave 1's and the head pins name it.
    assert [rev for rev, down in revisions.items() if REVISION in _parents(down)] == [WAVE_3]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert heads == {HEAD}
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain


def test_the_upgrade_bounds_its_lock_waits_takes_users_first_and_writes_no_row():
    constants = _constants()
    module = _load()
    upgrade = _statements("upgrade")
    assert upgrade == [
        *module._BOUND_LOCK_WAIT, constants["_SYSTEM_ROLE"], constants["_TABLE"], *constants["_INDEXES"],
        module._RESTORE_LOCK_WAIT,
    ]
    saved, lock_timeout = module._BOUND_LOCK_WAIT
    assert saved == f"SELECT set_config('{module._SAVED_LOCK_TIMEOUT}', current_setting('lock_timeout'), true);"
    assert lock_timeout == f"SET LOCAL lock_timeout = '{constants['_LOCK_TIMEOUT']}';"
    assert re.fullmatch(r"[1-9]s", constants["_LOCK_TIMEOUT"]), "a few seconds, no more"
    assert module._RESTORE_LOCK_WAIT == (
        f"SELECT set_config('lock_timeout', current_setting('{module._SAVED_LOCK_TIMEOUT}'), true);"
    )
    users_first = upgrade.index(constants["_SYSTEM_ROLE"])
    assert users_first < upgrade.index(constants["_TABLE"]), "users' ACCESS EXCLUSIVE before the key's lock"
    assert upgrade.index(lock_timeout) < users_first
    assert upgrade[users_first + 1].strip().startswith(f"CREATE TABLE IF NOT EXISTS {TABLE} (")
    assert constants["_INDEXES"] == (
        f"CREATE UNIQUE INDEX IF NOT EXISTS {IDENTITY_PAIR_INDEX} ON {TABLE} (issuer, subject);",
        f"CREATE INDEX IF NOT EXISTS {IDENTITY_USER_INDEX} ON {TABLE} (user_id);",
    )
    assert f"ALTER TABLE users ADD COLUMN system_role VARCHAR({SYSTEM_ROLE_MAX});" in constants["_SYSTEM_ROLE"]
    assert not any(ROW_WRITES.search(statement) for statement in upgrade)
    assert _statements("downgrade") == [
        f"DROP TABLE IF EXISTS {TABLE};", "ALTER TABLE users DROP COLUMN IF EXISTS system_role;",
    ]


def test_the_model_and_the_ddl_declare_the_same_names():
    table = UserIdentity.__table__
    assert tuple(table.columns.keys()) == COLUMNS
    assert Base.metadata.tables[TABLE] is table
    ddl = _constants()["_TABLE"]
    lines = [line.strip().rstrip(",") for line in ddl.strip().splitlines()[1:-1]]
    assert tuple(line.split(" ", 1)[0] for line in lines) == COLUMNS
    for line in lines:
        name = line.split(" ", 1)[0]
        assert ("NOT NULL" in line or "PRIMARY KEY" in line) == (not table.c[name].nullable), name
    assert f"issuer VARCHAR({ISSUER_MAX}) NOT NULL" in lines and table.c.issuer.type.length == ISSUER_MAX
    assert f"subject VARCHAR({SUBJECT_MAX}) NOT NULL" in lines and table.c.subject.type.length == SUBJECT_MAX
    assert "user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE" in lines
    (fk,) = table.c.user_id.foreign_keys
    assert fk.target_fullname == "users.id" and fk.ondelete == "CASCADE"
    indexes = {index.name: (index.unique, tuple(index.columns.keys())) for index in table.indexes}
    assert indexes == {IDENTITY_PAIR_INDEX: (True, ("issuer", "subject")), IDENTITY_USER_INDEX: (False, ("user_id",))}


def test_users_system_role_is_nullable_and_checked_to_the_three_install_wide_roles():
    column = User.__table__.c.system_role
    assert column.nullable and column.type.length == SYSTEM_ROLE_MAX and column.server_default is None
    checks = {c.name: str(c.sqltext) for c in User.__table__.constraints if isinstance(c, sa.CheckConstraint)}
    assert checks == {SYSTEM_ROLE_CHECK_NAME: SYSTEM_ROLE_CHECK}
    assert SYSTEM_ROLES == (SUPER_ADMIN, ADMIN, USER)
    assert SYSTEM_ROLE_CHECK == "system_role IS NULL OR system_role IN ('super_admin', 'admin', 'user')"
    block = _constants()["_SYSTEM_ROLE"]
    assert f"ADD CONSTRAINT {SYSTEM_ROLE_CHECK_NAME} CHECK ({SYSTEM_ROLE_CHECK}) NOT VALID;" in block
    assert "DROP CONSTRAINT" not in block, "an existing CHECK is kept, never dropped and validated again"
    assert "attname = 'system_role' AND NOT attisdropped" in block
    assert f"conrelid = 'users'::regclass AND conname = '{SYSTEM_ROLE_CHECK_NAME}'" in block


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture(scope="module")
def engine():
    from core.database.database import get_database_url

    eng = sa.create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def pg(engine):
    """A connection in a new empty schema, inside a transaction that is always rolled back."""
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            conn.execute(sa.text("SET LOCAL lock_timeout = '5s'"))
            name = f"prd277_w2_{uuid.uuid4().hex[:12]}"
            conn.execute(sa.text(f"CREATE SCHEMA {name}"))
            conn.execute(sa.text(f"SET LOCAL search_path TO {name}"))
            yield conn
        finally:
            trans.rollback()


def _run(conn, step: str = "upgrade") -> None:
    with Operations.context(MigrationContext.configure(conn)):
        getattr(_load(), step)()


def _create_all(conn) -> None:
    Base.metadata.create_all(conn, tables=[User.__table__, UserIdentity.__table__], checkfirst=False)


_SNAPSHOT = (
    "SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default "
    "FROM information_schema.columns WHERE table_schema = current_schema() AND table_name IN ('users', :t)",
    "SELECT tablename, indexname, regexp_replace(indexdef, ' ON [a-z0-9_]+\\.', ' ON ') FROM pg_indexes "
    "WHERE schemaname = current_schema() AND tablename IN ('users', :t)",
    "SELECT cls.relname, con.conname, pg_get_constraintdef(con.oid) FROM pg_constraint con "
    "JOIN pg_class cls ON cls.oid = con.conrelid JOIN pg_namespace ns ON ns.oid = cls.relnamespace "
    "WHERE ns.nspname = current_schema() AND cls.relname IN ('users', :t)",
)


def _schema(conn) -> list:
    return [sorted(tuple(str(value) for value in row) for row in conn.execute(sa.text(sql), {"t": TABLE}))
            for sql in _SNAPSHOT]


def _has(conn, table: str, column: str = None) -> bool:
    sql = "SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = :t"
    params = {"t": table}
    if column:
        sql += " AND column_name = :c"
        params["c"] = column
    return conn.execute(sa.text(sql), params).first() is not None


def _check_validated(conn) -> bool:
    return conn.execute(sa.text(
        "SELECT con.convalidated FROM pg_constraint con JOIN pg_class cls ON cls.oid = con.conrelid "
        "JOIN pg_namespace ns ON ns.oid = cls.relnamespace "
        "WHERE ns.nspname = current_schema() AND cls.relname = 'users' AND con.conname = :n"),
        {"n": SYSTEM_ROLE_CHECK_NAME},
    ).scalar_one()


def _as_validated(schema: list) -> list:
    """The snapshot with the CHECK's ``NOT VALID`` marker taken off, to compare everything else."""
    columns, indexes, constraints = schema
    return [columns, indexes, sorted(tuple(v.removesuffix(" NOT VALID") for v in row) for row in constraints)]


def test_over_create_all_the_upgrade_changes_nothing_and_keeps_the_models_check(pg):
    _create_all(pg)
    by_model = _schema(pg)
    assert any(row[1] == "system_role" for row in by_model[0])          # non-vacuous: the model has it
    _run(pg)
    _run(pg)
    assert _schema(pg) == by_model
    assert _check_validated(pg) is True, "the model's CHECK was kept, not dropped and added again"


def test_the_migration_builds_what_create_all_builds_with_its_check_not_valid(pg):
    _create_all(pg)
    by_model = _schema(pg)
    pg.execute(sa.text(f"DROP TABLE {TABLE}"))
    pg.execute(sa.text("ALTER TABLE users DROP COLUMN system_role"))
    _run(pg)
    migrated = _schema(pg)
    assert _check_validated(pg) is False, "added NOT VALID: no scan of the existing rows"
    assert _as_validated(migrated) == by_model
    assert migrated != by_model                                         # only the NOT VALID marker differs
    _run(pg)
    assert _schema(pg) == migrated
    person = _person(pg, "checked")
    with pytest.raises(IntegrityError):
        with pg.begin_nested():
            pg.execute(sa.text("UPDATE users SET system_role = 'owner' WHERE id = :id"), {"id": person})


def test_the_upgrade_puts_back_the_lock_timeout_it_found(pg):
    _create_all(pg)
    pg.execute(sa.text("SET LOCAL lock_timeout = '7s'"))                 # not the migration's own value
    _run(pg)
    assert pg.execute(sa.text("SHOW lock_timeout")).scalar_one() == "7s"


def _person(conn, label: str) -> int:
    email = f"prd277-w2-{label}-{uuid.uuid4().hex[:8]}@example.test"
    return conn.execute(sa.text("INSERT INTO users (username, email, is_active) VALUES (:e, :e, true) RETURNING id"),
                        {"e": email}).scalar_one()


def test_the_downgrade_drops_the_table_and_the_column_and_keeps_every_person(pg):
    _create_all(pg)
    kept = _person(pg, "kept")
    _run(pg, "downgrade")
    assert not _has(pg, TABLE) and not _has(pg, "users", "system_role")
    assert pg.execute(sa.text("SELECT COUNT(*) FROM users WHERE id = :id"), {"id": kept}).scalar_one() == 1
    _run(pg)
    assert _has(pg, TABLE) and _has(pg, "users", "system_role")


def test_an_unknown_role_and_a_second_link_for_one_pair_are_refused(pg):
    _create_all(pg)
    _run(pg)
    first, second = _person(pg, "first"), _person(pg, "second")
    for role in SYSTEM_ROLES:
        pg.execute(sa.text("UPDATE users SET system_role = :r WHERE id = :id"), {"r": role, "id": first})
    with pytest.raises(IntegrityError):
        with pg.begin_nested():
            pg.execute(sa.text("UPDATE users SET system_role = 'owner' WHERE id = :id"), {"id": first})
    link = "INSERT INTO user_identities (user_id, issuer, subject) VALUES (:u, 'https://idp.example.test', :s)"
    pg.execute(sa.text(link), {"u": first, "s": "Sub-1"})
    pg.execute(sa.text(link), {"u": second, "s": "sub-1"})                  # another case is another subject
    with pytest.raises(IntegrityError):
        with pg.begin_nested():
            pg.execute(sa.text(link), {"u": second, "s": "Sub-1"})
