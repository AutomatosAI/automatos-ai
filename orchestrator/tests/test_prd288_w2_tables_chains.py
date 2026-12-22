"""PRD-288 Wave 2 (US-201, §10.5, D30) — a built-in module's chain on Postgres, in the chain environment.

Every test runs on CI's Postgres in one transaction that is always rolled back, in the default schema (where
erasing a workspace looks), so no table of these modules outlives the test: ``tests/test_prd273_w1_table_map.py``
fails on any table it finds that is not classified.

* A chain makes its tables and its own version table at its head; core's ``alembic_version`` rows and core's
  tables and columns are unchanged.
* Run again, it changes nothing.
* From its first revision to its second: the column the second adds arrives, and the version table moves.
* Two modules' chains do not see each other: neither's version table holds the other's revision, and running one
  leaves the other's tables absent.
* A chain whose migration makes a table off its prefix is refused, naming the table and the module.
* Erasure (§10.5): a table a chain made with a ``workspace_id`` column is found by ``_discover_scoped_tables``, as
  core's are; one without the column is not.
"""
from __future__ import annotations

import uuid

import pytest
import sqlalchemy as sa
from alembic import command
from sqlalchemy.orm import Session

from services.module_host.built_in.errors import BuiltInRefused
from services.module_host.built_in.tables import (
    CONNECTION_ATTRIBUTE,
    SCHEMA_ATTRIBUTE,
    TableChain,
    chain_config,
    checked_chain,
    upgrade_chain,
)
from services.workspace_purge import _delete_rows, _discover_scoped_tables
from tests.fixtures.prd288_chains import (
    ALPHA_FIRST,
    ALPHA_ID,
    ALPHA_ITEMS,
    ALPHA_MIGRATIONS,
    ALPHA_SECOND,
    ALPHA_VERSION,
    BETA_FIRST,
    BETA_ID,
    BETA_MIGRATIONS,
    BETA_NOTES,
    BETA_VERSION,
    STRAY_ID,
    STRAY_MIGRATIONS,
    STRAY_TABLE,
    STRAY_VERSION,
    alpha_metadata,
    beta_metadata,
    stray_metadata,
)

MODULE_TABLE_START = "m_prd288__tables_"
CORE_VERSION_TABLE = "alembic_version"
# A row the test puts in core's alembic_version when CI's database (built by create_all) has none.
CORE_STAMP = "prd288_w2_tables_core_stamp"

_HAS_TABLE = sa.text(
    "SELECT 1 FROM information_schema.tables WHERE table_schema = current_schema() AND table_name = :t")
_COLUMNS = sa.text(
    "SELECT column_name FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = :t "
    "ORDER BY column_name")
_CORE_SHAPE = sa.text(
    "SELECT table_name, column_name, data_type, is_nullable FROM information_schema.columns "
    "WHERE table_schema = current_schema()")


def _alpha() -> TableChain:
    return checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)


def _beta() -> TableChain:
    return checked_chain(BETA_ID, beta_metadata(), BETA_MIGRATIONS)


def _stray() -> TableChain:
    return checked_chain(STRAY_ID, stray_metadata(), STRAY_MIGRATIONS)


@pytest.fixture(scope="module")
def engine():
    from core.database.database import get_database_url

    eng = sa.create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def pg(engine):
    """A connection inside a transaction that is always rolled back, in the default schema."""
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            conn.execute(sa.text("SET LOCAL lock_timeout = '5s'"))
            yield conn
        finally:
            trans.rollback()


def _has(conn, table: str) -> bool:
    return conn.execute(_HAS_TABLE, {"t": table}).first() is not None


def _columns(conn, table: str) -> list:
    return [row[0] for row in conn.execute(_COLUMNS, {"t": table})]


def _versions(conn, version_table: str) -> list:
    query = sa.select(sa.column("version_num")).select_from(sa.table(version_table))
    return sorted(row[0] for row in conn.execute(query))


def _core_shape(conn) -> list:
    """Every column of every table that is not one of these modules', as information_schema describes it."""
    rows = conn.execute(_CORE_SHAPE)
    return sorted(tuple(row) for row in rows if not row[0].startswith(MODULE_TABLE_START))


def _core_stamp(conn) -> list:
    """Core's alembic_version rows; on a database with none, the table and one row made inside the transaction."""
    core_version = sa.Table(CORE_VERSION_TABLE, sa.MetaData(), sa.Column("version_num", sa.String(32), primary_key=True))
    core_version.create(conn, checkfirst=True)
    if not _versions(conn, CORE_VERSION_TABLE):
        conn.execute(core_version.insert().values(version_num=CORE_STAMP))
    return _versions(conn, CORE_VERSION_TABLE)


def _module_shape(conn) -> list:
    tables = (ALPHA_ITEMS, ALPHA_VERSION, BETA_NOTES, BETA_VERSION)
    return [(table, _columns(conn, table)) for table in tables]


# --------------------------------------------------------------------------- a chain to its head


def test_a_chain_makes_its_tables_and_its_own_version_table_and_leaves_core_alone(pg):
    stamp = _core_stamp(pg)
    core = _core_shape(pg)
    assert not _has(pg, ALPHA_ITEMS) and not _has(pg, ALPHA_VERSION)
    upgrade_chain(_alpha(), pg)
    assert _has(pg, ALPHA_ITEMS) and _has(pg, ALPHA_VERSION)
    assert _columns(pg, ALPHA_ITEMS) == ["id", "name", "note", "workspace_id"]
    assert _versions(pg, ALPHA_VERSION) == [ALPHA_SECOND]
    assert _core_stamp(pg) == stamp
    assert _core_shape(pg) == core


def test_a_chain_at_its_head_does_nothing(pg):
    upgrade_chain(_alpha(), pg)
    shape, core = _module_shape(pg), _core_shape(pg)
    upgrade_chain(_alpha(), pg)
    upgrade_chain(_alpha(), pg)
    assert _module_shape(pg) == shape
    assert _core_shape(pg) == core
    assert _versions(pg, ALPHA_VERSION) == [ALPHA_SECOND]


def test_a_chain_moves_from_its_first_revision_to_its_second(pg):
    first = chain_config(_alpha())
    first.attributes[CONNECTION_ATTRIBUTE] = pg
    first.attributes[SCHEMA_ATTRIBUTE] = pg.execute(sa.text("SELECT current_schema()")).scalar_one()
    command.upgrade(first, ALPHA_FIRST)
    assert _columns(pg, ALPHA_ITEMS) == ["id", "name", "workspace_id"]
    assert _versions(pg, ALPHA_VERSION) == [ALPHA_FIRST]
    upgrade_chain(_alpha(), pg)
    assert _columns(pg, ALPHA_ITEMS) == ["id", "name", "note", "workspace_id"]
    assert _versions(pg, ALPHA_VERSION) == [ALPHA_SECOND]


def test_two_modules_chains_do_not_see_each_other(pg):
    upgrade_chain(_alpha(), pg)
    assert not _has(pg, BETA_NOTES) and not _has(pg, BETA_VERSION)
    upgrade_chain(_beta(), pg)
    assert _versions(pg, ALPHA_VERSION) == [ALPHA_SECOND]
    assert _versions(pg, BETA_VERSION) == [BETA_FIRST]
    assert _columns(pg, BETA_NOTES) == ["body", "id"]
    upgrade_chain(_alpha(), pg)
    assert _versions(pg, BETA_VERSION) == [BETA_FIRST]


def test_a_chain_that_makes_a_table_off_its_prefix_is_refused(pg):
    with pytest.raises(BuiltInRefused) as refused:
        upgrade_chain(_stray(), pg)
    assert refused.value.code == "tables"
    assert f'Module {STRAY_ID}\'s migrations made the table "public.{STRAY_TABLE}"' in refused.value.message
    assert "which is not named m_prd288__tables_stray__<name> by the rule" in refused.value.message
    assert STRAY_VERSION.startswith("m_prd288__tables_stray__")


# --------------------------------------------------------------------------- erasure (§10.5)


def test_a_chains_workspace_table_is_found_and_emptied_when_a_workspace_is_erased(pg):
    upgrade_chain(_alpha(), pg)
    upgrade_chain(_beta(), pg)
    erased, kept = uuid.uuid4(), uuid.uuid4()
    items = sa.Table(ALPHA_ITEMS, sa.MetaData(), autoload_with=pg)
    pg.execute(items.insert(), [{"workspace_id": erased, "name": "goes"}, {"workspace_id": kept, "name": "stays"}])
    session = Session(bind=pg)
    try:
        found = _discover_scoped_tables(session)
        counts = _delete_rows(session, erased, only_tables=frozenset({ALPHA_ITEMS}), pre_cascade=False)
    finally:
        session.close()
    assert ALPHA_ITEMS in found
    assert BETA_NOTES not in found and ALPHA_VERSION not in found
    assert counts == {ALPHA_ITEMS: 1}
    assert [row.workspace_id for row in pg.execute(sa.select(items.c.workspace_id))] == [kept]
