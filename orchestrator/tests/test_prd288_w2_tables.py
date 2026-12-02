"""PRD-288 Wave 2 (US-201, §10.5, D30) — a built-in module's own tables: the naming rule and the chain's place.

No database here (``test_prd288_w2_tables_chains.py`` runs the chains on Postgres):

* ``table_prefix`` and ``version_table_of`` are named from the id, hyphens written as underscores, and the version
  table of the longest id the grammar allows fits Postgres's 63 characters.
* ``checked_chain`` refuses, each with a sentence naming what it refused: core's ``Base.metadata``, something that
  is not MetaData, a table off the prefix, a table named like the version table, a table in another schema, a name
  longer than Postgres keeps, a migrations folder that does not exist, and a text that is no module id.
* ``upgrade_chains`` refuses two chains of one module, and a table named with another module's prefix, before it
  connects; with no chain it never connects.
* A chain's Alembic config reads only its own folder (alpha's two revisions, none of core's); core's single-head
  test and ``scripts/alembic_heads.py`` still read only ``alembic/versions``, whose one head is unchanged.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Column, Integer, MetaData, Table

from core.database.base import Base
from scripts.alembic_heads import VERSIONS_DIR, heads, read_graph
from services.module_host.built_in import tables
from services.module_host.built_in.errors import BuiltInRefused
from services.module_host.built_in.tables import (
    POSTGRES_NAME_MAX,
    TableChain,
    chain_config,
    checked_chain,
    table_prefix,
    upgrade_chains,
    version_table_of,
)
from services.module_host.ids import is_module_id
from tests.fixtures.prd288_chains import (
    ALPHA_FIRST,
    ALPHA_ID,
    ALPHA_ITEMS,
    ALPHA_MIGRATIONS,
    ALPHA_SECOND,
    ALPHA_VERSION,
    BETA_FIRST,
    STRAY_TABLE,
    alpha_metadata,
)
from tests.test_prd209_alembic_single_head import EXPECTED_HEAD

ORCH = Path(__file__).resolve().parents[1]
# The longest id the grammar allows: a 20-character namespace and a 30-character slug.
LONGEST_ID = f"{'a' + 'b' * 19}.{'c' + 'd' * 29}"
LONGEST_VERSION_TABLE_LENGTH = len("m_") + 20 + len("_") + 30 + len("_version")


def _one_table(name: str, schema: str | None = None) -> MetaData:
    metadata = MetaData()
    Table(name, metadata, Column("id", Integer, primary_key=True), schema=schema)
    return metadata


def _refusal(module_id: str, metadata, migrations: Path = ALPHA_MIGRATIONS) -> BuiltInRefused:
    with pytest.raises(BuiltInRefused) as refused:
        checked_chain(module_id, metadata, migrations)
    assert refused.value.message and str(refused.value) == refused.value.message
    return refused.value


# --------------------------------------------------------------------------- names


def test_the_prefix_and_the_version_table_are_named_from_the_id():
    assert table_prefix(ALPHA_ID) == "m_prd288_tables_alpha_"
    assert version_table_of(ALPHA_ID) == ALPHA_VERSION == "m_prd288_tables_alpha_version"
    assert table_prefix("acme.incident-desk") == "m_acme_incident_desk_"


def test_the_longest_id_has_a_version_table_postgres_keeps_whole():
    assert is_module_id(LONGEST_ID)
    assert POSTGRES_NAME_MAX == 63
    assert len(version_table_of(LONGEST_ID)) == LONGEST_VERSION_TABLE_LENGTH == 61
    assert len(version_table_of(LONGEST_ID)) <= POSTGRES_NAME_MAX


def test_a_text_that_is_no_module_id_is_refused():
    with pytest.raises(BuiltInRefused) as refused:
        table_prefix("Not An Id")
    assert refused.value.code == "id"
    assert "is not a module id" in refused.value.message


# --------------------------------------------------------------------------- refusals


def test_a_chain_of_the_modules_own_is_taken():
    chain = checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)
    assert chain.module_id == ALPHA_ID
    assert chain.version_table == ALPHA_VERSION
    assert chain.migrations == ALPHA_MIGRATIONS.resolve()
    assert list(chain.metadata.tables) == [ALPHA_ITEMS]
    with pytest.raises(dataclasses.FrozenInstanceError):
        chain.version_table = "alembic_version"  # type: ignore[misc]


def test_cores_metadata_is_refused():
    refused = _refusal(ALPHA_ID, Base.metadata)
    assert refused.code == "tables"
    assert f"Module {ALPHA_ID} puts its tables on core's metadata" in refused.message
    assert "a MetaData of the module's own" in refused.message


def test_something_that_is_not_metadata_is_refused():
    refused = _refusal(ALPHA_ID, {"tables": []})
    assert "not as SQLAlchemy MetaData" in refused.message


OFF_PREFIX = ("items", "m_prd288_tables_beta_items", "m_prd288_tables_alpha_", "m_prd288_tables_alpha_Items",
              "alembic_version")


@pytest.mark.parametrize("name", OFF_PREFIX)
def test_a_table_off_the_prefix_is_refused_by_name(name):
    refused = _refusal(ALPHA_ID, _one_table(name))
    assert f'may not have the table "{name}"' in refused.message
    assert "every table of it is named m_prd288_tables_alpha_<name>" in refused.message


def test_a_table_named_like_the_version_table_is_refused():
    refused = _refusal(ALPHA_ID, _one_table(ALPHA_VERSION))
    assert f'may not have the table "{ALPHA_VERSION}": that name is its chain\'s version table' in refused.message


def test_a_table_in_another_schema_is_refused():
    refused = _refusal(ALPHA_ID, _one_table(ALPHA_ITEMS, schema="elsewhere"))
    assert f'puts the table "elsewhere.{ALPHA_ITEMS}" in the schema "elsewhere"' in refused.message


def test_a_table_longer_than_postgres_keeps_is_refused():
    name = table_prefix(LONGEST_ID) + "x" * 10
    assert len(name) == POSTGRES_NAME_MAX + 1
    refused = _refusal(LONGEST_ID, _one_table(name))
    assert f"is {len(name)} characters long, and Postgres keeps {POSTGRES_NAME_MAX}" in refused.message


def test_a_migrations_folder_that_does_not_exist_is_refused(tmp_path):
    missing = tmp_path / "no-such-folder"
    refused = _refusal(ALPHA_ID, alpha_metadata(), missing)
    assert "names the migrations folder" in refused.message and "which does not exist" in refused.message
    assert "no-such-folder" in refused.message


# --------------------------------------------------------------------------- chains side by side


@pytest.fixture
def no_database(monkeypatch):
    """Any connection is a failure: the refusals below come before upgrade_chains connects."""
    def _boom(*_args, **_kwargs):
        raise AssertionError("upgrade_chains connected to the database")
    monkeypatch.setattr(tables, "create_app_engine", _boom)


def test_no_chain_runs_nothing_and_never_connects(no_database):
    assert upgrade_chains(()) == ()


def test_two_chains_of_one_module_are_refused(no_database):
    chain = checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)
    with pytest.raises(BuiltInRefused) as refused:
        upgrade_chains((chain, chain))
    assert f"Module {ALPHA_ID} registers its tables twice" in refused.value.message


def test_a_table_named_with_another_modules_prefix_is_refused(no_database):
    """``prd288.tables`` may name ``m_prd288_tables_alpha_extra`` on its own, but not beside ``prd288.tables-alpha``."""
    taken = "m_prd288_tables_alpha_extra"
    shorter = checked_chain("prd288.tables", _one_table(taken), ALPHA_MIGRATIONS)
    alpha = checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)
    with pytest.raises(BuiltInRefused) as refused:
        upgrade_chains((shorter, alpha))
    assert f'Module prd288.tables may not have the table "{taken}"' in refused.value.message
    assert f"the prefix of module {ALPHA_ID}" in refused.value.message


def test_a_shorter_ids_chain_leaves_a_longer_ids_own_tables_alone():
    """Every table of ``prd288.tables-alpha`` starts with ``prd288.tables``'s prefix too, and is still alpha's own."""
    shorter = checked_chain("prd288.tables", _one_table("m_prd288_tables_other"), ALPHA_MIGRATIONS)
    alpha = checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)
    assert tables._checked_apart((shorter, alpha)) == (shorter, alpha)
    assert tables._checked_apart((alpha, shorter)) == (alpha, shorter)


def test_a_chain_built_by_hand_is_checked_again(no_database):
    forged = TableChain(module_id=ALPHA_ID, metadata=Base.metadata, migrations=ALPHA_MIGRATIONS,
                        version_table=ALPHA_VERSION)
    with pytest.raises(BuiltInRefused) as refused:
        upgrade_chains((forged,))
    assert "core's metadata" in refused.value.message


# --------------------------------------------------------------------------- the chain's place


def test_a_chains_config_reads_only_its_own_folder():
    chain = checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)
    script = ScriptDirectory.from_config(chain_config(chain))
    assert script.get_heads() == [ALPHA_SECOND]
    assert {revision.revision for revision in script.walk_revisions()} == {ALPHA_FIRST, ALPHA_SECOND}
    assert Path(script.dir) == tables.CHAIN_ENVIRONMENT
    assert (tables.CHAIN_ENVIRONMENT / "env.py").is_file()
    assert (tables.CHAIN_ENVIRONMENT / "script.py.mako").is_file()
    assert not (tables.CHAIN_ENVIRONMENT / "versions").exists()
    assert tables.CHAIN_ENVIRONMENT.parent == ORCH
    assert ORCH / "alembic" not in tables.CHAIN_ENVIRONMENT.parents


def test_cores_head_and_the_readers_of_it_are_unchanged():
    """Core's single-head test and the boot's head reader read ``alembic/versions`` only, and no module revision is
    there: core's one head is still the one the pin names."""
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert '_VERSIONS = _ORCH / "alembic" / "versions"' in single_head
    assert "alembic_module_chains" not in single_head
    reader = (ORCH / "scripts" / "alembic_heads.py").read_text(encoding="utf-8")
    assert 'VERSIONS_DIR = Path(__file__).resolve().parents[1] / "alembic" / "versions"' in reader
    assert "alembic_module_chains" not in reader
    assert VERSIONS_DIR == ORCH / "alembic" / "versions"
    core_config = Config(str(ORCH / "alembic.ini"))
    assert core_config.get_main_option("script_location") == "alembic"
    assert core_config.get_main_option("version_locations") is None
    graph = read_graph()
    assert heads(graph) == (EXPECTED_HEAD,)
    assert not {ALPHA_FIRST, ALPHA_SECOND, BETA_FIRST, "stray_0001"} & set(graph)
    core_sources = "".join(path.read_text(encoding="utf-8") for path in VERSIONS_DIR.glob("*.py"))
    assert ALPHA_ITEMS not in core_sources and STRAY_TABLE not in core_sources
