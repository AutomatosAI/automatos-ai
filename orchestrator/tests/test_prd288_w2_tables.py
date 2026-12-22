"""PRD-288 Wave 2 (US-201, §10.5, D30) — a built-in module's own tables: the naming rule and the chain's place.

No database here (``test_prd288_w2_tables_chains.py`` runs the chains on Postgres):

* ``table_prefix`` and ``version_table_of`` are named from the id, ``m_<namespace>__<slug>__``, the slug's hyphens
  written as single underscores; the version table of the longest id the grammar allows is exactly Postgres's 63
  characters. A slug with two hyphens in a row is no module id (``a.b--c``), so no prefix holds a third double
  underscore.
* No module's table prefix is the start of another module's prefix, version table or tables, ``a.b`` beside
  ``a.b-c`` included, so no special case is needed for two modules side by side.
* ``checked_chain`` refuses, each with a sentence naming what it refused: core's ``Base.metadata``, something that
  is not MetaData, a table off the prefix or the name grammar (two underscores in a row, one at the end), a table
  named like the version table, a table in another schema, a name longer than Postgres keeps, a migrations folder
  that does not exist, and a text that is no module id.
* ``upgrade_chains`` refuses two chains of one module before it connects; with no chain it never connects. Each
  chain's transaction takes the chains' advisory lock (``CHAIN_LOCK_KEY``, no other lock's key) as its first
  statement.
* ``refuse_strays`` counts a made or dropped table as the module's only in the connection's default schema: a
  module-named table in another schema is refused, whatever the default schema is called.
* A chain's Alembic config reads only its own folder (alpha's two revisions, none of core's); core's single-head
  test and ``scripts/alembic_heads.py`` still read only ``alembic/versions``, whose one head is unchanged.
"""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Column, Integer, MetaData, Table

from core.database.base import Base
from core.database.boot_lock import BOOT_LOCK_ID
from core.jobs.leadership import SCHEDULER_LOCK_KEY
from scripts.alembic_heads import VERSIONS_DIR, heads, read_graph
from services.module_host.built_in import tables
from services.module_host.built_in.errors import BuiltInRefused
from services.module_host.built_in.tables import (
    POSTGRES_NAME_MAX,
    TableChain,
    chain_config,
    checked_chain,
    is_table_of,
    refuse_strays,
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
LONGEST_VERSION_TABLE_LENGTH = len("m_") + 20 + len("__") + 30 + len("__version")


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
    assert table_prefix(ALPHA_ID) == "m_prd288__tables_alpha__"
    assert version_table_of(ALPHA_ID) == ALPHA_VERSION == "m_prd288__tables_alpha__version"
    assert table_prefix("acme.incident-desk") == "m_acme__incident_desk__"
    assert table_prefix("a.b") == "m_a__b__" and table_prefix("a.b-c") == "m_a__b_c__"


def test_the_longest_id_has_a_version_table_postgres_keeps_whole():
    assert is_module_id(LONGEST_ID)
    assert POSTGRES_NAME_MAX == 63
    assert len(version_table_of(LONGEST_ID)) == LONGEST_VERSION_TABLE_LENGTH == POSTGRES_NAME_MAX
    assert len(table_prefix(LONGEST_ID)) == 56


def _candidate_ids() -> list:
    namespaces = ("a", "ab", "a1", "b", "ba")
    slugs = ("b", "c", "bc", "b-c", "b-c-d", "bc-d", "b-cd", "b1", "b-1", "c-b", "a", "a-b")
    return [f"{namespace}.{slug}" for namespace in namespaces for slug in slugs]


def test_no_modules_table_prefix_is_the_start_of_another_modules_names():
    """The double underscores mark where the namespace and the slug end, so ``a.b`` (``m_a__b__``) and ``a.b-c``
    (``m_a__b_c__``) can never reach each other's tables, nor can any other two ids."""
    valid = sorted({text for text in _candidate_ids() if is_module_id(text)})
    assert "a.b" in valid and "a.b-c" in valid and len(valid) == 60
    prefixes = {module_id: table_prefix(module_id) for module_id in valid}
    assert len(set(prefixes.values())) == len(valid)
    for module_id, prefix in prefixes.items():
        for other in valid:
            if other == module_id:
                continue
            assert not prefixes[other].startswith(prefix), (module_id, other)
            assert not version_table_of(other).startswith(prefix), (module_id, other)
            for name in ("x", "x_y", "items_2"):
                assert not is_table_of(prefix, prefixes[other] + name), (module_id, other, name)


def test_a_slug_with_two_hyphens_in_a_row_is_no_module_id():
    """Its prefix would be ``m_a__b__c__``, which starts with ``a.b``'s: the id grammar refuses it, so no prefix
    can be one."""
    assert not is_module_id("a.b--c")
    with pytest.raises(BuiltInRefused) as refused:
        table_prefix("a.b--c")
    assert refused.value.code == "id"
    assert "is not a module id" in refused.value.message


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


OFF_PREFIX = ("items", "alembic_version", "m_prd288_tables_alpha_items", "m_prd288__tables_beta__items",
              "m_prd288__tables_alpha__", "m_prd288__tables_alpha__Items", "m_prd288__tables_alpha__two__parts",
              "m_prd288__tables_alpha__ends_", "m_prd288__tables_alpha___leading")


@pytest.mark.parametrize("name", OFF_PREFIX)
def test_a_table_off_the_prefix_is_refused_by_name(name):
    refused = _refusal(ALPHA_ID, _one_table(name))
    assert f'may not have the table "{name}"' in refused.message
    assert "every table of it is named m_prd288__tables_alpha__<name>" in refused.message
    assert "single underscores, not ending in one" in refused.message


def test_a_table_named_like_the_version_table_is_refused():
    refused = _refusal(ALPHA_ID, _one_table(ALPHA_VERSION))
    assert f'may not have the table "{ALPHA_VERSION}": that name is its chain\'s version table' in refused.message


def test_a_table_in_another_schema_is_refused():
    refused = _refusal(ALPHA_ID, _one_table(ALPHA_ITEMS, schema="elsewhere"))
    assert f'puts the table "elsewhere.{ALPHA_ITEMS}" in the schema "elsewhere"' in refused.message


def test_a_table_of_exactly_postgres_length_is_taken():
    name = table_prefix(LONGEST_ID) + "x" * 7
    assert len(name) == POSTGRES_NAME_MAX
    assert list(checked_chain(LONGEST_ID, _one_table(name), ALPHA_MIGRATIONS).metadata.tables) == [name]


def test_a_table_longer_than_postgres_keeps_is_refused():
    name = table_prefix(LONGEST_ID) + "x" * 8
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


def test_a_shorter_id_cannot_name_a_table_inside_a_longer_ids_names():
    """``prd288.tables`` writes ``m_prd288__tables__<name>``: alpha's ``m_prd288__tables_alpha__extra`` is off its
    prefix, so the naming rule alone refuses it, with no check between modules."""
    taken = "m_prd288__tables_alpha__extra"
    refused = _refusal("prd288.tables", _one_table(taken))
    assert f'Module prd288.tables may not have the table "{taken}"' in refused.message
    assert "every table of it is named m_prd288__tables__<name>" in refused.message


def test_a_shorter_id_and_a_longer_one_have_their_tables_side_by_side():
    shorter = checked_chain("prd288.tables", _one_table("m_prd288__tables__other"), ALPHA_MIGRATIONS)
    alpha = checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)
    assert tables._checked_apart((shorter, alpha)) == (shorter, alpha)
    assert tables._checked_apart((alpha, shorter)) == (alpha, shorter)


class _Recording:
    """A connection that records each statement it is given."""

    def __init__(self, events: list) -> None:
        self.events = events

    def execute(self, statement, params=None):
        self.events.append(("execute", str(statement), params))


class _Engine:
    """An engine whose one transaction is a recording connection."""

    def __init__(self, events: list) -> None:
        self.events = events

    @contextmanager
    def begin(self):
        yield _Recording(self.events)


def test_each_chain_takes_the_chains_lock_as_its_transactions_first_statement(monkeypatch):
    events: list = []
    monkeypatch.setattr(tables, "upgrade_chain", lambda chain, connection: events.append(("upgrade", chain.module_id)))
    chain = checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)
    assert tables._upgrade_one(_Engine(events), chain) == ALPHA_ID
    assert events[0][0] == "execute" and "pg_advisory_xact_lock" in events[0][1]
    assert events[0][2] == {"key": tables.CHAIN_LOCK_KEY}
    assert events[1:] == [("upgrade", ALPHA_ID)]
    assert tables.CHAIN_LOCK_KEY not in (BOOT_LOCK_ID, SCHEDULER_LOCK_KEY) and tables.CHAIN_LOCK_KEY > 2**31


def test_a_module_named_table_in_another_schema_is_not_the_modules():
    chain = checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)
    default = "tenant"
    own = frozenset({(default, ALPHA_ITEMS), (default, ALPHA_VERSION)})
    refuse_strays(chain, frozenset(), own, default)
    for schema in ("elsewhere", "public"):
        other = (schema, ALPHA_ITEMS)
        with pytest.raises(BuiltInRefused) as made:
            refuse_strays(chain, frozenset(), own | {other}, default)
        assert f'migrations made the table "{schema}.{ALPHA_ITEMS}"' in made.value.message
        with pytest.raises(BuiltInRefused) as dropped:
            refuse_strays(chain, own | {other}, own, default)
        assert f'migrations dropped the table "{schema}.{ALPHA_ITEMS}"' in dropped.value.message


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
