"""PRD-288 Wave 2 (US-201, §10.5, D30) — a built-in module's chain runs in the deploy step that runs core's.

``scripts/upgrade_built_in_chains.py``, on CI's Postgres, with the loader and the registry replaced by the throwaway
modules of ``tests/fixtures/prd288_chains``:

* With no built-in module it prints nothing, exits 0 and never connects to the database.
* It runs each chain to its head, one line per chain naming the module; run again, it changes nothing.
* A chain that fails: exit 1 with the module named, and nothing of that chain's run is kept; a chain before it
  stays at its head, and the refusal names it as already at its head. A module that cannot be loaded: exit 1 with
  the refusal.

These tests commit, so each drops every table it may have made, and every version table, in a ``finally``
(``tests/test_prd273_w1_table_map.py`` fails on a table it finds that is not classified).

``docker-entrypoint.sh``, with stubbed binaries (``tests/test_entrypoint_modes.py``'s harness):

* Without ``BUILT_IN_MODULES``, or with it empty, every path runs exactly the commands it ran before.
* With it, the script runs right after core's migration step on every path that has one: core migrated, core
  already at its head, a fresh database built and stamped, and ``migrate``; before the seeds and the server.
* Its failure stops the boot, as a failed core migration does. ``AUTOMATOS_SKIP_MIGRATIONS=true`` runs none of it.
"""
from __future__ import annotations

import shutil

import pytest
import sqlalchemy as sa

import scripts.upgrade_built_in_chains as script
import tests.test_entrypoint_modes as entry
from services.module_host.built_in import tables
from services.module_host.built_in.errors import BuiltInRefused
from services.module_host.built_in.tables import checked_chain
from tests.fixtures.prd288_chains import (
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
# Every table these tests may make. The stray module's table is off its prefix on purpose (its chain is refused
# and rolled back); it is dropped by its own constant too, should a run ever keep it.
MADE_TABLES = (ALPHA_ITEMS, ALPHA_VERSION, BETA_NOTES, BETA_VERSION, STRAY_VERSION)
STRAY_TABLES = (STRAY_TABLE,)
_HAS_TABLE = sa.text(
    "SELECT 1 FROM information_schema.tables WHERE table_schema = current_schema() AND table_name = :t")


@pytest.fixture(scope="module")
def database_url():
    from core.database.database import get_database_url

    return get_database_url()


@pytest.fixture(scope="module")
def engine(database_url):
    eng = sa.create_engine(database_url, pool_pre_ping=True)
    yield eng
    eng.dispose()


def _drop_made_tables(engine) -> None:
    """Drop every table these tests may have made. Names come only from the fixture's constants."""
    assert all(name.startswith(MODULE_TABLE_START) for name in MADE_TABLES)
    assert STRAY_TABLES == ("prd288_stray_not_prefixed",)
    with engine.begin() as conn:
        for name in MADE_TABLES + STRAY_TABLES:
            sa.Table(name, sa.MetaData()).drop(conn, checkfirst=True)


@pytest.fixture
def clean(engine):
    """The tables of these modules dropped before the test and, whatever happens, after it."""
    _drop_made_tables(engine)
    try:
        yield engine
    finally:
        _drop_made_tables(engine)


def _has(engine, table: str) -> bool:
    with engine.connect() as conn:
        return conn.execute(_HAS_TABLE, {"t": table}).first() is not None


def _versions(engine, version_table: str) -> list:
    query = sa.select(sa.column("version_num")).select_from(sa.table(version_table))
    with engine.connect() as conn:
        return sorted(row[0] for row in conn.execute(query))


def _serve(monkeypatch, database_url, chains, load=None) -> list:
    """The script with these chains registered and core's test database as its address; the loader's calls."""
    loaded: list = []
    monkeypatch.setattr(script, "load_built_in_modules", load or (lambda: loaded.append(True)))
    monkeypatch.setattr(script, "table_chains", lambda: tuple(chains))
    monkeypatch.setattr(script, "upgrade_chains", lambda given: tables.upgrade_chains(given, database_url))
    return loaded


def _alpha():
    return checked_chain(ALPHA_ID, alpha_metadata(), ALPHA_MIGRATIONS)


def _beta():
    return checked_chain(BETA_ID, beta_metadata(), BETA_MIGRATIONS)


def _stray():
    return checked_chain(STRAY_ID, stray_metadata(), STRAY_MIGRATIONS)


# --------------------------------------------------------------------------- the script


def test_with_no_built_in_module_it_prints_nothing_and_never_connects(monkeypatch, capsys, database_url):
    def _boom(*_args, **_kwargs):
        raise AssertionError("the script connected to the database")

    monkeypatch.setattr(tables, "create_app_engine", _boom)
    loaded = _serve(monkeypatch, database_url, ())
    assert script.main() == 0
    assert loaded == [True]
    assert capsys.readouterr() == ("", "")


def test_it_runs_each_chain_to_its_head_and_again_changes_nothing(monkeypatch, capsys, clean, database_url):
    _serve(monkeypatch, database_url, (_alpha(), _beta()))
    assert script.main() == 0
    lines = [f"upgrade_built_in_chains: {ALPHA_ID}: its tables are at their head",
             f"upgrade_built_in_chains: {BETA_ID}: its tables are at their head"]
    assert capsys.readouterr().out.splitlines() == lines
    assert _has(clean, ALPHA_ITEMS) and _has(clean, BETA_NOTES)
    assert _versions(clean, ALPHA_VERSION) == [ALPHA_SECOND]
    assert _versions(clean, BETA_VERSION) == [BETA_FIRST]
    assert script.main() == 0
    assert capsys.readouterr().out.splitlines() == lines
    assert _versions(clean, ALPHA_VERSION) == [ALPHA_SECOND]
    assert _versions(clean, BETA_VERSION) == [BETA_FIRST]


def test_a_failing_chain_exits_1_naming_its_module_and_keeps_nothing_of_its_run(monkeypatch, capsys, clean,
                                                                                 database_url):
    _serve(monkeypatch, database_url, (_alpha(), _stray()))
    assert script.main() == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert f"upgrade_built_in_chains: Module {STRAY_ID}'s migrations made the table" in err
    assert STRAY_TABLE in err
    assert (f"nothing of that run was kept. The modules whose chains ran before it are already at their head: "
            f"{ALPHA_ID}.\n") in err
    assert not _has(clean, STRAY_TABLE) and not _has(clean, STRAY_VERSION)
    # The chain before it ran in its own transaction, and stays at its head.
    assert _versions(clean, ALPHA_VERSION) == [ALPHA_SECOND]


def test_a_module_that_cannot_be_loaded_exits_1_with_the_refusal(monkeypatch, capsys, database_url):
    def _refuse():
        raise BuiltInRefused("package", "The built-in package prd288_missing could not be imported.")

    _serve(monkeypatch, database_url, (), load=_refuse)
    assert script.main() == 1
    assert capsys.readouterr().err.strip() == (
        "upgrade_built_in_chains: The built-in package prd288_missing could not be imported.")


# --------------------------------------------------------------------------- the entrypoint

CHAINS_CALL = "python -m scripts.upgrade_built_in_chains"
CHAINS_FAILED = "A built-in module's migration chain failed"
# The script's stub: it records its call and answers FAKE_CHAINS_RC (0 by default).
_CHAINS_STUB = (
    'case "$*" in\n'
    '  *upgrade_built_in_chains*) echo "python $*" >> "$CALL_LOG"; exit "${FAKE_CHAINS_RC:-0}" ;;\n'
    "esac\n"
)
_BUILT_IN = {"BUILT_IN_MODULES": "prd288_example.module"}
# Each path through the migration step: (arguments, extra settings, the call core's step ends with).
PATHS = {
    "migrate": (["migrate"], {}, "alembic upgrade heads"),
    "server, core migrated": (entry._SERVER, {}, "alembic upgrade heads"),
    "server, migrate on boot": (entry._SERVER, {"AUTOMATOS_MIGRATE_ON_BOOT": "true"}, "alembic upgrade heads"),
    "server, core at its head": (entry._SERVER, {"FAKE_AT_HEAD_RC": "0"}, entry._HEAD_CHECK),
    "migrate, a fresh database": (["migrate"], {"FAKE_DB_STATE": "empty", "FAKE_AT_HEAD_RC": "0"},
                                  "python -m scripts.init_fresh_db"),
}

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture
def chains_stub(monkeypatch):
    monkeypatch.setitem(entry._STUBS, "python", _CHAINS_STUB + entry._STUBS["python"])


def _boot(tmp_path, name: str, args: list, env: dict):
    run_dir = tmp_path / name
    run_dir.mkdir()
    return entry._run(run_dir, args, {**entry._POSTGRES_ENV, **env})


def _last(calls: list, prefix: str) -> int:
    return max(i for i, call in enumerate(calls) if call.startswith(prefix))


@needs_bash
@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("unset", [{}, {"BUILT_IN_MODULES": ""}])
def test_without_built_in_modules_every_path_runs_what_it_ran_before(tmp_path, chains_stub, path, unset):
    args, env, _ = PATHS[path]
    code, calls, out = _boot(tmp_path, "without", args, {**env, **unset})
    assert code == 0, out
    assert not any("upgrade_built_in_chains" in call for call in calls), calls
    with_it_unset = _boot(tmp_path, "unset", args, env)
    assert calls == with_it_unset[1]


@needs_bash
@pytest.mark.parametrize("path", sorted(PATHS))
def test_with_built_in_modules_the_chains_run_right_after_cores_migration_step(tmp_path, chains_stub, path):
    args, env, cores_last = PATHS[path]
    code, calls, out = _boot(tmp_path, "with", args, {**env, **_BUILT_IN})
    assert code == 0, out
    assert [call for call in calls if "upgrade_built_in_chains" in call] == [CHAINS_CALL]
    chains = calls.index(CHAINS_CALL)
    assert _last(calls, cores_last) < chains
    later = [i for i, call in enumerate(calls) if call.startswith((entry._SEED, "uvicorn"))]
    assert all(chains < i for i in later), calls
    if args == entry._SERVER:
        assert calls[-1] == entry._SERVED


@needs_bash
@pytest.mark.parametrize("args", [["migrate"], entry._SERVER], ids=["migrate", "server"])
def test_a_failed_chain_stops_the_boot(tmp_path, chains_stub, args):
    code, calls, out = _boot(tmp_path, "failed", args, {**_BUILT_IN, "FAKE_CHAINS_RC": "1"})
    assert code != 0, out
    assert CHAINS_FAILED in out
    assert CHAINS_CALL in calls
    assert not any(call.startswith((entry._SEED, "uvicorn")) for call in calls), calls


@needs_bash
def test_skip_migrations_runs_no_chain(tmp_path, chains_stub):
    env = {**_BUILT_IN, "AUTOMATOS_SKIP_MIGRATIONS": "true"}
    code, calls, out = _boot(tmp_path, "skipped", entry._SERVER, env)
    assert code == 0, out
    assert calls == [entry._SERVED]
