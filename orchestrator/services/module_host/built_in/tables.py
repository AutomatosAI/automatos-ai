"""PRD-288 §10.5 (D30) — a built-in module's own tables, and the migration chain that builds them.

Core creates every table on its own model base at each start (``core/database/database.py``, ``create_tables``), and
its one Alembic head lives in ``alembic/versions``. A built-in module's tables stay out of both:

* **Its own metadata.** ``checked_chain`` refuses core's ``Base.metadata``: a table put there would be created by
  core's ``create_all``, never by the module's chain.
* **Named from the id.** Every table is ``m_<namespace>__<slug>__<name>``: a double underscore after the namespace
  and after the slug, the slug's hyphens written as single underscores, and a name of single underscores only. A
  namespace holds no underscore and a slug no underscore and no two hyphens in a row (``ids.SLUG_GRAMMAR``), so
  the two double underscores always mark where the id ends: no module's prefix is the start of another's, and no
  module's table can fall inside another's names. Tables are in the default schema (where erasure finds a table
  with a ``workspace_id`` column, ``services/workspace_purge.py``). The version table is
  ``m_<namespace>__<slug>__version``: exactly 63 characters for the longest id the grammar allows
  (``services/module_host/ids.py``), Postgres's limit.
* **Its own chain.** The module's revisions are in a folder of its own. Every chain runs in the one environment in
  ``alembic_module_chains/`` (``CHAIN_ENVIRONMENT``), which takes the chain from ``Config.attributes``, never reads
  core's ``alembic/versions`` and never writes core's ``alembic_version``.
* **Run with core's.** ``upgrade_chains`` runs each chain to its head, each in one transaction, after core's
  migrations (``scripts/upgrade_built_in_chains.py``, called by ``docker-entrypoint.sh``). Each transaction first
  takes one advisory lock (``CHAIN_LOCK_KEY``), so two replicas booting together run the chains one after the
  other. A chain whose migrations make or drop a table that is not its own (in the connection's default schema
  and named by the rule) is refused and rolled back (``refuse_strays``). When a chain fails, the refusal names the
  modules whose chains ran before it and are already at their head.

A module author writes a revision with Alembic's own command on the chain's config, so the new file lands in the
module's folder and chains onto that folder's head::

    command.revision(chain_config(checked_chain(MODULE_ID, metadata, MIGRATIONS)), message="...", rev_id="...")
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet, Optional, Sequence, Tuple

from alembic import command
from alembic.config import Config
from sqlalchemy import MetaData, Table, pool, text
from sqlalchemy.engine import Connection, Engine

from config import config as app_config
from core.database.base import Base
from core.database.tls import create_app_engine
from services.module_host.built_in.errors import BuiltInRefused
from services.module_host.errors import ManifestRefused, shown
from services.module_host.ids import parse_module_id

logger = logging.getLogger(__name__)

ORCHESTRATOR = Path(__file__).resolve().parents[3]
# The one Alembic environment every module's chain runs in (its env.py and script.py.mako).
CHAIN_ENVIRONMENT = ORCHESTRATOR / "alembic_module_chains"
# Core's own alembic.ini: its address is the fallback core's alembic/env.py uses when DATABASE_URL is unset.
CORE_ALEMBIC_INI = ORCHESTRATOR / "alembic.ini"
TABLE_PREFIX_START = "m_"
# Marks where the namespace ends and where the slug ends; a table's name never holds it, nor (written with single
# underscores) does a slug, which never holds two hyphens in a row.
ID_PART_END = "__"
SLUG_HYPHEN, SLUG_HYPHEN_WRITTEN = "-", "_"
VERSION_TABLE_END = "version"
POSTGRES_NAME_MAX = 63
UPGRADE_TARGET = "heads"
# BuiltInRefused codes this file raises: 'id' for a text that is no module id, 'tables' for everything else.
ID_CODE = "id"
TABLES_CODE = "tables"
# The keys of Config.attributes the chain environment reads.
CHAIN_ATTRIBUTE = "chain"
CONNECTION_ATTRIBUTE = "connection"
SCHEMA_ATTRIBUTE = "schema"
# One advisory lock for every module chain on the install, taken first in each chain's transaction: two replicas
# booting together then run the chains one after the other, so the before/after table comparison
# (``refuse_strays``) never sees another run's tables. Above 2**31, so no ``hashtext`` key elsewhere can equal it.
CHAIN_LOCK_KEY = 2_880_000_001
_CHAIN_LOCK = text("SELECT pg_advisory_xact_lock(:key)")
_CURRENT_SCHEMA = text("SELECT current_schema()")
ALREADY_AT_HEAD = "The modules whose chains ran before it are already at their head: {modules}."
# A table's name after its prefix: a lower-case letter, then lower-case letters, digits and single underscores,
# never two underscores in a row and never one at the end.
_TABLE_NAME = re.compile(r"[a-z](?:_?[a-z0-9])*")
# Every table and view outside Postgres's own schemas.
_RELATIONS = text(
    "SELECT table_schema, table_name FROM information_schema.tables "
    "WHERE table_schema NOT IN ('pg_catalog', 'information_schema')"
)


@dataclass(frozen=True)
class TableChain:
    """A built-in module's own tables: its metadata, the folder of its revisions and its version table.

    Build it with ``checked_chain`` (the registry's ``add_tables`` does); ``upgrade_chains`` checks every chain it is
    given again, so one built by hand cannot skip the naming rule."""

    module_id: str
    metadata: MetaData
    migrations: Path
    version_table: str


def table_prefix(module_id: str) -> str:
    """The prefix of every table of the module, ``m_<namespace>__<slug>__`` with the slug's hyphens written as
    single underscores; ``BuiltInRefused`` ('id') for a text that is no module id."""
    try:
        parsed = parse_module_id(module_id)
    except ManifestRefused as refused:
        raise BuiltInRefused(ID_CODE, refused.message) from refused
    slug = parsed.slug.replace(SLUG_HYPHEN, SLUG_HYPHEN_WRITTEN)
    return f"{TABLE_PREFIX_START}{parsed.namespace}{ID_PART_END}{slug}{ID_PART_END}"


def version_table_of(module_id: str) -> str:
    """The table the module's chain records its revision in, ``m_<namespace>__<slug>__version``."""
    return f"{table_prefix(module_id)}{VERSION_TABLE_END}"


def is_table_of(prefix: str, name: str) -> bool:
    """Whether ``name`` is a name the module with this prefix may use: its version table, or the prefix then a name
    of the grammar, at most Postgres's 63 characters in all."""
    tail = name[len(prefix):] if name.startswith(prefix) else ""
    return len(name) <= POSTGRES_NAME_MAX and (tail == VERSION_TABLE_END or bool(_TABLE_NAME.fullmatch(tail)))


def checked_chain(module_id: str, metadata: MetaData, migrations: Path) -> TableChain:
    """The module's chain, once its metadata is its own, every table in it is named from the id, and its
    migrations folder exists; ``BuiltInRefused`` naming what broke the rule otherwise."""
    version_table = version_table_of(module_id)
    _refuse_core_metadata(module_id, metadata)
    prefix = table_prefix(module_id)
    for table in sorted(metadata.tables.values(), key=lambda each: each.fullname):
        _refuse_table(module_id, table, prefix, version_table)
    folder = Path(migrations)
    if not folder.is_dir():
        raise BuiltInRefused(
            TABLES_CODE, f"Module {module_id} names the migrations folder {_named(str(folder))}, which does not exist.")
    return TableChain(module_id=module_id, metadata=metadata, migrations=folder.resolve(), version_table=version_table)


def _refuse_core_metadata(module_id: str, metadata: MetaData) -> None:
    """Refuse anything but a MetaData of the module's own."""
    if not isinstance(metadata, MetaData):
        raise BuiltInRefused(
            TABLES_CODE, f"Module {module_id} gives its tables as {shown(metadata)}, not as SQLAlchemy MetaData.")
    if metadata is Base.metadata:
        raise BuiltInRefused(TABLES_CODE, (
            f"Module {module_id} puts its tables on core's metadata, where core would create them at each start: "
            "put them on a MetaData of the module's own, so only its migration chain creates them."))


def _named(text: str) -> str:
    """A table's name or a folder, quoted whole. They come from a built-in module's own code, which ships in this
    build, so they are never cut (``shown`` cuts at 40 characters, and a table name may have 63)."""
    return f'"{text}"'


def _refuse_table(module_id: str, table: Table, prefix: str, version_table: str) -> None:
    """Refuse a table off the naming rule, in another schema, named like the version table, or too long."""
    name = table.name
    if table.schema is not None:
        raise BuiltInRefused(TABLES_CODE, (
            f"Module {module_id} puts the table {_named(table.fullname)} in the schema {_named(table.schema)}: "
            "a module's tables are in the default schema, where erasing a workspace finds them."))
    if name == version_table:
        raise BuiltInRefused(TABLES_CODE, (
            f"Module {module_id} may not have the table {_named(name)}: that name is its chain's version table."))
    if not name.startswith(prefix) or not _TABLE_NAME.fullmatch(name[len(prefix):]):
        raise BuiltInRefused(TABLES_CODE, (
            f"Module {module_id} may not have the table {_named(name)}: every table of it is named {prefix}<name>, "
            "the name a lower-case letter, then lower-case letters, digits and single underscores, not ending in "
            "one."))
    if len(name) > POSTGRES_NAME_MAX:
        raise BuiltInRefused(TABLES_CODE, (
            f"Module {module_id} may not have the table {_named(name)}: it is {len(name)} characters long, and "
            f"Postgres keeps {POSTGRES_NAME_MAX}."))


def chain_config(chain: TableChain) -> Config:
    """An Alembic config for one chain: the shared chain environment, the chain's own folder of revisions, and the
    chain itself in ``attributes`` for the environment to read. ``command.revision`` on it writes a new revision
    into the module's folder."""
    alembic_config = Config()
    alembic_config.set_main_option("script_location", _ini_value(CHAIN_ENVIRONMENT))
    alembic_config.set_main_option("version_locations", _ini_value(chain.migrations))
    alembic_config.set_main_option("version_path_separator", "os")
    alembic_config.attributes[CHAIN_ATTRIBUTE] = chain
    return alembic_config


def _ini_value(path: Path) -> str:
    """A path as a ConfigParser value: a percent sign doubled, so it is not read as interpolation."""
    return str(path).replace("%", "%%")


def upgrade_chain(chain: TableChain, connection: Connection) -> None:
    """Run one chain to its head on ``connection``. Inside a transaction the caller began, Alembic begins none of
    its own, so the caller's commit or rollback decides what is kept. The connection's default schema is read once
    here and handed to the environment, where ``refuse_strays`` counts only tables in it as the module's."""
    alembic_config = chain_config(chain)
    alembic_config.attributes[CONNECTION_ATTRIBUTE] = connection
    alembic_config.attributes[SCHEMA_ATTRIBUTE] = connection.execute(_CURRENT_SCHEMA).scalar_one()
    command.upgrade(alembic_config, UPGRADE_TARGET)


def upgrade_chains(chains: Sequence[TableChain], url: Optional[str] = None) -> Tuple[str, ...]:
    """Run each chain to its head, each in one transaction, in the order given; the module ids it ran.

    A chain already at its head does nothing, so running it again is safe. With no chain it returns at once and
    never connects. Chains are checked again first, and two that claim the same module or the same table names
    are refused before anything runs. A chain that fails raises ``BuiltInRefused`` naming its module; the chains
    before it stay at their head, and the refusal names them too."""
    checked = _checked_apart(chains)
    if not checked:
        return ()
    engine = create_app_engine(_database_url(url), poolclass=pool.NullPool)
    try:
        return _upgrade_in_order(engine, checked)
    finally:
        engine.dispose()


def _upgrade_in_order(engine: Engine, chains: Sequence[TableChain]) -> Tuple[str, ...]:
    """Each chain to its head in turn; a refusal adds the modules already at their head (none: left as it is)."""
    done: Tuple[str, ...] = ()
    for chain in chains:
        try:
            done = (*done, _upgrade_one(engine, chain))
        except BuiltInRefused as refused:
            if not done:
                raise
            raise BuiltInRefused(refused.code, (
                f"{refused.message} {ALREADY_AT_HEAD.format(modules=', '.join(done))}")) from refused
    return done


def _upgrade_one(engine: Engine, chain: TableChain) -> str:
    """One chain to its head in one transaction, under the chains' advisory lock (``CHAIN_LOCK_KEY``), taken as the
    transaction's first statement; ``BuiltInRefused`` naming the module when it fails."""
    try:
        with engine.begin() as connection:
            connection.execute(_CHAIN_LOCK, {"key": CHAIN_LOCK_KEY})
            upgrade_chain(chain, connection)
    except BuiltInRefused:
        raise
    except Exception as exc:
        logger.exception("built-in module %s: its migration chain failed", chain.module_id)
        raise BuiltInRefused(TABLES_CODE, (
            f"Module {chain.module_id}'s migration chain failed ({type(exc).__name__}); the log has the detail, "
            "and nothing of that chain's run was kept.")) from exc
    logger.info("built-in module %s: its tables are at their head", chain.module_id)
    return chain.module_id


def _database_url(url: Optional[str]) -> str:
    """The address core's ``alembic/env.py`` uses: DATABASE_URL, else core's alembic.ini."""
    if url:
        return url
    if app_config.DATABASE_URL:
        return app_config.DATABASE_URL
    return Config(str(CORE_ALEMBIC_INI)).get_main_option("sqlalchemy.url")


def _checked_apart(chains: Sequence[TableChain]) -> Tuple[TableChain, ...]:
    """Every chain checked again, and no module with two. Two modules' tables cannot overlap: no module's prefix
    is the start of another's (``table_prefix``)."""
    checked = tuple(checked_chain(chain.module_id, chain.metadata, chain.migrations) for chain in chains)
    module_ids = [chain.module_id for chain in checked]
    twice = sorted({module_id for module_id in module_ids if module_ids.count(module_id) > 1})
    if twice:
        raise BuiltInRefused(
            TABLES_CODE, f"Module {twice[0]} registers its tables twice: a module has one migration chain.")
    return checked


def relations_of(connection: Connection) -> FrozenSet[Tuple[str, str]]:
    """Every table and view outside Postgres's own schemas, as (schema, name), as ``connection`` sees them
    (inside its transaction, so a table the chain has just made is in it)."""
    return frozenset((row[0], row[1]) for row in connection.execute(_RELATIONS))


def refuse_strays(chain: TableChain, before: FrozenSet[Tuple[str, str]], after: FrozenSet[Tuple[str, str]],
                  default_schema: str) -> None:
    """Refuse a chain whose migrations made or dropped a table that is not its own: its own is in
    ``default_schema`` (the connection's) and named by the rule (``is_table_of``); a module-named table in another
    schema is not. Raised inside the chain's transaction, so nothing of the run is kept."""
    prefix = table_prefix(chain.module_id)

    def stray(schema: str, name: str) -> bool:
        return schema != default_schema or not is_table_of(prefix, name)

    made = sorted(f"{schema}.{name}" for schema, name in after - before if stray(schema, name))
    dropped = sorted(f"{schema}.{name}" for schema, name in before - after if stray(schema, name))
    if made:
        raise BuiltInRefused(TABLES_CODE, (
            f"Module {chain.module_id}'s migrations made the table {_named(made[0])}, which is not named "
            f"{prefix}<name> by the rule: nothing of that run was kept."))
    if dropped:
        raise BuiltInRefused(TABLES_CODE, (
            f"Module {chain.module_id}'s migrations dropped the table {_named(dropped[0])}, which is not the "
            "module's: nothing of that run was kept."))


__all__ = [
    "CHAIN_ATTRIBUTE", "CHAIN_ENVIRONMENT", "CHAIN_LOCK_KEY", "CONNECTION_ATTRIBUTE", "POSTGRES_NAME_MAX",
    "SCHEMA_ATTRIBUTE", "TableChain",
    "chain_config", "checked_chain", "is_table_of", "refuse_strays", "relations_of", "table_prefix", "upgrade_chain",
    "upgrade_chains", "version_table_of",
]
