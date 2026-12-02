"""PRD-288 §10.5 (D30) — the one Alembic environment every built-in module's own migration chain runs in.

It is not core's (``alembic/env.py``): it reads no revision of ``alembic/versions`` and never writes core's
``alembic_version``. The caller (``services.module_host.built_in.tables.upgrade_chain``) hands it, in
``Config.attributes``, the chain (its metadata, the folder of its revisions, set as the config's
``version_locations``, and its own version table), an open connection to core's database and that connection's
default schema. The run is one transaction, the caller's: a chain whose migrations made or dropped a table that is
not the module's (in the default schema and named ``m_<namespace>__<slug>__<name>`` by the rule, or its version
table: ``tables.is_table_of``) is refused inside it, so nothing of that run is kept.
"""
from alembic import context

from services.module_host.built_in.tables import (
    CHAIN_ATTRIBUTE,
    CONNECTION_ATTRIBUTE,
    SCHEMA_ATTRIBUTE,
    refuse_strays,
    relations_of,
)

NOT_THROUGH_THE_HOST = (
    "A module's migration chain runs only through services.module_host.built_in.tables "
    "(upgrade_chains, upgrade_chain), which hands this environment the chain, a connection and its default schema."
)
NO_OFFLINE = "A module's migration chain has no offline (--sql) mode."


def run_migrations_online() -> None:
    """Run the chain's revisions on the given connection, recording them in the chain's own version table."""
    attributes = context.config.attributes
    chain = attributes.get(CHAIN_ATTRIBUTE)
    connection = attributes.get(CONNECTION_ATTRIBUTE)
    default_schema = attributes.get(SCHEMA_ATTRIBUTE)
    if chain is None or connection is None or default_schema is None:
        raise RuntimeError(NOT_THROUGH_THE_HOST)
    context.configure(
        connection=connection,
        target_metadata=chain.metadata,
        version_table=chain.version_table,
    )
    with context.begin_transaction():
        before = relations_of(connection)
        context.run_migrations()
        refuse_strays(chain, before, relations_of(connection), default_schema)


if context.is_offline_mode():
    raise RuntimeError(NO_OFFLINE)
run_migrations_online()
