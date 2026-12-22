from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool, text

from alembic import context

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from config import config as app_config  # noqa: E402

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)
    from core.monitoring.request_log_guard import guard_request_logs
    guard_request_logs()  # no request URL or SDK request body in the migration logs (#1178)

# add your model's MetaData object here
# for 'autogenerate' support
from core.models import Base
from core.database.tls import create_app_engine, database_tls
target_metadata = Base.metadata

# Get database URL from environment variable (preferred) or config file
def get_url():
    """Get database URL from environment or alembic.ini"""
    url = app_config.DATABASE_URL
    if url:
        return url
    return config.get_main_option("sqlalchemy.url")

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


DEFAULT_LOCK_TIMEOUT_MS = 10_000


def _lock_timeout_ms() -> int:
    """PostgreSQL ``lock_timeout`` in ms from ``config.ALEMBIC_LOCK_TIMEOUT_MS`` (0 disables)."""
    configured = app_config.ALEMBIC_LOCK_TIMEOUT_MS
    raw = "" if configured is None else str(configured).strip()
    if not raw:
        return DEFAULT_LOCK_TIMEOUT_MS
    try:
        value = int(raw)
    except ValueError as err:
        raise ValueError(f"ALEMBIC_LOCK_TIMEOUT_MS must be a non-negative integer, got {raw!r}") from err
    if value < 0:
        raise ValueError(f"ALEMBIC_LOCK_TIMEOUT_MS must be non-negative, got {value}")
    return value


def _apply_postgres_lock_timeout(connection) -> None:
    """Bound DDL lock waits on PostgreSQL so rolling deploys fail fast instead of queueing traffic.

    Note: session-level ``lock_timeout`` applies to every lock wait on this connection, including
    ``CREATE INDEX CONCURRENTLY`` inside ``autocommit_block()``. Set ``ALEMBIC_LOCK_TIMEOUT_MS=0``
    as the escape hatch when an operator deliberately wants a migration to wait indefinitely.
    """
    if connection.dialect.name != "postgresql":
        return
    timeout_ms = _lock_timeout_ms()
    if timeout_ms <= 0:
        return
    connection.execute(text(f"SET lock_timeout = '{timeout_ms}ms'"))
    # Commit the session-level SET before Alembic starts per-migration transactions so the
    # connection is not left in an outer transaction block.
    connection.commit()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.

    """
    url = get_url()
    if url:
        # Use direct URL from environment, secured like every other connection to the
        # app's database (PRD-278 W3), so the migration Job connects the same way.
        connectable = create_app_engine(url, poolclass=pool.NullPool)
    else:
        # Fall back to config file
        connectable = engine_from_config(
            config.get_section(config.config_ini_section, {}),
            prefix="sqlalchemy.",
            poolclass=pool.NullPool,
            connect_args=database_tls().libpq_params(),
        )

    with connectable.connect() as connection:
        _apply_postgres_lock_timeout(connection)
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            transaction_per_migration=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
