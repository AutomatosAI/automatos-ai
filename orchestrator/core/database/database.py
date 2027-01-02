"""
Database Configuration and Session Management
============================================

Database setup, connection management, and session handling for Automatos AI.

(PRD-142 W3-S5 / G7) The redundant ``load_dotenv()`` that used to live at the
top of this module is gone — importing ``config`` loads ``.env`` exactly once,
so the duplicate call only fought back over already-set values.
"""

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager
import logging

from config import config
from core.database.base import Base
from core.database.boot_lock import TABLES_LOCK_ID
from core.database.tls import create_app_engine, database_tls, main_engine_url

logger = logging.getLogger(__name__)

# PRD-18: Database configuration - Try credential system first, fallback to environment variables
def get_database_url() -> str:
    """
    Get database URL from credential system or environment variables.
    Tries credential system first for secure credential management.
    """
    try:
        from core.credentials.resolver import get_credential_resolver
        resolver = get_credential_resolver()
        params = resolver.get_postgres_connection_params()
        
        # Build connection string from credential
        return (
            f"postgresql://{params['user']}:{params['password']}@"
            f"{params['host']}:{params['port']}/{params['database']}"
        )
    except Exception as e:
        # Fallback to environment variables (transition period)
        logger.warning(f"Using environment variables for database (credential system not available): {e}")
        
        # Try DATABASE_URL first (Heroku, Railway, etc.)
        database_url = config.DATABASE_URL
        if database_url:
            return database_url

        # Build from individual env vars - NO HARDCODED DEFAULTS!
        user = config.POSTGRES_USER
        password = config.POSTGRES_PASSWORD
        host = config.POSTGRES_HOST
        port = config.POSTGRES_PORT
        database = config.POSTGRES_DB
        
        if not all([user, password, host, port, database]):
            missing = []
            if not user: missing.append("POSTGRES_USER")
            if not password: missing.append("POSTGRES_PASSWORD")
            if not host: missing.append("POSTGRES_HOST")
            if not port: missing.append("POSTGRES_PORT")
            if not database: missing.append("POSTGRES_DB")
            
            raise ValueError(
                f"Database credentials not configured. Missing from .env: {', '.join(missing)}. "
                f"Either set these environment variables or configure 'development_db' credential in database."
            )
        
        return f"postgresql://{user}:{password}@{host}:{port}/{database}"

# PRD-278 W3: DATABASE_SSLMODE and DATABASE_SSLROOTCERT, when set, reach the engine through
# connect_args. Unset, production keeps sslmode=require when the address names none.
DATABASE_URL = main_engine_url(get_database_url(), config.ENVIRONMENT, database_tls())

# Create PostgreSQL engine with connection pooling
engine = create_app_engine(
    DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    pool_recycle=3600,  # Recycle connections every hour
    pool_timeout=30,    # Wait up to 30 seconds for a connection
    echo=config.SQL_DEBUG
)

# Session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# F105-B: the listeners that tell a read-only transaction from one that wrote,
# registered before any session begins (release_if_read_only relies on them).
from core.database import read_release  # noqa: E402,F401

# F458: when a checkout leaves the pool full, one WARNING names who holds it
# (core/database/pool_watch.py; DB_POOL_FULL_LOG_SECONDS=0 attaches nothing).
from core.database import pool_watch  # noqa: E402

pool_holders = pool_watch.watch(engine)

# How long a start waits for another worker to make the missing tables before it fails the stage.
TABLES_LOCK_WAIT = "60s"


def _missing_tables(conn: Connection) -> set[str]:
    """The models' tables the database does not have."""
    inspector = inspect(conn)
    there: dict = {}
    for schema in {table.schema for table in Base.metadata.tables.values()}:
        there[schema] = set(inspector.get_table_names(schema=schema))
    return {key for key, table in Base.metadata.tables.items() if table.name not in there[table.schema]}


def _wait_for_a_turn(conn: Connection) -> None:
    """Take the lock the workers make tables under, until ``conn``'s transaction ends. The limit is on this wait
    alone: the statements after it keep the connection's own ``lock_timeout``."""
    usual = conn.execute(text("SELECT current_setting('lock_timeout')")).scalar()
    for_this_transaction = text("SELECT set_config('lock_timeout', :limit, true)")
    conn.execute(for_this_transaction, {"limit": TABLES_LOCK_WAIT})
    conn.execute(text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": TABLES_LOCK_ID})
    conn.execute(for_this_transaction, {"limit": usual})


def create_tables():
    """Create the tables the database does not have yet.

    Every worker runs this as it starts. ``create_all`` looks for each table and then makes
    it, so workers on a new database made the same one at once and all but one failed. They
    take turns now: one makes the tables, and the next finds them there. With nothing missing,
    which is every later start, no worker waits for another.
    """
    try:
        with engine.begin() as conn:
            if _missing_tables(conn):
                if conn.dialect.name == "postgresql":
                    _wait_for_a_turn(conn)
                Base.metadata.create_all(bind=conn)
        logger.info("Database tables created successfully")
    except Exception as e:
        logger.error(f"Error creating database tables: {e}")
        raise

def get_db() -> Session:
    """Dependency to get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        # Roll back any transaction the handler left open before returning the
        # connection to the pool, so it is never 'idle in transaction' (holds
        # row locks, blocks DDL). After a handler that committed, this is a
        # no-op. Aligns with the get_db_session() pattern below.
        db.rollback()
        db.close()

@contextmanager
def get_db_session():
    """Context manager for database sessions"""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Database session error: {e}")
        raise
    finally:
        db.close()

def end_open_transaction(db: Session) -> None:
    """Commit to end the session's open transaction before a long ``await``.

    SQLAlchemy opens a transaction on the first query and holds it until the
    next commit/rollback. A long-lived session that issues a SELECT and then
    awaits an LLM call (or an ``asyncio.gather`` of agent coroutines) leaves its
    backing connection 'idle in transaction' for the whole await — holding row
    locks and blocking DDL (PRD-135: a 9-hour idle SELECT on ``agents`` once
    wedged a migration).

    Call this immediately before such an await so the connection sits idle, not
    idle-in-transaction. Any pending writes are flushed and committed at that
    point, so the write boundary becomes incremental rather than one commit at
    the end of the tick — a deliberate atomicity trade for connection safety.
    """
    db.commit()

def init_database():
    """Initialize database with default data"""
    try:
        create_tables()
        
        with get_db_session() as db:
            # Initialize default data here
            pass
            
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Error initializing database: {e}")
        raise


# PRD-313: the listeners that record a change to a watched table in the change's own transaction. Last,
# because the audit writer they import reads this module.
from core.workspaces import audit_capture  # noqa: E402,F401
