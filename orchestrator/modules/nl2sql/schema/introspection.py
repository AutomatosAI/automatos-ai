import logging
import re
import time
from typing import Dict, Any, List
from uuid import UUID
from decimal import Decimal
from datetime import datetime, date, time as time_of_day, timedelta

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from ..connection import build_guarded_db_connection, wrap_postgres_ssl_error

logger = logging.getLogger(__name__)


def _validate_identifier(name: str) -> str:
    """Validate SQL identifier to prevent injection."""
    if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_.]*$', name):
        raise ValueError(f"Invalid SQL identifier: {name}")
    return name


def make_json_serializable(obj):
    """Convert non-JSON-serializable types to JSON-serializable formats"""
    if isinstance(obj, Decimal):
        return float(obj)
    elif isinstance(obj, (datetime, date, time_of_day)):
        return obj.isoformat()
    elif isinstance(obj, timedelta):  # how PyMySQL returns a TIME column
        return str(obj)
    elif isinstance(obj, bytes):
        return obj.decode('utf-8', errors='ignore')
    elif isinstance(obj, UUID):
        return str(obj)
    elif isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    else:
        return obj


# F067: foreign keys read from pg_catalog, visible to any role that can see the
# table (information_schema.constraint_column_usage is owner-only). One row per
# column pair; a composite key yields its pairs in key order.
FOREIGN_KEYS_FROM_PG_CATALOG = """
    SELECT src_ns.nspname  AS table_schema,
           src.relname     AS table_name,
           src_att.attname AS column_name,
           tgt_ns.nspname  AS foreign_table_schema,
           tgt.relname     AS foreign_table_name,
           tgt_att.attname AS foreign_column_name
    FROM pg_catalog.pg_constraint AS con
    JOIN pg_catalog.pg_class      AS src    ON src.oid = con.conrelid
    JOIN pg_catalog.pg_namespace  AS src_ns ON src_ns.oid = src.relnamespace
    JOIN pg_catalog.pg_class      AS tgt    ON tgt.oid = con.confrelid
    JOIN pg_catalog.pg_namespace  AS tgt_ns ON tgt_ns.oid = tgt.relnamespace
    CROSS JOIN LATERAL unnest(con.conkey, con.confkey)
         WITH ORDINALITY AS k(src_attnum, tgt_attnum, ord)
    JOIN pg_catalog.pg_attribute  AS src_att
      ON src_att.attrelid = con.conrelid  AND src_att.attnum = k.src_attnum
    JOIN pg_catalog.pg_attribute  AS tgt_att
      ON tgt_att.attrelid = con.confrelid AND tgt_att.attnum = k.tgt_attnum
    WHERE con.contype = 'f'
      AND src_ns.nspname NOT IN ('pg_catalog', 'information_schema')
    ORDER BY src_ns.nspname, src.relname, con.conname, k.ord
"""


class DatabaseIntrospectionService:
    """
    PRD-21: Schema Introspection (MVP)
    - Supports Postgres and MySQL via SQLAlchemy URLs constructed from credential dict
    - Returns schema metadata JSON-serializable dict
    """

    def __init__(self, credential: Dict[str, Any], dialect: str = "postgres"):
        self.credential = credential
        self.dialect = dialect
        self.engine = self._create_engine()

    def _create_engine(self):
        conn_spec = build_guarded_db_connection(self.credential, self.dialect)
        return create_engine(
            conn_spec.url,
            connect_args=conn_spec.connect_args,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
        )

    def introspect(self, include_samples: bool = True, sample_limit: int = 5) -> Dict[str, Any]:
        started = time.time()
        metadata: Dict[str, Any] = {
            "database": {"engine": self.dialect},
            "tables": [],
            "relationships": [],
            "stats": {}
        }

        try:
            conn_cm = self.engine.connect()
        except Exception as err:  # noqa: BLE001
            ssl_err = wrap_postgres_ssl_error(err, self.credential, self.dialect)
            if ssl_err is not None:
                raise ssl_err from err
            raise
        with conn_cm as conn:
            if self.dialect == "postgres":
                tables = conn.execute(text(
                    """
                    SELECT table_schema, table_name
                    FROM information_schema.tables
                    WHERE table_schema NOT IN ('pg_catalog','information_schema')
                    ORDER BY table_schema, table_name
                    """
                )).fetchall()

                for schema, table in tables:
                    # Columns
                    cols = conn.execute(text(
                        """
                        SELECT column_name, data_type, is_nullable, column_default
                        FROM information_schema.columns
                        WHERE table_schema = :schema AND table_name = :table
                        ORDER BY ordinal_position
                        """
                    ), {"schema": schema, "table": table}).fetchall()

                    columns: List[Dict[str, Any]] = []
                    for col_name, data_type, is_nullable, column_default in cols:
                        col: Dict[str, Any] = {
                            "name": col_name,
                            "type": data_type,
                            "nullable": (is_nullable == "YES"),
                            "default": column_default
                        }
                        if include_samples:
                            data_type_lower = (data_type or "").lower()
                            if "json" in data_type_lower or "array" in data_type_lower:
                                col["samples"] = []
                            else:
                                try:
                                    sample_sql = text(f'SELECT DISTINCT "{_validate_identifier(col_name)}" FROM "{_validate_identifier(schema)}"."{_validate_identifier(table)}" WHERE "{_validate_identifier(col_name)}" IS NOT NULL LIMIT :lim')
                                    samples = conn.execute(sample_sql, {"lim": sample_limit}).fetchall()
                                    col["samples"] = [make_json_serializable(r[0]) for r in samples]
                                except SQLAlchemyError:
                                    logger.warning(
                                        f"Failed to sample column {col_name} in {table}",
                                        exc_info=True
                                    )
                                    col["samples"] = []
                                    try:
                                        conn.rollback()
                                    except SQLAlchemyError:
                                        logger.debug("Rollback failed or unnecessary", exc_info=True)
                        # Always append the column regardless of sampling success
                        columns.append(col)
                    # Row count
                    try:
                        cnt = conn.execute(text(f'SELECT COUNT(*) FROM "{_validate_identifier(schema)}"."{_validate_identifier(table)}"'))
                        row_count = cnt.scalar() or 0
                    except SQLAlchemyError:
                        logger.warning(
                            f"Failed to count rows in {schema}.{table}",
                            exc_info=True
                        )
                        try:
                            conn.rollback()
                        except SQLAlchemyError:
                            logger.debug("Rollback failed or unnecessary", exc_info=True)
                        row_count = 0

                    metadata["tables"].append({
                        "name": table,
                        "schema": schema,
                        "row_count": row_count,
                        "columns": columns
                    })

                # Foreign keys — from pg_catalog, not information_schema.
                #
                # F067: information_schema.constraint_column_usage shows a
                # constraint only to the OWNER of the table, so a least-
                # privilege, read-only role — the secure way to connect — found
                # 0 relationships (probe 2026-09-22: 4 as owner, 0 as reader, 4
                # via pg_constraint) and every join path was stripped from the
                # schema the model reasons over. pg_constraint is readable by
                # any role that can see the table.
                #
                # It also pairs a COMPOSITE key's columns by position
                # (conkey[i] <-> confkey[i]); joining key_column_usage to
                # constraint_column_usage on the constraint name alone gave the
                # cartesian product of the two column lists.
                fks = conn.execute(text(FOREIGN_KEYS_FROM_PG_CATALOG)).fetchall()

                for row in fks:
                    (schema, table, column, f_schema, f_table, f_column) = row
                    metadata["relationships"].append({
                        "from_table": table,
                        "from_column": column,
                        "to_table": f_table,
                        "to_column": f_column,
                        "type": "many_to_one"
                    })

            elif self.dialect == "mysql":
                # Similar MySQL queries (using information_schema)
                tables = conn.execute(text(
                    """
                    SELECT table_schema, table_name
                    FROM information_schema.tables
                    WHERE table_schema = DATABASE()
                    ORDER BY table_name
                    """
                )).fetchall()

                for schema, table in tables:
                    cols = conn.execute(text(
                        """
                        SELECT column_name, data_type, is_nullable, column_default
                        FROM information_schema.columns
                        WHERE table_schema = DATABASE() AND table_name = :table
                        ORDER BY ordinal_position
                        """
                    ), {"table": table}).fetchall()

                    columns: List[Dict[str, Any]] = []
                    for col_name, data_type, is_nullable, column_default in cols:
                        col: Dict[str, Any] = {
                            "name": col_name,
                            "type": data_type,
                            "nullable": (is_nullable == "YES"),
                            "default": column_default
                        }
                        if include_samples:
                            data_type_lower = (data_type or "").lower()
                            if "json" in data_type_lower or "array" in data_type_lower:
                                col["samples"] = []
                                columns.append(col)
                                continue
                            try:
                                sample_sql = text(f"SELECT DISTINCT `{_validate_identifier(col_name)}` FROM `{_validate_identifier(table)}` WHERE `{_validate_identifier(col_name)}` IS NOT NULL LIMIT :lim")
                                samples = conn.execute(sample_sql, {"lim": sample_limit}).fetchall()
                                col["samples"] = [r[0] for r in samples]
                            except (SQLAlchemyError, ValueError):  # ValueError: a name _validate_identifier refuses
                                try:
                                    conn.rollback()
                                except SQLAlchemyError:
                                    pass
                                col["samples"] = []
                        columns.append(col)

                    try:
                        cnt = conn.execute(text(f"SELECT COUNT(*) FROM `{_validate_identifier(table)}`"))
                        row_count = cnt.scalar() or 0
                    except (SQLAlchemyError, ValueError):  # ValueError: a name _validate_identifier refuses
                        try:
                            conn.rollback()
                        except SQLAlchemyError:
                            pass
                        row_count = 0

                    metadata["tables"].append({
                        "name": table,
                        "schema": schema,
                        "row_count": row_count,
                        "columns": columns
                    })

                fks = conn.execute(text(
                    """
                    SELECT k.table_name, k.column_name, k.referenced_table_name, k.referenced_column_name
                    FROM information_schema.key_column_usage k
                    WHERE k.referenced_table_name IS NOT NULL AND k.table_schema = DATABASE()
                    """
                )).fetchall()

                for table, column, f_table, f_column in fks:
                    metadata["relationships"].append({
                        "from_table": table,
                        "from_column": column,
                        "to_table": f_table,
                        "to_column": f_column,
                        "type": "many_to_one"
                    })

        metadata["stats"]["introspection_ms"] = int((time.time() - started) * 1000)
        return make_json_serializable(metadata)

