"""One stage of an ingestion's own connection to the application's database."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, Iterator

import psycopg2

from core.database.tls import database_tls

logger = logging.getLogger(__name__)


@contextmanager
def own_connection(db_config: Dict[str, Any]) -> Iterator[Any]:
    """A psycopg2 connection for the block, closed after it. The block commits what it means to keep;
    one that raises has the rest rolled back. Opened and used in one thread: never pass it on."""
    conn = psycopg2.connect(**database_tls().with_libpq_params(db_config))
    try:
        yield conn
    except BaseException:
        _roll_back(conn)
        raise
    finally:
        conn.close()


def _roll_back(conn: Any) -> None:
    try:
        conn.rollback()
    except Exception:  # noqa: BLE001 -- logged; the failure on its way out is the one to report
        logger.exception("Rollback failed on an ingestion's connection")


__all__ = ["own_connection"]
