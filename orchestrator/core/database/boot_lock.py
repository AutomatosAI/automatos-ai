"""
Single-worker bootstrap guard using PostgreSQL advisory locks.

On startup, 4 uvicorn workers all race to run seed operations.
Only the worker that acquires the advisory lock runs seeds;
the rest skip immediately.

The seeds the background boot runs after that (main's starters pass) wait for the lock
instead: another worker may hold it for its own core phase at that moment, and skipping
there would leave the boot leader's stage unfinished.

The lock is session-scoped — it auto-releases when the connection closes.
"""

import logging
import time
from contextlib import contextmanager

from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

# Unique lock ID — must not collide with other advisory locks in the system.
# 0xB007 = "BOOT" in hex-speak.
BOOT_LOCK_ID = 47111  # arbitrary fixed integer
TABLES_LOCK_ID = 47112  # database.create_tables: one worker at a time makes the missing tables


# The starters pass's wait. A core phase holds the lock for a second or two, so this is
# only reached when a worker is stuck; the next boot then runs the stage again. The pass
# takes the lock twice, and both waits fit in the 30 s compose gives a stopping backend.
STARTERS_WAIT_SECONDS = 10.0
_RETRY_SECONDS = 0.1


def _take_lock(conn, wait_seconds: float) -> bool:
    """Try the lock until it is ours or ``wait_seconds`` have passed; 0 tries once."""
    deadline = time.monotonic() + wait_seconds
    while True:
        if conn.execute(text("SELECT pg_try_advisory_lock(:lock_id)"), {"lock_id": BOOT_LOCK_ID}).scalar():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_RETRY_SECONDS)


@contextmanager
def boot_leader_lock(engine: Engine, wait_seconds: float = 0):
    """Context manager that yields True if this worker is the boot leader.

    ``wait_seconds`` is for work that must run, not be skipped, when another worker holds
    the lock. It sleeps between tries, so call it with a wait from a worker thread only.

    Usage:
        with boot_leader_lock(engine) as is_leader:
            if is_leader:
                run_seeds()
            else:
                logger.info("Another worker is seeding, skipping")
    """
    with engine.connect() as conn:
        acquired = _take_lock(conn, wait_seconds)

        if acquired:
            logger.info("Boot lock acquired — this worker will run seeds")
        elif wait_seconds:
            logger.warning("Boot lock still held by another worker after %gs — skipping seeds", wait_seconds)
        else:
            logger.info("Boot lock held by another worker — skipping seeds")

        try:
            yield acquired
        finally:
            if acquired:
                conn.execute(
                    text("SELECT pg_advisory_unlock(:lock_id)"),
                    {"lock_id": BOOT_LOCK_ID},
                )
