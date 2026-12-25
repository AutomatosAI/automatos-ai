"""The worker's database writes: a task's lifecycle in ``task_executions``.

PRD-262 US-044 took SQLAlchemy (27.7 MB installed) out of the worker image for
a single UPDATE. It runs through psycopg2, which the worker already installs,
and main.py calls it with ``asyncio.to_thread``: the synchronous write used to run
on the event loop that also serves the health, canvas and file routes.

The statement is fixed text with bound ``%(name)s`` parameters. A column the
status change does not touch keeps its value, as the SET list built per call did
before: ``started_at`` moves only when the task starts running, ``completed_at``
only when it finishes, and ``error_message`` only when there is an error.

A failed write never fails the task. Redis carries the status the platform polls;
this row is the durable record, and a failure is logged.

A worker that is killed part-way through a task (a clone still running when its stop time is up, a
crash) writes no end for it. The worker that starts next fails the rows left ``running``: one worker
process runs per volume (main.py), and the new one starts after the old one has gone.
"""

from __future__ import annotations

import logging
import re
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional

import psycopg2

logger = logging.getLogger("workspace-worker")

# The statuses a task ends in: each stamps completed_at.
FINISHED_STATUSES = frozenset({"completed", "failed", "timed_out", "cancelled"})
# The write runs in a thread, but an unreachable database must not hold that
# thread for libpq's default, which is to wait forever.
CONNECT_TIMEOUT_SECONDS = 10
# What a refused write raises: any psycopg2 error, and the ValueError psycopg2 raises
# before sending when a string parameter holds a NUL byte (an error message taken from
# a command's binary output) or cannot be encoded for the connection. The SQLAlchemy
# write this replaced caught every exception, so neither may fail the task now.
REFUSED_WRITES = (psycopg2.Error, ValueError)
# SQLAlchemy's dialect+driver scheme (``postgresql+psycopg2://``), which libpq rejects.
_DRIVER_SCHEME = re.compile(r"^postgres(?:ql)?\+[A-Za-z0-9_]+://")

UPDATE_TASK_EXECUTION = """
UPDATE task_executions
   SET status = %(status)s,
       worker_id = %(worker_id)s,
       started_at = CASE WHEN %(started)s THEN %(now)s ELSE started_at END,
       completed_at = CASE WHEN %(finished)s THEN %(now)s ELSE completed_at END,
       error_message = COALESCE(%(error)s, error_message)
 WHERE id = %(task_id)s
"""

LEFT_RUNNING = "The worker stopped before this task ended. Start it again."
FAIL_TASKS_LEFT_RUNNING = """
UPDATE task_executions
   SET status = 'failed', completed_at = %(now)s, error_message = %(error)s
 WHERE status = 'running'
"""


def libpq_dsn(database_url: str) -> str:
    """``database_url`` as libpq takes it: ``postgresql+psycopg2://…`` becomes ``postgresql://…``.

    Everything after the scheme (credentials, host, database, query) is unchanged.
    """
    return _DRIVER_SCHEME.sub("postgresql://", database_url.strip(), count=1)


def update_parameters(
    task_id: str, status: str, worker_id: str, error: Optional[str], now: datetime
) -> Dict[str, Any]:
    """The bound parameters of ``UPDATE_TASK_EXECUTION`` for one status change."""
    return {
        "task_id": task_id,
        "status": status,
        "worker_id": worker_id,
        "started": status == "running",
        "finished": status in FINISHED_STATUSES,
        "now": now,
        "error": error or None,
    }


def record_task_status(
    database_url: str, task_id: str, status: str, worker_id: str, error: Optional[str] = None,
    tls: Optional[Mapping[str, str]] = None,
) -> bool:
    """Write one status change to ``task_executions``. False, logged, when the write fails.

    Synchronous and blocking: main.py runs it in a thread. The connection lasts
    for this one statement, so no connection is shared between threads. ``tls`` is
    libpq's ``sslmode`` and ``sslrootcert``, with ``gssencmode=disable`` for a mode that
    checks a certificate (worker_config.database_tls_params), which win over the same keys
    in the address; libpq checks the server's certificate for verify-ca and verify-full,
    and its host name for verify-full (PRD-278 W3).
    """
    params = update_parameters(task_id, status, worker_id, error, datetime.now(timezone.utc))
    try:
        _write(database_url, UPDATE_TASK_EXECUTION, params, tls)
    except REFUSED_WRITES:
        logger.exception("DB update failed for task %s (%s)", task_id[:8], status)
        return False
    return True


def fail_tasks_left_running(database_url: str, tls: Optional[Mapping[str, str]] = None) -> int:
    """Fail every task a stopped worker left ``running``, before this one takes its first. How many; 0,
    logged, when the write fails. Synchronous and blocking, with ``tls`` as ``record_task_status`` takes it."""
    params = {"now": datetime.now(timezone.utc), "error": LEFT_RUNNING}
    try:
        return _write(database_url, FAIL_TASKS_LEFT_RUNNING, params, tls)
    except REFUSED_WRITES:
        logger.exception("The tasks a stopped worker left running could not be failed")
        return 0


def _write(database_url: str, statement: str, params: Mapping[str, Any], tls: Optional[Mapping[str, str]]) -> int:
    """Run one statement on a connection of its own; how many rows it changed."""
    dsn = libpq_dsn(database_url)
    with closing(psycopg2.connect(dsn, connect_timeout=CONNECT_TIMEOUT_SECONDS, **(tls or {}))) as conn:
        with conn, conn.cursor() as cursor:  # commits on success, rolls back on error
            cursor.execute(statement, params)
            return cursor.rowcount
