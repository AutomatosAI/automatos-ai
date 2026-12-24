"""One worker at a time changes a workspace's stored Knowledge Graph.

A build, an update or an import reads the whole stored graph, changes its copy and stores the whole graph again. Two of
them at once, in two workers, would each store a graph without the other's change, so what one added or took out would
be lost. Each takes its turn from the read to the last write (``in_its_turn``); a model's reading of the documents,
which takes minutes, stays outside it.

The turn is a Postgres session advisory lock on a connection of its own, committed at once so that the connection waits
idle, never idle in a transaction. It ends with the block, and with the connection when the process dies. While another
worker holds the turn, this one asks again every ``_ASK_AGAIN_SECONDS`` and holds no connection in between.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional

from sqlalchemy import text

logger = logging.getLogger(__name__)

# The turns' key space in the database ('kgrf'), apart from every other advisory lock.
GRAPH_LOCK_NAMESPACE = 0x6B677266
_TRY_LOCK = text("SELECT pg_try_advisory_lock(:namespace, hashtext(:key))")
_UNLOCK = text("SELECT pg_advisory_unlock(:namespace, hashtext(:key))")
_ASK_AGAIN_SECONDS = 1.0


def _try_lock(params: Dict[str, Any]) -> Optional[Any]:
    """The connection that now holds the lock, or None when another holds it."""
    from core.database.database import engine

    conn = engine.connect()
    try:
        held = bool(conn.execute(_TRY_LOCK, params).scalar())
        conn.commit()
    except Exception:
        logger.exception("Asking for the turn to change the Knowledge Graph of workspace %s failed", params["key"])
        conn.invalidate()  # it may hold the lock
        conn.close()
        raise
    if held:
        return conn
    conn.close()
    return None


def _give_back(conn: Any, params: Dict[str, Any]) -> None:
    """Release the lock; when that fails, drop the connection (which releases it), so that the pool never hands out
    one that still holds it."""
    try:
        conn.execute(_UNLOCK, params)
        conn.commit()
    except Exception:  # noqa: BLE001 -- logged; the change is stored, and the dropped connection ends the turn
        logger.exception("Ending the turn on workspace %s's Knowledge Graph failed; dropping its connection", params["key"])
        conn.invalidate()
    finally:
        conn.close()


async def _ask(params: Dict[str, Any]) -> Optional[Any]:
    """``_try_lock`` in a thread. When the caller is cancelled meanwhile, a lock the thread still takes is given back."""
    asking = asyncio.get_running_loop().run_in_executor(None, _try_lock, params)
    try:
        return await asyncio.shield(asking)
    except asyncio.CancelledError:
        asking.add_done_callback(functools.partial(_give_back_unused, params))
        raise


def _give_back_unused(params: Dict[str, Any], asked: "asyncio.Future[Optional[Any]]") -> None:
    if asked.cancelled() or asked.exception() is not None:  # nothing was taken; _try_lock logged why
        return
    conn = asked.result()
    if conn is not None:
        asyncio.get_running_loop().run_in_executor(None, _give_back, conn, params)


@asynccontextmanager
async def turn_to_change(workspace_id: Any) -> AsyncIterator[None]:
    """Hold the turn to change the workspace's stored graph, waiting while another worker has it. Never taken twice by
    one change: the second would wait for the first."""
    params = {"namespace": GRAPH_LOCK_NAMESPACE, "key": str(workspace_id)}
    while (conn := await _ask(params)) is None:
        await asyncio.sleep(_ASK_AGAIN_SECONDS)
    try:
        yield
    finally:
        # Shielded: a cancelled build still ends its turn.
        await asyncio.shield(asyncio.get_running_loop().run_in_executor(None, _give_back, conn, params))


def in_its_turn(change: Callable[..., Awaitable[Dict[str, Any]]]) -> Callable[..., Awaitable[Dict[str, Any]]]:
    """Wrap a ``GraphifyService`` method that reads, changes and stores the graph of its ``workspace_id``."""
    @functools.wraps(change)
    async def wrapped(self: Any, workspace_id: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        async with turn_to_change(workspace_id):
            return await change(self, workspace_id, *args, **kwargs)
    return wrapped


__all__ = ["GRAPH_LOCK_NAMESPACE", "in_its_turn", "turn_to_change"]
