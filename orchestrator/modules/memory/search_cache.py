"""The cached long-term memory searches, shared by every API worker through Redis.

A cached answer is right only until a memory of its workspace is added, changed or deleted, in any
worker. So each workspace has a version in Redis, a random token, and a cached answer carries the
version it was made under:

- a search reads its cached answer and the version in one call, and uses the answer only when the two
  agree;
- a write to the durable store gives the workspace a new version once it is done
  (``forgets_cached_searches`` on the store's writes), so every answer made before it stops counting.
  Nothing is listed or deleted: the old answers expire;
- the version is read BEFORE the search, so an answer found while a write was landing is kept under the
  old version and never read again.

A workspace with no version (none written yet, or Redis dropped it) gets a new one, which no stored answer
carries. When Redis is off or does not answer, nothing is read from the cache or put in it.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

Rows = List[Dict[str, Any]]
Write = Callable[..., Awaitable[Any]]

# How long a workspace's version is kept with no write. Losing one only costs a fresh search.
VERSION_TTL_SECONDS = 24 * 60 * 60
# Namespaces no cached search reads: the daily log and the mirror of the short-term rows. Every chat turn
# writes to them, and that must not throw the workspace's cached searches away.
NEVER_SEARCHED_SCOPES = frozenset({"daily", "l2"})


@dataclass(frozen=True)
class CacheRead:
    """What the cache holds for a search: ``rows`` (None: nothing usable), and the ``version`` to keep a
    fresh answer under (None: do not keep it)."""

    rows: Optional[Rows] = None
    version: Optional[str] = None


def version_key(workspace_id: Any) -> str:
    """The Redis key of a workspace's version."""
    return f"mem:searches:{workspace_id}"


def _rows_of(raw: Optional[str], version: Optional[str]) -> Optional[Rows]:
    entry = json.loads(raw) if raw and version else None
    if not isinstance(entry, dict) or entry.get("version") != version:
        return None
    return entry.get("rows")


def _read(conn: Any, workspace_id: Any, key: str) -> CacheRead:
    own = version_key(workspace_id)
    raw, version = conn.mget([key, own])
    if version is None:
        conn.set(own, uuid.uuid4().hex, ex=VERSION_TTL_SECONDS, nx=True)
        version = conn.get(own)
    return CacheRead(rows=_rows_of(raw, version), version=version)


async def read(redis_client: Any, workspace_id: Any, key: str) -> CacheRead:
    """The cached answer under ``key`` when no memory of the workspace has changed since it was made."""
    if redis_client is None:
        return CacheRead()
    try:
        return await asyncio.to_thread(lambda: _read(redis_client.get_redis(), workspace_id, key))
    except Exception:  # noqa: BLE001 — a cache that cannot be read is a miss: the store is searched instead
        logger.exception("[memory-cache] cached search not read for workspace %s", workspace_id)
        return CacheRead()


async def keep(redis_client: Any, key: str, version: Optional[str], rows: Rows) -> None:
    """Keep a search's answer under the version read before it was made."""
    from config import config

    if redis_client is None or version is None:
        return
    try:
        entry = json.dumps({"version": version, "rows": list(rows)})
        await asyncio.to_thread(
            lambda: redis_client.get_redis().setex(key, config.MEMORY_CACHE_TTL_SECONDS, entry))
    except Exception:  # noqa: BLE001 — the caller has its answer; the next search asks the store again
        logger.exception("[memory-cache] search not kept in the cache")


async def forget(workspace_id: Any) -> None:
    """Stop using every search cached for the workspace so far, in every worker."""
    from core.redis.client import get_redis_client

    redis_client = get_redis_client()
    if redis_client is None:
        return
    version = uuid.uuid4().hex
    try:
        await asyncio.to_thread(
            lambda: redis_client.get_redis().set(version_key(workspace_id), version, ex=VERSION_TTL_SECONDS))
    except Exception:  # noqa: BLE001 — the memory write itself is done; its answer must not become a failure
        logger.exception("[memory-cache] workspace %s keeps its cached searches until they expire", workspace_id)


def _workspace_searched(arguments: Dict[str, Any]) -> Optional[str]:
    """The workspace whose cached searches a store write may change; None when no cached search reads it.
    A write names a namespace (``mem:{workspace}[:scope…]``) or, for a whole workspace, its id."""
    namespace = arguments.get("user_id")
    if namespace is None:
        return str(arguments["workspace_id"])
    root, _, rest = str(namespace).partition(":")
    workspace_id, _, scope = rest.partition(":")
    searched = root == "mem" and scope.partition(":")[0] not in NEVER_SEARCHED_SCOPES
    return workspace_id if searched and workspace_id else None


def forgets_cached_searches(write: Write) -> Write:
    """Wrap a write of the durable store: once it is done, the workspace's cached searches no longer count.
    Also when it fails: a write that timed out may have landed."""
    signature = inspect.signature(write)

    @functools.wraps(write)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        arguments = signature.bind(*args, **kwargs).arguments
        workspace_id = _workspace_searched(arguments) if arguments["self"].enabled else None
        try:
            return await write(*args, **kwargs)
        finally:
            if workspace_id:
                await forget(workspace_id)

    return wrapped
