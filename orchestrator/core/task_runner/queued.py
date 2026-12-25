"""The queued backend: an install with a workspace worker, which reads its work from Redis.

The runner holds the Redis client that work is queued with. ``api.workspace_github`` writes the worker's own queue
(``workspace:tasks:*``) through it. The worker runs no workflow, so ``execute-advanced`` refuses one with
``NOT_RUN_HERE``.
"""

from __future__ import annotations

import logging

from config import config
from core.redis.connection import (
    RedisTarget,
    new_async_client,
    redis_target_from_host_settings,
    redis_target_from_url_or_host_settings,
)

logger = logging.getLogger(__name__)

NOT_RUN_HERE = "This install cannot run workflows. Start a Mission instead."


def _queue_target() -> RedisTarget:
    """Where the queue's client connects.

    ``REDIS_URL`` when it is set, with the database its path names. Otherwise the
    host settings with ``REDIS_DB``, as the queue always read them. A malformed
    ``REDIS_URL`` is logged and the host settings are used, as they were before the
    queue read ``REDIS_URL`` at all, so a bad address never stops the runner.
    """
    db = int(config.REDIS_DB or "0")
    try:
        return redis_target_from_url_or_host_settings(db)
    except ValueError as exc:
        # Never the address or the error's text: either can hold part of a password.
        logger.error(
            "QueuedTaskRunner: REDIS_URL is not a usable Redis address (%s); "
            "using REDIS_HOST/REDIS_PORT instead",
            type(exc).__name__,
        )
        return redis_target_from_host_settings(db)


class QueuedTaskRunner:
    """The workspace worker's side of an install.

    Configuration (``_queue_target``): the ``REDIS_URL`` setting when it is set;
    otherwise ``REDIS_HOST`` (127.0.0.1), ``REDIS_PORT`` (6379), ``REDIS_PASSWORD``,
    ``REDIS_DB`` (0) and ``REDIS_TLS``.
    """

    backend_name = "queued"

    def __init__(self) -> None:
        target = _queue_target()
        self._aredis = new_async_client(target, decode_responses=True)
        logger.info("QueuedTaskRunner initialized (redis=%s)", target.describe())
