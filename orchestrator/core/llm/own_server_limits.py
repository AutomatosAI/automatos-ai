"""The limits on a call to a workspace's own model server on a shared install (PRD-285 §5.12).

On ``saas`` and ``enterprise`` the API calls a server a workspace chose, through the pinned client
(``core.security.pinned_http``). There, and only there, each call is held to:

- a total time limit and a size limit per answer (``OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS``,
  ``OWN_MODEL_WORKSPACE_CALL_MAX_BYTES``), counted where the answer's bytes are read;
- at most ``OWN_MODEL_WORKSPACE_CALLS_PER_ADDRESS`` calls in flight to one address; one more is
  refused at once, so no thread waits for a slot;
- a thread pool of its own (``OWN_MODEL_WORKSPACE_CALL_THREADS`` threads, :func:`call_pool`), so these
  calls never hold a thread of the default executor every other provider call shares.

The key check, the Test button and the "models on your server" list ask the same server for a short
list: they use small time and size limits of their own (``CHECK_MAX_SECONDS``, ``CHECK_MAX_BYTES``),
and the list shows at most ``MAX_LISTED_MODELS`` models.

On ``local`` nothing here applies, the install's own address (``OWN_MODEL_BASE_URL``) is never
limited, and Azure's pinned calls are held to none of it.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from config import config
from core.security.pinned_http import CallLimits

# The key check, the Test button and the models list: a short list, so small limits.
CHECK_MAX_SECONDS = 30.0
CHECK_MAX_BYTES = 4 * 1024 * 1024
# The most models the "models on your server" list shows.
MAX_LISTED_MODELS = 500
POOL_THREAD_PREFIX = "own-model-call"

_POOL_LOCK = threading.Lock()
_POOL: Optional[ThreadPoolExecutor] = None


def workspace_call_limits() -> CallLimits:
    """The limits on a model call to a workspace's own server (the settings, read now)."""
    return CallLimits(max_seconds=float(config.OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS),
                      max_bytes=int(config.OWN_MODEL_WORKSPACE_CALL_MAX_BYTES),
                      per_address=int(config.OWN_MODEL_WORKSPACE_CALLS_PER_ADDRESS))


def check_limits() -> CallLimits:
    """The limits on the key check, the Test button and the models list: small time and size limits of
    their own, and the same calls-in-flight limit per address as a model call."""
    return CallLimits(max_seconds=CHECK_MAX_SECONDS, max_bytes=CHECK_MAX_BYTES,
                      per_address=int(config.OWN_MODEL_WORKSPACE_CALLS_PER_ADDRESS))


def call_pool() -> ThreadPoolExecutor:
    """The bounded thread pool a call to a workspace's own server runs on, made on first use with
    ``OWN_MODEL_WORKSPACE_CALL_THREADS`` threads."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max_workers=int(config.OWN_MODEL_WORKSPACE_CALL_THREADS),
                                       thread_name_prefix=POOL_THREAD_PREFIX)
        return _POOL


__all__ = ["CHECK_MAX_BYTES", "CHECK_MAX_SECONDS", "MAX_LISTED_MODELS", "call_pool", "check_limits",
           "workspace_call_limits"]
