"""The limits on a call to a workspace's own model server on a shared install (PRD-285 §5.12).

On ``saas`` and ``enterprise`` the API calls a server a workspace chose, through the pinned client
(``core.security.pinned_http``). There, and only there, each call is held to:

- a total time limit for the whole exchange and a size limit per answer
  (``OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS``, ``OWN_MODEL_WORKSPACE_CALL_MAX_BYTES``);
- at most ``OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT`` calls in flight for one workspace, whatever addresses
  it calls, and never more than a quarter of the pool (:func:`in_flight_per_workspace`); one more is
  refused at once, so no thread waits for a slot;
- a thread pool of its own (``OWN_MODEL_WORKSPACE_CALL_THREADS`` threads, :func:`call_pool`), so these
  calls never hold a thread of the pool every other provider call shares (``clients/call_pool.py``);
- one try: the SDK client over that transport is built with no retries.

The key check, the Test button and the "models on your server" list ask the same server for a short
list: they use small time and size limits of their own (``CHECK_MAX_SECONDS``, ``CHECK_MAX_BYTES``),
counted against the same workspace, and the list shows at most ``MAX_LISTED_MODELS`` models. The key
check and the Test button name their workspace with :func:`checks_for`.

On ``local`` nothing here applies, and the install's own address (``OWN_MODEL_BASE_URL``) is never
limited. Azure's pinned model calls are held to none of it; the key check of a key's own Azure endpoint
is held to the check's limits (``key_check._check_azure``, PRD-287).
"""
from __future__ import annotations

import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Iterator, Optional

from config import config
from core.security.call_limits import CallLimits

# The key check, the Test button and the models list: a short list, so small limits.
CHECK_MAX_SECONDS = 30.0
CHECK_MAX_BYTES = 4 * 1024 * 1024
# The most models the "models on your server" list shows.
MAX_LISTED_MODELS = 500
POOL_THREAD_PREFIX = "own-model-call"
# One workspace's calls in flight are at most this share of the pool's threads (1/4).
POOL_SHARE_PER_WORKSPACE = 4

_POOL_LOCK = threading.Lock()
_POOL: Optional[ThreadPoolExecutor] = None
_CHECKING_FOR: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "own_server_check_workspace", default=None)


def in_flight_per_workspace() -> int:
    """The calls one workspace may have in flight: the setting, held to a quarter of the pool (at least one)."""
    share = max(1, int(config.OWN_MODEL_WORKSPACE_CALL_THREADS) // POOL_SHARE_PER_WORKSPACE)
    return min(int(config.OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT), share)


def workspace_call_limits(owner: Optional[str] = None) -> CallLimits:
    """The limits on a model call to a workspace's own server (the settings, read now), counted for
    ``owner`` (the workspace the address belongs to; None: counted by address)."""
    return CallLimits(max_seconds=float(config.OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS),
                      max_bytes=int(config.OWN_MODEL_WORKSPACE_CALL_MAX_BYTES),
                      in_flight=in_flight_per_workspace(), owner=owner)


def check_limits(owner: Optional[str] = None) -> CallLimits:
    """The limits on the key check, the Test button and the models list: small time and size limits of
    their own, and the same calls in flight for ``owner`` as a model call. With no ``owner`` given, the
    workspace :func:`checks_for` named, if any."""
    return CallLimits(max_seconds=CHECK_MAX_SECONDS, max_bytes=CHECK_MAX_BYTES,
                      in_flight=in_flight_per_workspace(), owner=owner or _CHECKING_FOR.get())


@contextmanager
def checks_for(workspace_id: object) -> Iterator[None]:
    """Count the checks made inside this block (on this thread, or a thread it starts with its context)
    against ``workspace_id``."""
    token = _CHECKING_FOR.set(str(workspace_id) if workspace_id is not None else None)
    try:
        yield
    finally:
        _CHECKING_FOR.reset(token)


def call_pool() -> ThreadPoolExecutor:
    """The bounded thread pool a call to a workspace's own server runs on, made on first use with
    ``OWN_MODEL_WORKSPACE_CALL_THREADS`` threads."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max_workers=int(config.OWN_MODEL_WORKSPACE_CALL_THREADS),
                                       thread_name_prefix=POOL_THREAD_PREFIX)
        return _POOL


__all__ = ["CHECK_MAX_BYTES", "CHECK_MAX_SECONDS", "MAX_LISTED_MODELS", "POOL_SHARE_PER_WORKSPACE", "call_pool",
           "check_limits", "checks_for", "in_flight_per_workspace", "workspace_call_limits"]
