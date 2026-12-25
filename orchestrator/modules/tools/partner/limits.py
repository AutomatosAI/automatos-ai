"""Per-workspace-pack concurrency and rate caps for Partner Packs v2 (PRD-295 S1.2).

A pack's caps are what the partner is promised, so they are counted once for the whole
install: in Redis, where every API and job process counts together. Without Redis, or while it
does not answer, each process counts for itself, so a cap still holds within a process.

Two sorted sets per ``(workspace, pack)``: the calls started in the last minute, scored by when
they started, and the calls in flight, scored by when their slot lapses. A process that dies
during a call never gives its slot back, so a slot lapses by itself a while after the longest
call could have ended.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Deque, Dict, Optional, Tuple
from uuid import uuid4

from modules.tools.partner.client import TOTAL_SECONDS
from modules.tools.partner.request import PartnerRefusal

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENCY = 4
DEFAULT_MAX_CALLS_PER_MINUTE = 60
WINDOW_SECONDS = 60.0
SLOT_SECONDS = 2 * TOTAL_SECONDS  # the longest call, and room for the address lookup before it
KEY_PREFIX = "partner:pack"
KEY_SPARE_SECONDS = 10  # a key outlives its newest entry by this much, then Redis drops it
RATE_LIMITED_LOCAL = "partner_pack_rate_limited"
CONCURRENCY_LIMITED = "partner_pack_concurrency_limited"

_CALL_TIMESTAMPS: Dict[Tuple[str, str], Deque[float]] = {}
_INFLIGHT_COUNTS: Dict[Tuple[str, str], int] = {}
_LOCK = threading.Lock()  # held only while counting, never across an await


@dataclass(frozen=True)
class _Call:
    """One call that asks for a slot, and the caps of its pack."""

    workspace: str
    pack: str
    max_concurrency: int
    max_calls_per_minute: int
    id: str

    @property
    def key(self) -> Tuple[str, str]:
        return self.workspace, self.pack

    @property
    def started_key(self) -> str:
        return f"{KEY_PREFIX}:{self.workspace}:{self.pack}:started"

    @property
    def inflight_key(self) -> str:
        return f"{KEY_PREFIX}:{self.workspace}:{self.pack}:inflight"

    def refusal(self, inflight: int, started: int) -> Optional[PartnerRefusal]:
        """Why the call may not start beside ``inflight`` others and ``started`` in the last minute."""
        if inflight >= self.max_concurrency:
            return PartnerRefusal(
                CONCURRENCY_LIMITED,
                f"Pack '{self.pack}' reached its concurrency limit ({self.max_concurrency}); retry shortly.",
                429,
            )
        if started >= self.max_calls_per_minute:
            return PartnerRefusal(
                RATE_LIMITED_LOCAL,
                f"Pack '{self.pack}' reached its rate limit ({self.max_calls_per_minute}/min); retry shortly.",
                429,
            )
        return None


def reset_limits() -> None:
    """Clear in-process partner pack rate/concurrency counters (for tests)."""
    with _LOCK:
        _CALL_TIMESTAMPS.clear()
        _INFLIGHT_COUNTS.clear()


def _shared_store() -> Optional[Any]:
    """The platform's Redis, or None when this install has none (tests put a stand-in here)."""
    from core.redis.client import get_redis_client

    client = get_redis_client()
    return None if client is None else client.get_redis()


def _count_with_every_process(store: Any, call: _Call) -> Optional[PartnerRefusal]:
    """Enter the call in the shared counts. Entering and counting are one transaction, so two
    processes never both take the last slot; a call over a cap is taken out again."""
    now = time.time()
    pipe = store.pipeline()
    pipe.zremrangebyscore(call.started_key, "-inf", now - WINDOW_SECONDS)
    pipe.zadd(call.started_key, {call.id: now})
    pipe.zcard(call.started_key)
    pipe.expire(call.started_key, int(WINDOW_SECONDS) + KEY_SPARE_SECONDS)
    pipe.zremrangebyscore(call.inflight_key, "-inf", now)
    pipe.zadd(call.inflight_key, {call.id: now + SLOT_SECONDS})
    pipe.zcard(call.inflight_key)
    pipe.expire(call.inflight_key, int(SLOT_SECONDS) + KEY_SPARE_SECONDS)
    _, _, started, _, _, _, inflight, _ = pipe.execute()
    refusal = call.refusal(int(inflight) - 1, int(started) - 1)  # the counts hold this call too
    if refusal is not None:
        _take_out(store, call, call.started_key, call.inflight_key)
    return refusal


def _take_out(store: Any, call: _Call, *keys: str) -> None:
    """Remove the call's entries. One that stays behind lapses by itself."""
    try:
        pipe = store.pipeline()
        for key in keys:
            pipe.zrem(key, call.id)
        pipe.execute()
    except Exception:  # noqa: BLE001 — logged; the entry lapses, and the call's own result stands
        logger.exception("[partner-tools] a slot of pack %s was not given back; it lapses by itself", call.pack)


def _count_in_this_process(call: _Call) -> Optional[PartnerRefusal]:
    now = time.monotonic()
    with _LOCK:
        window = _CALL_TIMESTAMPS.setdefault(call.key, deque())
        while window and window[0] < now - WINDOW_SECONDS:
            window.popleft()
        inflight = _INFLIGHT_COUNTS.get(call.key, 0)
        refusal = call.refusal(inflight, len(window))
        if refusal is None:
            window.append(now)
            _INFLIGHT_COUNTS[call.key] = inflight + 1
    return refusal


def _give_back_in_this_process(call: _Call) -> None:
    with _LOCK:
        remaining = _INFLIGHT_COUNTS.get(call.key, 1) - 1
        if remaining <= 0:
            _INFLIGHT_COUNTS.pop(call.key, None)
        else:
            _INFLIGHT_COUNTS[call.key] = remaining


def _ask_the_shared_counts(call: _Call) -> Tuple[Optional[Any], Optional[PartnerRefusal]]:
    """The shared store that counted the call, and its refusal if a cap is reached. No store:
    this install has none, or it did not answer, and the caller counts in this process."""
    try:
        store = _shared_store()
        return store, None if store is None else _count_with_every_process(store, call)
    except Exception:  # noqa: BLE001 — logged; the caps then hold within each process
        logger.exception("[partner-tools] the shared counts of pack %s did not answer; this process counts", call.pack)
        return None, None


@asynccontextmanager
async def pack_call_slot(
    workspace_id: object,
    pack_name: str,
    *,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    max_calls_per_minute: int = DEFAULT_MAX_CALLS_PER_MINUTE,
) -> AsyncIterator[None]:
    """Acquire one concurrency & rate-window slot for ``(workspace_id, pack_name)``.

    The shared counts are asked in a worker thread: a slow Redis never holds up the event loop."""
    call = _Call(str(workspace_id or ""), str(pack_name), max_concurrency, max_calls_per_minute, uuid4().hex)
    store, refusal = await asyncio.to_thread(_ask_the_shared_counts, call)
    if store is None:
        refusal = _count_in_this_process(call)  # on the loop: a cancelled call cannot leave it counted
    if refusal is not None:
        raise refusal
    try:
        yield
    finally:
        if store is None:
            _give_back_in_this_process(call)
        else:
            await asyncio.to_thread(_take_out, store, call, call.inflight_key)
