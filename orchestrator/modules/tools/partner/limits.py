"""Per-workspace-pack concurrency and rate caps for Partner Packs v2 (PRD-295 S1.2)."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import AsyncIterator, Deque, Dict, Tuple

from modules.tools.partner.request import PartnerRefusal

DEFAULT_MAX_CONCURRENCY = 4
DEFAULT_MAX_CALLS_PER_MINUTE = 60
WINDOW_SECONDS = 60.0
RATE_LIMITED_LOCAL = "partner_pack_rate_limited"
CONCURRENCY_LIMITED = "partner_pack_concurrency_limited"

_CALL_TIMESTAMPS: Dict[Tuple[str, str], Deque[float]] = {}
_INFLIGHT_COUNTS: Dict[Tuple[str, str], int] = {}
_LOCK = asyncio.Lock()


def reset_limits() -> None:
    """Clear in-process partner pack rate/concurrency counters (for tests)."""
    _CALL_TIMESTAMPS.clear()
    _INFLIGHT_COUNTS.clear()


@asynccontextmanager
async def pack_call_slot(
    workspace_id: object,
    pack_name: str,
    *,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    max_calls_per_minute: int = DEFAULT_MAX_CALLS_PER_MINUTE,
) -> AsyncIterator[None]:
    """Acquire one concurrency & rate-window slot for ``(workspace_id, pack_name)``."""
    key = (str(workspace_id or ""), str(pack_name))
    now = time.monotonic()
    async with _LOCK:
        inflight = _INFLIGHT_COUNTS.get(key, 0)
        if inflight >= max_concurrency:
            raise PartnerRefusal(
                CONCURRENCY_LIMITED,
                f"Pack '{pack_name}' reached its concurrency limit ({max_concurrency}); retry shortly.",
                429,
            )
        window = _CALL_TIMESTAMPS.setdefault(key, deque())
        cutoff = now - WINDOW_SECONDS
        while window and window[0] < cutoff:
            window.popleft()
        if len(window) >= max_calls_per_minute:
            raise PartnerRefusal(
                RATE_LIMITED_LOCAL,
                f"Pack '{pack_name}' reached its rate limit ({max_calls_per_minute}/min); retry shortly.",
                429,
            )
        window.append(now)
        _INFLIGHT_COUNTS[key] = inflight + 1

    try:
        yield
    finally:
        async with _LOCK:
            remaining = _INFLIGHT_COUNTS.get(key, 1) - 1
            if remaining <= 0:
                _INFLIGHT_COUNTS.pop(key, None)
            else:
                _INFLIGHT_COUNTS[key] = remaining
