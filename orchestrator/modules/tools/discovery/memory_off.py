"""Auto's memory tools say memory is off when it is, never that it is empty (7 Nov 2026).

With no embedding provider the durable store refuses to embed: a store fails and a search finds
nothing, because nothing could ever be stored. On a self-hosted install the tools answered "0
results" and Auto told its owner "my memory is empty". A read that finds nothing, or a store
that failed, now asks the store why (``core.llm.embedding_status.store_cannot_embed``); when it
has no provider the answer is ``MEMORY_OFF``, with the reason code. A read that found something
is never asked, and neither is a refusal of the call's own parameters.

14 Dec 2026: a read the store failed for any other reason (its embedding call was refused, say) is
answered as a failure, in the tool's own fixed sentence (``as_read``, ``failed_read_answer``). It
used to read "0 results" too, because the service answers a failed read with an empty list.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, List, Optional

from sqlalchemy.orm import Session

from core.llm.embedding_status import MEMORY_OFF, NO_EMBEDDING_PROVIDER, store_cannot_embed
from modules.memory.failed_read import read_failed

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
NOT_SAVED = "Memory NOT saved."
DURABLE_MEMORY_UNCONFIGURED = "durable_memory_unconfigured"
DURABLE_MEMORY_OFF = (
    "Long-term memory is turned off on this install; nothing can be stored or recalled. "
    "Tell the owner long-term memory is not enabled on this install."
)


def memory_off_answer(lead: str = "") -> Dict[str, Any]:
    """A memory tool's answer while memory is off on this install: a NEW dict each time."""
    error = f"{lead} {MEMORY_OFF}" if lead else MEMORY_OFF
    return {"success": False, "memory_off": True, "reason_code": NO_EMBEDDING_PROVIDER, "error": error}


def durable_memory_off_answer(lead: str = "") -> Dict[str, Any]:
    """A memory tool's answer when the durable vector memory store is unconfigured on this install."""
    error = f"{lead} {DURABLE_MEMORY_OFF}" if lead else DURABLE_MEMORY_OFF
    return {"success": False, "memory_off": True, "reason_code": DURABLE_MEMORY_UNCONFIGURED, "error": error}


async def memory_is_off(service: Any) -> bool:
    """True when ``service`` (the UnifiedMemoryService) is known to have no embedding provider."""
    return await store_cannot_embed(getattr(service, "_durable", None))


class MemoryReadFailed(Exception):
    """The memory store failed a read a tool made. The service answers such a read with an empty list
    and logs why (recall is best effort), so the tool asks it (``as_read``) and this is raised: a
    read nobody could make is answered as a failure, never as "0 results"."""


def as_read(results: Any, what: str) -> List[Dict[str, Any]]:
    """``results`` (a long-term read's answer) as a tool reads on with it; raises ``MemoryReadFailed``
    when the store failed the read of ``what``."""
    if read_failed(results):
        raise MemoryReadFailed(what)
    return results or []


async def _off_answer(service: Any) -> Optional[Dict[str, Any]]:
    """The memory-off answer when ``service`` cannot store or recall on this install (durable memory
    unconfigured, or no embedding provider); None when it can, and whatever happened is not that."""
    if not getattr(service, "is_durable_configured", True):
        return durable_memory_off_answer()
    return memory_off_answer() if await memory_is_off(service) else None


async def failed_read_answer(service: Any, failed: str) -> Dict[str, Any]:
    """A memory read tool's answer to ``MemoryReadFailed``: memory-off when that is why the store
    failed, else the tool's own fixed sentence ``failed``. Never a success with nothing in it: the
    caller could not look. The store's own error is in the log, where the service wrote it."""
    return await _off_answer(service) or {"success": False, "error": failed}


def off_when_nothing_is_found(count_key: str) -> Callable[[Handler], Handler]:
    """Wrap a memory read whose answer counts what it found in ``count_key``: an answer that found
    nothing while durable memory is unconfigured or has no embedding provider becomes a memory-off
    answer rather than an empty-memory answer."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            answer = await handler(db, workspace_id, params)
            if not (answer.get("success") and answer.get(count_key) == 0):
                return answer
            from modules.memory.unified_memory_service import get_unified_memory_service

            return await _off_answer(get_unified_memory_service()) or answer
        return wrapped
    return wrap


__all__ = [
    "DURABLE_MEMORY_OFF",
    "DURABLE_MEMORY_UNCONFIGURED",
    "NOT_SAVED",
    "MemoryReadFailed",
    "as_read",
    "durable_memory_off_answer",
    "failed_read_answer",
    "memory_is_off",
    "memory_off_answer",
    "off_when_nothing_is_found",
]
