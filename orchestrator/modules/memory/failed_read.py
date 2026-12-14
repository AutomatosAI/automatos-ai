"""A long-term memory read that failed, told from one that found nothing.

``UnifiedMemoryService.search_long_term`` and ``get_all_memories`` answer an empty list when the
durable store fails (its embedding call is refused, the vector store is down): recall is best
effort, and a chat turn goes on without it. The memory tools read through the same two methods,
so a search the store had failed was answered "0 results", and the caller was told the workspace
remembers nothing when nobody had been able to look.

A failed read is now an empty ``FailedRead``. It is still an empty list, so every caller that
treats recall as best effort is unchanged; a caller that must tell the two apart asks
``read_failed``.
"""
from __future__ import annotations

from typing import Any


class FailedRead(list):
    """What a long-term read answers when the store failed it: an empty list that says so. The
    service has already logged the store's error."""


def read_failed(results: Any) -> bool:
    """Whether ``results`` (a long-term read's answer) is empty because the store failed the read."""
    return isinstance(results, FailedRead)


__all__ = ["FailedRead", "read_failed"]
