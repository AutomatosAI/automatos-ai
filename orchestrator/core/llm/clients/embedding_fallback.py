"""When a batch of texts is embedded one at a time instead, and how.

Asking for each text alone helps only when the provider refused the list itself. A dead key, an
empty account, a rate limit or a timeout refuses each text too, so falling back then turns one
failed request into one more for every text.
"""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, List

Vector = List[float]
# The answers to a list the provider does not take: a bad request, or a body that is too large.
_REFUSED_LIST = frozenset({400, 413})
# The key was refused, or the account has no credit: the same answer until a person changes that.
_REFUSED_FOR_GOOD = frozenset({401, 402, 403})


def is_batch_shape_error(exc: Exception) -> bool:
    """True only for a failure one text at a time can get past: the list was refused, or the answer
    did not hold one vector for each text (a ``ValueError``, the SDK's own for an empty answer too)."""
    return isinstance(exc, ValueError) or getattr(exc, "status_code", None) in _REFUSED_LIST


def is_refused_for_good(exc: Exception) -> bool:
    """True when the provider refused the key or the account, so each text alone would be refused too."""
    return getattr(exc, "status_code", None) in _REFUSED_FOR_GOOD


async def cancel_all(tasks: list) -> None:
    """Cancel ``tasks`` and wait for them to finish; their results and errors are dropped."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def embed_each(texts: List[str], embed_one: Callable[[str], Awaitable[Vector]],
                     max_concurrent: int) -> List[Vector]:
    """``embed_one`` for each text, at most ``max_concurrent`` at a time, in the texts' order. The
    first failure is raised, and stops the texts that have not been answered yet."""
    gate = asyncio.Semaphore(max(1, max_concurrent))
    failed = False

    async def one(text: str) -> Vector:
        nonlocal failed
        async with gate:
            # The slot a failure frees wakes the next text before ``gather`` can cancel it.
            if failed:
                raise asyncio.CancelledError
            try:
                return await embed_one(text)
            except Exception:
                failed = True
                raise

    tasks = [asyncio.ensure_future(one(text)) for text in texts]
    try:
        return list(await asyncio.gather(*tasks))
    except Exception:
        await cancel_all(tasks)
        raise


__all__ = ["cancel_all", "embed_each", "is_batch_shape_error", "is_refused_for_good"]
