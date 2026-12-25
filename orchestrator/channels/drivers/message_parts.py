"""A text longer than one of a platform's messages, sent as several.

A platform refuses a message over its limit whole, so the person would get nothing. A driver whose platform has
a limit hands its text to :func:`send_in_parts`, with the limit and how it posts one message.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Awaitable, Callable, Tuple

from .base import SendResult

#: Where a part may end, in order of preference: after a line, else after a word.
_BREAKS = ("\n", " ")


def _part_end(text: str, limit: int) -> int:
    """Where the first part of ``text`` ends: after the last line or word in the second half of ``limit``
    characters, else at ``limit`` itself, inside a word longer than that."""
    for mark in _BREAKS:
        at = text.rfind(mark, limit // 2, limit)
        if at != -1:
            return at + 1
    return limit


def split_text(text: str, limit: int) -> Tuple[str, ...]:
    """``text`` as parts of at most ``limit`` characters, in order. A part of only spaces or empty lines is left
    out, since a platform refuses an empty message; a text within the limit is one part, as it is."""
    parts: list[str] = []
    rest = text
    while len(rest) > limit:
        end = _part_end(rest, limit)
        parts.append(rest[:end])
        rest = rest[end:]
    parts.append(rest)
    return tuple(part for part in parts if part.strip()) or (text[:limit],)


async def send_in_parts(text: str, limit: int, post: Callable[[str], Awaitable[SendResult]]) -> SendResult:
    """Sends ``text`` as messages of at most ``limit`` characters, one after the other, with ``post``.

    Answers the last message's result with the time all of them took: its ``message_id`` is the one a person
    replies to, below the whole text. Stops at the first message that fails. Once a part has arrived the failure
    is not ``retryable``: a caller that tried again would send the person the first parts twice.
    """
    parts = split_text(text, limit)
    latency_ms = 0
    for number, part in enumerate(parts, start=1):
        result = await post(part)
        latency_ms += result.latency_ms
        if not result.ok and number > 1:
            return replace(result, latency_ms=latency_ms, retryable=False,
                           error=f"message {number} of {len(parts)} was not sent: {result.error}")
        if not result.ok:
            break
    return replace(result, latency_ms=latency_ms)


__all__ = ["send_in_parts", "split_text"]
